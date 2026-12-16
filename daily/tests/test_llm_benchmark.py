#!/usr/bin/env python3
"""LLM benchmark tests — one case per (model, precision, extra config).

Run all cases::

    pytest daily/tests/test_llm_benchmark.py

Run a subset by model name::

    pytest daily/tests/test_llm_benchmark.py -k llama

List without running::

    pytest daily/tests/test_llm_benchmark.py --collect-only -q
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
import json
import subprocess
import time

import pytest

from common.config import DailyConfig
from common.fs_utils import convert_path
from common.llm_benchmark_skip import get_skip_reason
from common.machine_monitor import summarize_window
from common.output_capture import generated_texts, generation_fingerprint
from data import expected_series_for_llm
from parsers.llm_benchmark import parse_json_report, phase_windows


# ---------------------------------------------------------------------------
# Constants (port of ModelConfig / PROMPT_TYPE_* from the old code)
# ---------------------------------------------------------------------------

OV_FP16_4BIT_DEFAULT = 'OV_FP16-4BIT_DEFAULT'
PROMPT_TYPE_32_1K = '32_1024'
PROMPT_TYPE_MULTIMODAL = 'multimodal'


@dataclass(frozen=True)
class BenchmarkCase:
    model: str
    precision: str
    apply_chat_template: bool = True
    prompt_type: str = PROMPT_TYPE_32_1K
    task: str | None = None
    # GenAI rejects chunked prefill for VLMs with bidirectional image attention.
    disable_dynamic_split_fuse: bool = False

    @property
    def test_id(self) -> str:
        return f'{self.model}-{self.precision}'


CASES: list[BenchmarkCase] = [
    BenchmarkCase('gemma-2-9b-it',          OV_FP16_4BIT_DEFAULT),
    BenchmarkCase('gemma-3-4b-it',          OV_FP16_4BIT_DEFAULT, task='visual_text_gen',
                  disable_dynamic_split_fuse=True),
    BenchmarkCase('gemma-4-26b-a4b-it',     OV_FP16_4BIT_DEFAULT,
                  disable_dynamic_split_fuse=True),
    BenchmarkCase('gemma-4-e2b-it',         OV_FP16_4BIT_DEFAULT),
    BenchmarkCase('gpt-oss-20b',            OV_FP16_4BIT_DEFAULT),
    BenchmarkCase('llama-2-7b-chat-hf',     OV_FP16_4BIT_DEFAULT),
    BenchmarkCase('llama-3.1-8b-instruct',  OV_FP16_4BIT_DEFAULT),
    BenchmarkCase('llama-3.2-1b-instruct',  OV_FP16_4BIT_DEFAULT),
    BenchmarkCase('minicpm4-0.5b',          OV_FP16_4BIT_DEFAULT),
    BenchmarkCase('minicpm4-8b',            OV_FP16_4BIT_DEFAULT),
    BenchmarkCase('mistral-7b-instruct-v0.2', OV_FP16_4BIT_DEFAULT),
    BenchmarkCase('phi-3.5-mini-instruct',  OV_FP16_4BIT_DEFAULT),
    BenchmarkCase('phi-3.5-vision-instruct', OV_FP16_4BIT_DEFAULT),
    BenchmarkCase('phi-4-mini-instruct',    OV_FP16_4BIT_DEFAULT),
    BenchmarkCase('phi-4-multimodal-instruct', OV_FP16_4BIT_DEFAULT, task='visual_text_gen'),
    BenchmarkCase('qwen3-8b',               OV_FP16_4BIT_DEFAULT),
    BenchmarkCase('qwen3-vl-4b-instruct',   OV_FP16_4BIT_DEFAULT, prompt_type=PROMPT_TYPE_MULTIMODAL),
    BenchmarkCase('qwen3.5-9b',             OV_FP16_4BIT_DEFAULT, task='visual_text_gen'),
    BenchmarkCase('qwen3.6-35b-a3b',        OV_FP16_4BIT_DEFAULT, task='visual_text_gen'),
]


def _series_precision(cfg: DailyConfig, case: BenchmarkCase) -> str:
    # Runtime precision is part of the series identity: a bf16/fp32 run must
    # never be compared against the fp16 baseline of the same IR.
    if cfg.inference_precision_hint is None:
        return case.precision
    return f'{case.precision}-{cfg.inference_precision}'


def _load_config(cfg: DailyConfig) -> dict:
    load_config = json.loads(cfg.wa_config_path.read_text(encoding='utf-8'))
    if cfg.inference_precision_hint is not None:
        load_config['INFERENCE_PRECISION_HINT'] = cfg.inference_precision_hint
    return load_config


def _prompt_path(cfg: DailyConfig, case: BenchmarkCase) -> str:
    return convert_path(f'{cfg.prompts_dir}/{case.prompt_type}/{case.model}.jsonl')


def _build_cmd(cfg: DailyConfig, case: BenchmarkCase, json_report_path: Path) -> str:
    model_path = convert_path(
        f'{cfg.model_dir}/{cfg.model_date}/{case.model}/pytorch/ov/{case.precision}'
    )
    prompt_path = _prompt_path(cfg, case)

    parts = [
        f'python {cfg.llm_bench_script}',
        f'-m {model_path}',
        f'-d {cfg.device}',
        '-mc 1',
        f'-ic {cfg.out_token_length}',
        f'-n {cfg.benchmark_iter_num}',
    ]
    if case.apply_chat_template:
        parts.append('--apply_chat_template')
    if case.task:
        parts.append(f'-t {case.task}')
    parts.append('--disable_prompt_permutation')
    cb_config_dict = {
        'enable_prefix_caching': False,
        'max_num_batched_tokens': 99999999,
    }
    if case.disable_dynamic_split_fuse:
        cb_config_dict['dynamic_split_fuse'] = False
    cb_config = json.dumps(cb_config_dict)
    parts.append(f'--cb_config {subprocess.list2cmdline([cb_config])}')
    wa_config = json.dumps(_load_config(cfg))
    parts.append(f'--load_config {subprocess.list2cmdline([wa_config])}')
    parts.append(f'-pf {prompt_path}')
    parts.append(f'-rj {convert_path(str(json_report_path))}')

    return ' '.join(parts)


def test_build_cmd_embeds_prefix_caching_config(daily_config: DailyConfig) -> None:
    daily_config = dataclasses.replace(daily_config, inference_precision='fp16')
    command = _build_cmd(daily_config, CASES[0], Path('report.json'))
    cb_config = json.dumps({
        'enable_prefix_caching': False,
        'max_num_batched_tokens': 99999999,
    })
    wa_config = json.dumps(json.loads(daily_config.wa_config_path.read_text(encoding='utf-8')))

    assert f'--cb_config {subprocess.list2cmdline([cb_config])}' in command
    assert f'--load_config {subprocess.list2cmdline([wa_config])}' in command
    assert daily_config.wa_config_path.name not in command
    assert '--disable_prompt_permutation' in command
    assert 'dynamic_split_fuse' not in command


@pytest.mark.parametrize('model', ['gemma-3-4b-it', 'gemma-4-26b-a4b-it'])
def test_build_cmd_disables_dynamic_split_fuse_for_bidirectional_vlm(
        daily_config: DailyConfig, model: str) -> None:
    case = next(c for c in CASES if c.model == model)
    command = _build_cmd(daily_config, case, Path('report.json'))
    cb_config = json.dumps({
        'enable_prefix_caching': False,
        'max_num_batched_tokens': 99999999,
        'dynamic_split_fuse': False,
    })

    assert f'--cb_config {subprocess.list2cmdline([cb_config])}' in command


@pytest.mark.parametrize('inference_precision, hint',
                         [('fp16', None), ('fp32', 'f32'), ('bf16', 'bf16')])
def test_inference_precision_selects_hint_and_series(
        daily_config: DailyConfig, inference_precision: str, hint: str | None) -> None:
    cfg = dataclasses.replace(daily_config, inference_precision=inference_precision)
    load_config = _load_config(cfg)

    assert load_config.get('INFERENCE_PRECISION_HINT') == hint
    assert _series_precision(cfg, CASES[0]) == (
        CASES[0].precision if hint is None else f'{CASES[0].precision}-{inference_precision}')
    assert f'--load_config {subprocess.list2cmdline([json.dumps(load_config)])}' in \
        _build_cmd(cfg, CASES[0], Path('report.json'))


def _machine_phases(data: list, machine: dict | None,
                    raw_report: dict | None) -> list[dict]:
    """Attribute each phase of the run to the machine state while it ran.

    A run repeats `compile -> warm-up -> (per prompt: idle -> first token ->
    decode)`, and the per-test monitor summary averages all of it together.
    Cutting the samples with each phase's own window is what lets a first token
    that got slower be checked against the clock and throttle state of that
    phase alone. The raw samples stay in the monitor JSONL and in the run's
    Parquet, so this is a summary plus a pointer, not a replacement.
    """
    if not isinstance(machine, dict):
        return []
    jsonl = machine.get('file')
    if not jsonl or not Path(jsonl).exists():
        return []
    jsonl = Path(jsonl)

    phases = []
    for window in phase_windows(raw_report or {}, data):
        stats = summarize_window(jsonl, window.begin, window.end)
        if stats:
            phases.append({'phase': window.phase,
                           'in_token': window.in_token,
                           'out_token': window.out_token,
                           **stats})
    return phases


# ---------------------------------------------------------------------------
# The parametrized test
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('case', CASES, ids=lambda c: c.test_id)
def test_llm_benchmark(case: BenchmarkCase, daily_config: DailyConfig,
                       run_subprocess, record_metrics, raw_log):
    precision = _series_precision(daily_config, case)
    # Recorded before any skip so the report can still tell what was skipped
    # and how many series it would have contributed.
    record_metrics({
        'test_type': 'llm_benchmark',
        'model': case.model,
        'precision': precision,
        'expected_series': expected_series_for_llm(
            _prompt_path(daily_config, case)),
        'data': [],
    })

    skip_reason = get_skip_reason(case.model, daily_config.device)
    if skip_reason:
        # pytest only echoes a skip reason in the short summary at the end of
        # the session, and pytest-json-report buries it in longrepr. Put it in
        # the raw log and in the metrics too, so a case that disappears from
        # the report can be explained from either artifact.
        raw_log.write(f'[SKIP] {case.test_id}: {skip_reason}\n')
        record_metrics({'skip_reason': skip_reason})
        pytest.skip(skip_reason)

    # Generate JSON report filename with timestamp to avoid overwrites
    output_dir = Path(daily_config.output_dir)
    timestamp = int(time.time())
    json_report_path = output_dir / f'llm_bench_{case.test_id}_{timestamp}.json'
    
    cmd = _build_cmd(daily_config, case, json_report_path)
    output_fingerprint = generation_fingerprint(
        _prompt_path(daily_config, case), str(daily_config.llm_bench_script),
        {"out_tokens": daily_config.out_token_length, "iterations": daily_config.benchmark_iter_num,
         "chat_template": case.apply_chat_template, "task": case.task, "prompt_permutation": False,
         **({"inference_precision": daily_config.inference_precision}
            if daily_config.inference_precision_hint else {})},
        str(daily_config.wa_config_path),
    )
    # Attach metadata even on failure so the report builder can still render
    # a row for this case. We overwrite with the full payload on success.
    record_metrics({
        'test_type': 'llm_benchmark',
        'model': case.model,
        'precision': precision,
        'cmd': cmd,
        'data': [],
    })

    result = run_subprocess(cmd)

    # Machine state is recorded before the asserts so a crash or a timeout can
    # still be checked against clocks, throttling and memory pressure.
    record_metrics({
        'test_type': 'llm_benchmark',
        'model': case.model,
        'precision': precision,
        'cmd': cmd,
        'returncode': result.returncode,
        'duration_sec': result.duration_sec,
        'machine': result.machine,
        'data': [],
    })

    # Verify benchmark completed successfully
    assert result.returncode == 0, (
        f'llm_bench exited with {result.returncode}; see raw log for details'
    )
    assert json_report_path.exists(), (
        f'JSON report not generated at {json_report_path}'
    )
    
    # Parse JSON report instead of console output
    data = parse_json_report(json_report_path)
    # Kept verbatim so the per-test file can be dropped without losing detail.
    raw_report = json.loads(json_report_path.read_text(encoding='utf-8'))
    json_report_path.unlink(missing_ok=True)
    machine_phases = _machine_phases(data, result.machine, raw_report)

    record_metrics({
        'test_type': 'llm_benchmark',
        'model': case.model,
        'precision': precision,
        'cmd': cmd,
        'returncode': result.returncode,
        'duration_sec': result.duration_sec,
        'machine': result.machine,
        'machine_phases': machine_phases,
        'generation_fingerprint': output_fingerprint,
        'generated_outputs': generated_texts(result.output),
        'data': data,
        'raw_report': raw_report,
    })

    assert data, 'JSON parser returned no data rows'
