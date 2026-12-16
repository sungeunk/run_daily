#!/usr/bin/env python3
"""Pytest configuration and shared fixtures for the daily suite.

Key design decisions
--------------------
* The session-level ``daily_config`` fixture is built from pytest CLI options
  so the same code path works whether pytest is invoked directly or through
  ``run.py``.
* ``raw_log`` is a single session-scoped file that every subprocess tees into
  — this satisfies "one raw log file for the whole run".
* ``isolate_test`` is ``autouse`` and runs the cache cleaner before and after
  every test — this satisfies "tests must not affect each other".
* Metrics are attached via ``record_metrics`` which appends to
  ``request.node.user_properties``; ``pytest-json-report`` then surfaces them
  in the JSON report, which is what downstream apps consume.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import threading
from pathlib import Path
from typing import Any, Callable

import pytest

from common.cache import clear_caches
from common.cmd_runner import CmdResult, run_cmd
from common.config import (DEFAULT_INFERENCE_PRECISION, INFERENCE_PRECISIONS, DailyConfig,
                           build_config, ensure_utf8_env)
from common.machine_monitor import MachineMonitor
from common.profiling import HWResourceTracker, ResourceStats, sizeof_fmt


# ---------------------------------------------------------------------------
# dev_only tooling tests (viewer/report/parser regression tests): these test
# the daily suite's own tooling, not models, and pull in deps (streamlit,
# duckdb, pandas) that the LLM daily environment doesn't install. `-m "not
# dev_only"` alone can't stop this because pytest imports a test module
# during collection, before marker filtering runs — so we skip collecting
# these files outright unless a developer opts in with --dev-only.
# ---------------------------------------------------------------------------

DEV_ONLY_TEST_FILES = frozenset({
    'test_analysis_report.py',
    'test_analysis_remote.py',
    'test_analysis_engine.py',
    'test_generate_analysis_report.py',
    'test_output_quality.py',
    'test_data_layering.py',
    'test_data_semantics.py',
    'test_delivery.py',
    'test_fleet_report.py',
    'test_llm_parser.py',
    'test_machine_phases.py',
    'test_perf_infer_series.py',
    'test_run_meta.py',
    'test_viewer_charts.py',
    'test_viewer_queries.py',
    'test_web_services.py',
})


def pytest_ignore_collect(collection_path, config) -> bool | None:
    if config.getoption('--dev-only', default=False):
        return None
    if collection_path.name in DEV_ONLY_TEST_FILES:
        return True
    return None


# ---------------------------------------------------------------------------
# CLI options
# ---------------------------------------------------------------------------

def _default_model_dir() -> str:
    import platform
    if platform.system() == 'Linux':
        return '/mnt/hdd/model/ov-share-13.sclab.intel.com/cv_bench_cache'
    return 'c:/dev/models/daily'


def _default_device() -> str:
    import os
    return os.environ.get('DAILY_DEVICE', 'GPU')


def _default_inference_precision() -> str:
    import os
    return os.environ.get('DAILY_INFERENCE_PRECISION', DEFAULT_INFERENCE_PRECISION)


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup('daily')
    group.addoption('--device', default=_default_device(),
                    help='Target OpenVINO device (override: $DAILY_DEVICE)')
    group.addoption('--inference-precision', default=_default_inference_precision(),
                    choices=INFERENCE_PRECISIONS,
                    help='LLM benchmark runtime precision (INFERENCE_PRECISION_HINT; '
                         'override: $DAILY_INFERENCE_PRECISION)')
    group.addoption('--model-dir', default=_default_model_dir(),
                    help='Root directory for models')
    group.addoption('--model-date', default='WW24_llm-optimum_2026.3.0-22130',
                    help='Model cache subdirectory under --model-dir')
    group.addoption('--cache-dir', default=None,
                    help='OpenVINO cache directory (defaults to <repo>/llm-cache)')
    group.addoption('--output-dir', default=None,
                    help='Output directory (defaults to <repo>/output)')
    group.addoption('--daily-timeout', default=1800, type=int,
                    help='Per-subprocess timeout in seconds')
    group.addoption('--tee-raw-log', action='store_true',
                    help='Also stream the session raw log to stdout')
    group.addoption('--run-stamp', default=None,
                    help='YYYYMMDD_HHMM stamp shared by all artefacts (set by run.py)')
    group.addoption('--monitor-interval-sec', default=0.5, type=float,
                    help='Machine-state sampling interval (0 disables monitoring)')
    group.addoption('--dev-only', action='store_true',
                    help='Also collect dev_only tooling tests (viewer/report/parser '
                         'regression tests) that require streamlit/duckdb/pandas')


# ---------------------------------------------------------------------------
# Session-scoped fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope='session')
def daily_config(request: pytest.FixtureRequest) -> DailyConfig:
    ensure_utf8_env()

    opt = request.config.getoption
    repo_root = Path(__file__).resolve().parent.parent

    cache_dir = opt('--cache-dir') or (repo_root / 'llm-cache')
    output_dir = opt('--output-dir') or (repo_root / 'output')

    cfg = build_config(
        output_dir=Path(output_dir),
        cache_dir=Path(cache_dir),
        model_dir=Path(opt('--model-dir')),
        model_date=opt('--model-date'),
        device=opt('--device'),
        timeout_sec=opt('--daily-timeout'),
        tee_raw_log=opt('--tee-raw-log'),
        now=opt('--run-stamp'),
        inference_precision=opt('--inference-precision'),
    )
    return cfg


class RawLogSink:
    """Thread-safe append-only writer for the session raw log."""

    def __init__(self, path: Path, *, tee_to_stdout: bool = False):
        self._path = path
        self._tee_to_stdout = tee_to_stdout
        self._lock = threading.Lock()
        self._fp = open(path, 'w', encoding='utf-8', buffering=1)

    @property
    def path(self) -> Path:
        return self._path

    def write(self, text: str) -> None:
        with self._lock:
            self._fp.write(text)
            if self._tee_to_stdout:
                sys.stdout.write(text)
                sys.stdout.flush()

    def section(self, title: str) -> None:
        banner = f'\n===== {title} =====\n'
        self.write(banner)

    def close(self) -> None:
        with self._lock:
            if not self._fp.closed:
                self._fp.flush()
                self._fp.close()


@pytest.fixture(scope='session')
def raw_log(daily_config: DailyConfig) -> RawLogSink:
    sink = RawLogSink(daily_config.raw_log_path,
                      tee_to_stdout=daily_config.tee_raw_log)
    sink.write(f'# Daily run {daily_config.now}\n')
    sink.write(f'# OpenVINO: {daily_config.ov_version}\n')
    sink.write(f'# Device:   {daily_config.device}\n\n')
    yield sink
    sink.close()


# ---------------------------------------------------------------------------
# Per-test fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def isolate_test(daily_config: DailyConfig, raw_log: RawLogSink,
                 request: pytest.FixtureRequest):
    """Cache cleanup around every test so runs are independent."""
    raw_log.section(f'TEST START: {request.node.nodeid}')
    clear_caches(daily_config.cache_dir, daily_config.model_dir)
    yield
    clear_caches(daily_config.cache_dir, daily_config.model_dir)
    raw_log.section(f'TEST END: {request.node.nodeid}')


@pytest.fixture
def machine_monitor(request: pytest.FixtureRequest, daily_config: DailyConfig,
                    raw_log: RawLogSink) -> Callable[..., MachineMonitor | None]:
    """Factory for a per-test MachineMonitor; returns ``None`` when disabled.

    Usage::

        monitor = machine_monitor(case.test_id)
        result = run_subprocess(cmd, monitor=monitor)
        stats = monitor.stop()
    """
    interval_sec = request.config.getoption('--monitor-interval-sec')
    created: list[MachineMonitor] = []

    def _make(label: str | None = None) -> MachineMonitor | None:
        if interval_sec <= 0:
            return None
        safe = re.sub(r'[^A-Za-z0-9._-]+', '_', label or request.node.name)
        out_path = (Path(daily_config.output_dir)
                    / f'daily.{daily_config.now}.monitor.{safe}.jsonl')
        monitor = MachineMonitor(
            out_path,
            interval_sec=interval_sec,
            # Outlive the benchmark timeout so the monitor never stops early.
            max_duration_sec=daily_config.timeout_sec + 300,
            target_device=daily_config.device,
            log_sink=raw_log.write,
        )
        created.append(monitor)
        return monitor

    yield _make

    for monitor in created:
        monitor.stop()


@pytest.fixture
def run_subprocess(daily_config: DailyConfig, raw_log: RawLogSink,
                   request: pytest.FixtureRequest,
                   machine_monitor) -> Callable[..., CmdResult]:
    """Run a shell command, teeing stdout into the session raw log.

    ``cmd`` can be a string (shlex-split on POSIX) or a list (passed through).
    ``cwd`` optionally changes the working directory for the duration of the
    call — used by tests whose scripts rely on relative paths.
    ``monitor`` is an optional MachineMonitor attached to the spawned process.
    When omitted, a per-test monitor is created automatically.
    """
    import os

    def _run(cmd, *, cwd: str | None = None,
             monitor: MachineMonitor | None = None) -> CmdResult:
        active_monitor = monitor or machine_monitor(request.node.name)
        machine = None
        raw_log.write(f'[CMD] {cmd}\n')
        if cwd:
            raw_log.write(f'[CWD] {cwd}\n')

        old_cwd = os.getcwd() if cwd else None
        if cwd:
            os.chdir(cwd)
        try:
            result = run_cmd(cmd, timeout_sec=daily_config.timeout_sec,
                             log_sink=raw_log.write,
                             on_start=active_monitor.start if active_monitor else None)
        finally:
            if active_monitor is not None:
                machine = active_monitor.stop()
            if old_cwd:
                os.chdir(old_cwd)

        result.machine = machine
        raw_log.write(f'[RC ] {result.returncode} '
                      f'(duration {result.duration_sec:.1f}s)\n')
        return result
    return _run


@pytest.fixture
def hw_tracker():
    """Factory returning a fresh HWResourceTracker.

    Usage::

        tracker = hw_tracker()
        tracker.start()
        result = run_subprocess(cmd)
        stats = tracker.stop()   # ResourceStats
    """
    return HWResourceTracker


@pytest.fixture
def record_metrics(request: pytest.FixtureRequest) -> Callable[[dict], None]:
    """Attach a metrics dict to the current test's user_properties.

    pytest-json-report serialises user_properties into the JSON report, where
    each item is a ``[name, value]`` pair. We always use the key ``metrics``
    so the report builder can find it with a single lookup.

    Each call merges into the previous payload. Tests record a minimal dict
    up front (including ``expected_series``) and richer ones later; without
    merging, a crash-time update would drop the earlier keys and the report
    would no longer know how many cases the test should have produced.
    """
    def _record(data: dict[str, Any]) -> None:
        previous: dict[str, Any] = {}
        for name, value in reversed(request.node.user_properties):
            if name == 'metrics' and isinstance(value, dict):
                previous = value
                break
        merged = {**previous, **data}
        # Enforce JSON-serialisability up-front so failures surface here,
        # not when the report plugin tries to write the file.
        json.dumps(merged)
        request.node.user_properties.append(('metrics', merged))
    return _record


# ---------------------------------------------------------------------------
# Logging: quieter pytest capture so raw log stays authoritative
# ---------------------------------------------------------------------------

@pytest.fixture(scope='session', autouse=True)
def _configure_logging():
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s [%(levelname).1s] %(message)s',
                        datefmt='%H:%M:%S')
    yield
