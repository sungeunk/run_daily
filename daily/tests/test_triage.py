"""Unit tests for the post-run triage gate."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta

import pytest
from triage import failure, finalize, ledger, precheck

TH = precheck.Thresholds(min_worsening=0.05, min_z=3.0)
NOW = datetime(2026, 12, 21, 6, 0, tzinfo=UTC)


def _verdict(model="m", improvement=-0.10, z=5.0, verdict="regressed"):
    return {"model": model, "precision": "p", "exec_mode": "1st", "improvement_pct": improvement,
            "worsening_z": z, "verdict": verdict}


def test_verdicts_screened_by_worsening_and_z():
    rows = [_verdict("big"), _verdict("small", improvement=-0.03), _verdict("noisy", z=2.0),
            _verdict("better", verdict="improved"), _verdict("noz", z=None)]
    keys = sorted(i.key for i in precheck.perf_issues_from_verdicts(rows, TH))
    assert keys == ["performance|big|p", "performance|noz|p"]


def test_trend_requires_ok_status_and_thresholds():
    base = {"model": "m", "precision": "p", "worsening_pct": 0.2, "worsening_z": 9.0, "status": "ok"}
    rows = [base, {**base, "model": "x", "status": "insufficient_data"},
            {**base, "model": "y", "worsening_z": 1.0}]
    assert [i.key for i in precheck.perf_issues_from_trend(rows, TH)] == ["performance|m|p"]


def test_merge_groups_evidence_per_series():
    merged = precheck.merge_issues(precheck.perf_issues_from_verdicts([_verdict()], TH),
                                   precheck.perf_issues_from_trend(
                                       [{"model": "m", "precision": "p", "worsening_pct": 0.1,
                                         "worsening_z": 4.0, "status": "ok"}], TH))
    assert len(merged) == 1
    assert [e["source"] for e in merged[0].evidence] == ["run_verdict", "trend"]


def test_accuracy_and_functional_issues():
    summary = {"analysis": {"output_quality": {"rows": [
        {"model": "a", "precision": "p", "status": "warning", "reasons": ["drop"]},
        {"model": "b", "precision": "p", "status": "pass"}]}}}
    assert [i.key for i in precheck.accuracy_issues(summary)] == ["accuracy|a|p"]
    assert precheck.accuracy_issues(None) == []
    fails = precheck.functional_issues([{"model": "f", "precision": "p", "nodeid": "n", "message": "x"}])
    assert [i.key for i in fails] == ["functional|f|p"]


_OV_ERROR = """[ ERROR ] An exception occurred
[ INFO ] Traceback (most recent call last):
RuntimeError: Exception from src\\inference\\src\\cpp\\core.cpp:135:
Exception from src\\inference\\src\\dev\\plugin.cpp:59:
Check 'it != m_options_map.end()' failed at runtime/plugin_config.hpp:214:
Option not found: sampler_num_threads
[monitor] {'gpu_throttled_sample_ratio': 0.05}
"""


def _raw(*sections: tuple[str, str]) -> str:
    return "".join(f"\n===== TEST START: {n} =====\n{body}\n===== TEST END: {n} =====\n"
                   for n, body in sections)


@pytest.mark.parametrize(("text", "category", "needle"), [
    (_OV_ERROR, "openvino", "Option not found: sampler_num_threads"),
    ("E   AssertionError: llm_bench exited with 3221225477", "crash", "llm_bench exited with 3221225477"),
    ("[cmd_runner] timeout after 1800s, killing", "timeout", "[cmd_runner] timeout after 1800s"),
    ("x\nCL_OUT_OF_RESOURCES returned by clEnqueue", "openvino", "CL_OUT_OF_RESOURCES"),
    ("FileNotFoundError: model.xml", "infra", "FileNotFoundError: model.xml"),
])
def test_signature_categories_and_pattern_matches_rerun(text, category, needle):
    sig = failure.extract(text)
    assert sig.category == category
    assert re.search(sig.pattern, needle)


def test_signature_ignores_pytest_wrapper_and_telemetry():
    sig = failure.extract("E   AssertionError: llm_bench exited with 1; see raw log\n"
                          " 'gpu_throttled_sample_ratio': 0.05, 'error': 'x'")
    assert (sig.category, sig.pattern) == ("unknown", "")


def test_signature_prefers_raw_log_section_and_ignores_line_numbers():
    raw = _raw(("t::a", "ok"), ("t::b", _OV_ERROR))
    moved = _raw(("t::b", _OV_ERROR.replace("hpp:214", "hpp:230")))
    sig = failure.signature_for("t::b", "llm_bench exited with 1", raw)
    assert sig.category == "openvino"
    assert sig.key == failure.signature_for("t::b", "", moved).key
    assert failure.signature_for("t::a", "llm_bench exited with 1", raw).category == "unknown"


def test_functional_issues_group_by_signature_and_flag_run_wide():
    rows = [{"model": m, "precision": "p", "nodeid": f"t::{m}", "message": "", "outcome": "failed"}
            for m in ("a", "b", "c", "d", "e")]
    raw = _raw(*[(f"t::{m}", _OV_ERROR) for m in "abcd"], ("t::e", "FileNotFoundError: x"))
    issues = {i.key: i for i in precheck.functional_issues(rows, raw, total_tests=8)}
    shared = next(i for k, i in issues.items() if k.startswith("functional|*|sig:"))
    assert [a["model"] for a in shared.details["affected"]] == ["a", "b", "c", "d"]
    assert shared.details["scope"] == "run_wide"
    assert issues["functional|e|p"].details["signature"]["category"] == "infra"
    assert precheck.functional_issues(rows[:1], raw, total_tests=40)[0].details["scope"] == "single"


def test_history_marks_skip_runs_without_the_test():
    rows = [{"failed": True, "ran": True}, {"failed": False, "ran": False},
            {"failed": False, "ran": True}]
    assert precheck.history_marks(rows) == "PF"


def test_ledger_retries_pending_until_exhausted_and_skips_triaged():
    old = (NOW - timedelta(days=3)).isoformat()
    entries = {"p|pending": {"status": "pending", "attempts": 1, "updated_at": old},
               "p|spent": {"status": "pending", "attempts": 2, "updated_at": old},
               "p|done": {"status": "triaged", "updated_at": old},
               "p|legacy": {"triaged_at": old},
               "p|expired": {"status": "triaged", "updated_at": (NOW - timedelta(days=20)).isoformat()}}
    keys = ["p|pending", "p|spent", "p|done", "p|legacy", "p|expired", "p|fresh"]
    assert ledger.classify(keys, entries, NOW, ttl_days=14) == {
        "new": ["p|expired", "p|fresh"], "retry": ["p|pending"],
        "triaged": ["p|done", "p|legacy"], "exhausted": ["p|spent"]}

    ledger.mark_pending(entries, ["p|pending", "p|expired"], {"run_id": "r2"}, NOW)
    assert entries["p|pending"]["attempts"] == 2
    assert entries["p|expired"]["attempts"] == 1 and entries["p|expired"]["status"] == "pending"
    ledger.mark_triaged(entries, {"p|pending": "range-found"}, NOW)
    assert entries["p|pending"]["status"] == "triaged"
    assert entries["p|pending"]["outcome"] == "range-found"


def test_ledger_prune_reports_recovered_and_round_trips(tmp_path):
    entries = {"a": {"status": "triaged", "updated_at": NOW.isoformat()},
               "b": {"status": "pending", "updated_at": NOW.isoformat()}}
    assert ledger.prune(entries, {"a"}, NOW, ttl_days=14) == ["b"]
    path = tmp_path / "ledger.json"
    ledger.save(path, entries)
    assert ledger.load(path) == {"a": entries["a"]}


def test_robust_cv_needs_five_values_and_ignores_outliers():
    assert precheck.robust_cv([1.0, 1.0, 1.0, 1.0]) is None
    cv = precheck.robust_cv([100, 101, 99, 100, 100, 250])
    assert cv is not None and cv < 0.02


def test_env_diff_reports_changed_fields_only():
    good = {"ov_version": "a", "genai_version": "g1", "gpu_driver_version": "d"}
    bad = {"ov_version": "b", "genai_version": "g1", "gpu_driver_version": "d"}
    assert precheck.env_diff(good, bad) == {"ov_version": ["a", "b"]}
    assert precheck.env_diff(None, bad) == {}


def test_finalize_drops_unknown_keys_and_rejects_bad_schema():
    offered = ["k1", "k2", "k3"]
    assert finalize.normalize_outcome({"outcome": "range-found"}, offered)["outcome"] == "incomplete"
    assert finalize.normalize_outcome(
        {"schema_version": 1, "outcome": "made-up"}, offered)["outcome"] == "incomplete"
    out = finalize.normalize_outcome(
        {"schema_version": 1, "outcome": "range-found", "issue_key": "k1",
         "rejected": [{"key": "k2", "reason": "noise"}, {"key": "zzz"}],
         "known": [{"key": "k3", "links": ["CVS-1"]}]}, offered)
    assert finalize.triaged_keys(out) == {"k1": "range-found", "k2": "noise", "k3": "known-issue"}


def test_finalize_leaves_chosen_issue_pending_when_incomplete():
    out = finalize.normalize_outcome(
        {"schema_version": 1, "outcome": "incomplete", "issue_key": "k1",
         "rejected": [{"key": "k2"}]}, ["k1", "k2"])
    assert finalize.triaged_keys(out) == {"k2": "noise"}


def test_sha_of_prefers_ov_sha_then_version_suffix():
    assert precheck.sha_of({"ov_sha": "abc1234"}) == "abc1234"
    assert precheck.sha_of({"ov_version": "2027.0.0-24462-4efc9a53879"}) == "4efc9a53879"
    assert precheck.sha_of({"ov_version": "custom"}) is None
    assert precheck.sha_of(None) is None
