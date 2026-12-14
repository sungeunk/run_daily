from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

import generate_fleet_report
from generate_fleet_report import (
    _apply_cli_overrides,
    _delivery_key,
    _digest_arguments,
    load_config,
    _parse_ov_version,
)
from common.urls import normalize_daily_report_url
from report.fleet import render_fleet_html

pytestmark = pytest.mark.dev_only


def test_normalize_daily_report_url_only_changes_path_segments() -> None:
    url = "https://daily2.example/results/daily2/report.html?source=daily2#daily2"

    assert normalize_daily_report_url(url) == (
        "https://daily2.example/results/daily/report.html?source=daily2#daily2"
    )


def test_fleet_links_normalize_retired_daily_route() -> None:
    base = "https://reports.example/results/daily2"
    digest = {
        "summary": {}, "selection": {},
        "machines": [{
            "machine": "PTLH-01", "status": "failed", "run_id": "current",
            "html_report_url": f"{base}/PTLH-01/current.html",
            "rawlog_path": "/mnt/hdd/daily/data/PTLH-01/2026.10/daily.20261012_1629.raw",
        }],
        "functional_issues": [{
            "machine": "PTLH-01", "outcome": "failed", "model": "llama",
            "last_good_run_id": "previous",
            "last_good_html_report_url": f"{base}/PTLH-01/last-good.html",
        }],
        "top_regressions": [{
            "machine": "PTLH-01", "model": "llama", "precision": "INT4",
            "html_report_url": f"{base}/PTLH-01/current.html",
        }],
    }

    rendered = render_fleet_html(digest, "http://viewer.local", base)

    assert "/daily2/" not in rendered
    assert 'href="https://reports.example/results/daily/PTLH-01/current.html"' in rendered
    assert 'href="https://reports.example/results/daily/PTLH-01/last-good.html"' in rendered
    assert 'href="https://reports.example/results/daily/PTLH-01/2026.10/daily.20261012_1629.raw"' in rendered

    stable = generate_fleet_report._rendered_digest(digest, base)
    assert stable["machines"][0]["html_report_url"].endswith("/daily/PTLH-01/current.html")
    assert stable["functional_issues"][0]["last_good_html_report_url"].endswith(
        "/daily/PTLH-01/last-good.html"
    )
    assert stable["top_regressions"][0]["html_report_url"].endswith(
        "/daily/PTLH-01/current.html"
    )

    fallback = generate_fleet_report._effective_report_url({
        "machine": "PTLH-01", "report_file": "daily.20261012_1629.summary.json",
    }, base)
    assert fallback == "https://reports.example/results/daily/PTLH-01/2026.10/daily.20261012_1629.html"

    digest["machines"][0].pop("html_report_url")
    digest["machines"][0]["report_file"] = "daily.20261012_1629.summary.json"
    fallback_html = render_fleet_html(digest, "http://viewer.local", base)
    assert f'href="{fallback}"' in fallback_html


@pytest.mark.parametrize(
    ("status", "description"),
    [
        ("yellow", "Performance regressions detected."),
        ("green", "All expected machines completed; no failures or performance regressions."),
        ("red", "One or more machines failed."),
        ("incomplete", "Results are missing for some machines."),
    ],
)
def test_render_fleet_html_explains_status(status: str, description: str) -> None:
    rendered = render_fleet_html({"summary": {"status": status}}, "http://viewer.local")

    assert f'</h1>\n<div style="font-size:13px;color:#4b5563;margin:0 0 8px">{description}</div>' in rendered


def test_render_fleet_html_explains_missing_machine_count() -> None:
    rendered = render_fleet_html(
        {"summary": {"status": "incomplete", "expected_machines": 9, "completed_machines": 8}},
        "http://viewer.local",
    )

    assert "Results are missing for 1 of 9 machines." in rendered


def test_render_fleet_html_is_compact_and_links_failed_run() -> None:
    digest = {
        "selection": {
            "ov_build": "23107",
            "purpose": "daily_pipeline timer",
            "triggered_by": "timer",
        },
        "summary": {
            "status": "red",
            "expected_machines": 2,
            "completed_machines": 2,
            "failed_machines": 1,
        },
        "machines": [
            {
                "machine": "LNL-03",
                "run_id": "run good",
                "status": "success",
                "ts": "2026-09-09T23:58:00",
                "duration_sec": 125.0,
                "series_total": 7,
                "series_skipped": 0,
                "series_success": 7,
                "series_failed": 0,
                "report_file": "daily.20260909_2358.summary.json",
                "ov_version": "2026.5",
                "passed_tests": 35,
                "performance": {},
            },
            {
                "machine": "ARLH-01",
                "run_id": "run&bad",
                "status": "failed",
                "ts": "2026-09-09T23:43:00",
                "duration_sec": 2466.0,
                "series_total": 5,
                "series_skipped": 1,
                "series_success": 3,
                "series_failed": 1,
                "report_file": "daily.20260909_2343.summary.json",
                "html_report_url": "https://reports.local/ARLH-01/latest.html",
                "ov_version": "2026.4",
                "passed_tests": 33,
                "failed_tests": 1,
                "skipped_tests": 1,
                "performance": {"regressed": 2},
            },
        ],
        "functional_issues": [{
            "machine": "ARLH-01",
            "run_id": "run&bad",
            "outcome": "failed",
            "nodeid": "test_model[x]",
            "message": "bad <output>\n" + "x" * 300,
            "model": "gemma-2-9b-it",
            "precision": "OV_FP16-4BIT_DEFAULT",
            "last_good_run_id": "last-good",
            "last_good_html_report_url": "https://reports.local/ARLH-01/last-good.html",
        }],
        "top_regressions": [{
            "machine": "ARLH-01",
            "run_id": "run&bad",
            "model": "llama",
            "precision": "INT4",
            "in_token": 32,
            "out_token": 128,
            "exec_mode": "2nd",
            "improvement_pct": -0.125,
            "baseline_value": 100.0,
            "current_value": 112.5,
            "unit": "ms",
            "html_report_url": "https://reports.local/ARLH-01/latest.html",
        }],
        "warnings": ["Machines used different OpenVINO versions."],
    }

    rendered = render_fleet_html(
        digest,
        "http://viewer.local",
        "http://reports.local",
    )

    assert "Completed: <strong>2/2</strong>" in rendered
    assert 'href="http://viewer.local"' in rendered
    assert ">Daily Viewer</a>" in rendered
    assert "🟢" in rendered and "🔴" in rendered
    assert "Total: 5 / Skip: 1 / Success: 3 / Failed: 1" in rendered
    assert "41m" in rendered
    assert "https://reports.local/ARLH-01/latest.html" in rendered
    assert "https://reports.local/ARLH-01/last-good.html" in rendered
    assert "View details" not in rendered
    assert "Regression</th>" in rendered
    assert ">2</td>" in rendered
    assert "in: 32 / out: 128" in rendered
    assert "Second token latency" in rendered
    assert '>12.5%</span>' in rendered
    assert 'title="regression"' in rendered
    assert 'style="color:#b91c1c;font-weight:600"' in rendered
    assert "100.000 ms" in rendered
    assert "112.500 ms" in rendered
    assert "Performance Regressions" in rendered
    assert "Top Performance Regressions" not in rendered
    assert "id=\"performance-regressions\"" in rendered
    assert "function sortFleetTable(header)" in rendered
    assert "data-sort-type=\"number\"" in rendered
    assert 'class="num"' in rendered
    assert ".num{text-align:right;font-variant-numeric:tabular-nums}" in rendered
    assert ">Models</th>" in rendered
    assert ">Attention reason</th>" in rendered
    assert ">Last good</th>" in rendered
    assert "gemma-2-9b-it / OV_FP16-4BIT_DEFAULT" in rendered
    assert "Test assertion failed" in rendered
    assert ">failed<" not in rendered
    assert "test_model[x]" not in rendered
    assert "bad &lt;output&gt;" not in rendered


def test_render_fleet_html_links_raw_log_from_dg2fizz_storage() -> None:
    digest = {
        "summary": {},
        "selection": {},
        "machines": [{
            "machine": "LNL-03",
            "run_id": "run-1",
            "status": "success",
            "rawlog_path": "/mnt/hdd/daily/data/LNL-03/2026.09/daily.20260901_1143.raw",
        }],
    }

    rendered = render_fleet_html(digest, "http://viewer.local", "http://dg2fizz:8081")

    assert (
        'href="http://dg2fizz:8081/daily/LNL-03/2026.09/'
        'daily.20260901_1143.raw"' in rendered
    )


def test_render_fleet_html_keeps_mail_lines_below_limit() -> None:
    machine = {
        "machine": "ARLH-01", "status": "success",
        "report_file": "daily.20261005_2049.summary.json",
        "rawlog_path": "/mnt/hdd/daily/data/ARLH-01/2026.10/daily.20261005_2049.raw",
    }
    digest = {
        "summary": {}, "selection": {},
        "machines": [machine] * 10,
        "top_regressions": [{
            "machine": "ARLH-01", "model": "gemma-3-4b-it",
            "precision": "OV_FP16-4BIT_DEFAULT", "exec_mode": "1st",
            "improvement_pct": -0.18,
        }] * 10,
    }

    rendered = render_fleet_html(
        digest, "http://dg2fizz.ikor.intel.com:8091",
        "http://dg2fizz.ikor.intel.com:8081",
    )

    assert max(len(line.encode("utf-8")) for line in rendered.splitlines()) < 998
    assert rendered.count("daily.20261005_2049.raw") == 20


def test_render_fleet_html_omits_unmatched_raw_log_path() -> None:
    digest = {
        "summary": {},
        "selection": {},
        "machines": [{
            "machine": "LNL-03",
            "status": "success",
            "rawlog_path": "/tmp/daily.20260901_1143.raw",
        }],
    }

    rendered = render_fleet_html(digest, "http://viewer.local", "http://dg2fizz:8081")

    assert ">Raw log</a>" not in rendered


def test_render_fleet_html_omits_untrusted_report_urls() -> None:
    digest = {
        "summary": {},
        "selection": {},
        "machines": [{
            "machine": "LNL-03", "run_id": "run-1", "status": "success",
            "html_report_url": "javascript:alert(1)",
        }],
    }

    rendered = render_fleet_html(digest, "http://viewer.local")

    assert "View details" not in rendered
    assert "javascript:alert" not in rendered
    assert ">HTML report</a>" not in rendered


def test_render_fleet_html_supports_pr_title_and_raw_logs() -> None:
    digest = {
        "selection": {
            "ov_build": "23164",
            "purpose": "PR#38312 onednn 3.14 sungeunk",
            "triggered_by": "sungeunk",
        },
        "summary": {
            "status": "yellow",
            "expected_machines": 1,
            "completed_machines": 1,
            "failed_machines": 0,
        },
        "machines": [{
            "machine": "PTLH-02",
            "run_id": "run-pr",
            "status": "success",
            "rawlog_path": "/var/www/html/daily/PTLH-02/2026.09/daily.20260922_1540.raw",
            "report_file": "daily.20260922_1540.summary.json",
        }],
        "functional_issues": [{
            "machine": "PTLH-02",
            "run_id": "run-pr",
            "outcome": "failed",
            "rawlog_path": "/var/www/html/daily/PTLH-02/2026.09/daily.20260922_1540.raw",
        }],
        "top_regressions": [{
            "machine": "PTLH-02",
            "run_id": "run-pr",
            "model": "gemma-3-4b-it",
            "precision": "OV_FP16-4BIT_DEFAULT",
            "in_token": 1024,
            "out_token": 256,
            "exec_mode": "1st",
            "improvement_pct": -0.08,
            "baseline_value": 180.0,
            "current_value": 194.0,
            "unit": "ms",
        }],
    }

    rendered = render_fleet_html(
        digest,
        "http://viewer.local",
        "http://reports.local",
        title="PR GPU Fleet Review",
    )

    assert "PR GPU Fleet Review" in rendered
    assert "Daily GPU Fleet Summary" not in rendered
    assert "PR#38312 onednn 3.14 sungeunk" in rendered
    assert "Artifacts</th>" in rendered
    assert "Raw log</a>" in rendered
    assert rendered.count("http://reports.local/daily/PTLH-02/2026.09/daily.20260922_1540.raw") == 3
    assert "http://reports.local/daily/PTLH-02/2026.09/daily.20260922_1540.html" in rendered


def test_render_fleet_html_appends_to_existing_viewer_query() -> None:
    digest = {
        "summary": {},
        "selection": {},
        "machines": [{"machine": "LNL-03", "run_id": "run-1", "status": "failed"}],
    }
    rendered = render_fleet_html(digest, "http://viewer.local/?page=fleet")
    assert "run-1" not in rendered


def test_load_config_and_digest_arguments(tmp_path) -> None:
        config_path = tmp_path / "fleet.json"
        config_path.write_text("""{
            "mcp_url": "http://mcp.local",
            "viewer_base_url": "http://viewer.local",
            "purpose": "daily_pipeline timer",
            "triggered_by": "timer",
            "expected_machines": ["LNL-03", "LNL-03", "MTL-01"],
            "mail": {"recipients": ["test@example.com"]}
        }""", encoding="utf-8")

        config = load_config(config_path)
        arguments = _digest_arguments(config, "23107")

        assert config.expected_machines == ("LNL-03", "MTL-01")
        assert arguments["ov_build"] == "23107"
        assert arguments["top_regressions"] == 10
        assert "report_date" not in arguments
        assert "day_start_hour" not in arguments
        assert arguments["purpose"] == "daily_pipeline timer"
        assert arguments["triggered_by"] == "timer"
        assert config.output_dir == (tmp_path / "../output/fleet").resolve()


def test_ov_version_extracts_build_and_sha_and_ignores_suffix() -> None:
        assert _parse_ov_version("2026.5.0-23164-749d332ac8b") == (
            "23164", "749d332ac8b"
        )
        assert _parse_ov_version("2026.5.0-23164-749d332ac8b-PR38312") == (
            "23164", "749d332ac8b"
        )


def test_ov_version_rejects_invalid_format() -> None:
        with pytest.raises(ValueError, match="--ov-ver"):
            _parse_ov_version("23164-749d332ac8b")


def test_sha_override_is_forwarded_to_digest_arguments(tmp_path) -> None:
        config_path = tmp_path / "fleet.json"
        config_path.write_text("""{
            "mcp_url": "http://mcp.local",
            "viewer_base_url": "http://viewer.local",
            "purpose": "PR#38312 onednn 3.14 sungeunk",
            "triggered_by": "sungeunk",
            "expected_machines": ["PTLH-02"]
        }""", encoding="utf-8")

        config = _apply_cli_overrides(
            load_config(config_path),
            argparse.Namespace(
                purpose=None,
                triggered_by=None,
                ov_sha="749d332ac8b",
                machines=None,
                exclude_machine=[],
                title=None,
                output_prefix=None,
            ),
        )

        arguments = _digest_arguments(config, "23164")

        assert config.ov_sha == "749d332ac8b"
        assert arguments["ov_sha"] == "749d332ac8b"


def test_cli_overrides_build_pr_review_scope(tmp_path) -> None:
        config_path = tmp_path / "fleet.json"
        config_path.write_text("""{
            "mcp_url": "http://mcp.local",
            "viewer_base_url": "http://viewer.local",
            "purpose": "daily_pipeline timer",
            "triggered_by": "timer",
            "expected_machines": ["PTLH-01", "PTLH-02", "LNL-03"]
        }""", encoding="utf-8")

        config = _apply_cli_overrides(
            load_config(config_path),
            argparse.Namespace(
                purpose="PR#38312 onednn 3.14 sungeunk",
                triggered_by="sungeunk",
                machines=None,
                exclude_machine=["PTLH-01"],
                title="PR GPU Fleet Review",
                output_prefix="pr-fleet",
            ),
        )

        assert config.purpose == "PR#38312 onednn 3.14 sungeunk"
        assert config.triggered_by == "sungeunk"
        assert config.expected_machines == ("PTLH-02", "LNL-03")
        assert config.report_title == "PR GPU Fleet Review"
        assert config.output_prefix == "pr-fleet"


def _config(tmp_path):
    path = tmp_path / "fleet.json"
    path.write_text("""{
        "mcp_url": "http://mcp.local",
        "viewer_base_url": "http://viewer.local",
        "purpose": "daily_pipeline timer",
        "triggered_by": "timer",
        "expected_machines": ["LNL-03", "MTL-01"],
        "mail": {"recipients": ["test@example.com"]}
    }""", encoding="utf-8")
    return load_config(path)


def test_delivery_key_distinguishes_a_retested_build(tmp_path) -> None:
    """A build that stays current for a second night is re-tested, and that
    is a new report. Keying on the build alone would swallow it."""
    config = _config(tmp_path)
    first = {"machines": [{"run_id": "run-a"}, {"run_id": "run-b"}]}
    retest = {"machines": [{"run_id": "run-c"}, {"run_id": "run-d"}]}

    assert _delivery_key(config, "23107", first) != _delivery_key(config, "23107", retest)


def test_delivery_key_is_stable_for_the_same_runs(tmp_path) -> None:
    config = _config(tmp_path)
    one = {"machines": [{"run_id": "run-a"}, {"run_id": "run-b"}]}
    same_reordered = {"machines": [{"run_id": "run-b"}, {"run_id": "run-a"}]}

    assert _delivery_key(config, "23107", one) == _delivery_key(config, "23107", same_reordered)


def test_delivery_key_ignores_unrendered_improvements(tmp_path) -> None:
    config = _config(tmp_path)
    digest = {"summary": {"status": "green"}, "top_improvements": [{"model": "a"}]}
    changed = {"summary": {"status": "green"}, "top_improvements": [{"model": "b"}]}

    assert _delivery_key(config, "23107", digest) == _delivery_key(config, "23107", changed)

def test_follow_up_is_visible_and_changes_delivery_identity(tmp_path) -> None:
    config = _config(tmp_path)
    event = {
        "machine": "MTL-01", "model": "gemma<2>", "precision": "INT4",
        "in_token": 41, "out_token": 256, "exec_mode": "1st", "unit": "ms",
        "status": "ongoing", "baseline_ov_version": "24227-good",
        "first_bad_ov_version": "24235-bad", "first_bad_ts": "2026-12-08T04:04:00",
        "age_days": 1, "baseline_value": 338.0, "current_value": 3225.0,
        "improvement_pct": -8.54,
    }
    digest = {
        "summary": {"status": "yellow"},
        "machines": [{"machine": "MTL-01", "performance": {"regressed": 0},
                      "unresolved_regressions": 1}],
        "regression_events": [event],
    }
    rendered = render_fleet_html(digest, "http://viewer.local")

    assert "Unresolved Performance Regressions / Recovery" in rendered
    assert "Ongoing" in rendered
    assert "24227-good" in rendered and "24235-bad" in rendered
    assert "2026-12-08 04:04" in rendered
    assert "338.000 ms" in rendered and "3225.000 ms" in rendered
    assert "gemma&lt;2&gt;" in rendered
    assert ">Unresolved</th>" in rendered
    assert "two consecutive" in rendered
    assert "<h3>State definitions</h3>" in rendered
    assert "<strong>Ongoing:</strong>" in rendered
    assert "<strong>Ongoing - confirmed:</strong>" in rendered
    assert "does not identify a guilty commit or prove the root cause" in rendered
    changed = {**digest, "regression_events": [{**event, "status": "recovery_pending"}]}
    assert _delivery_key(config, "24255", digest) != _delivery_key(config, "24255", changed)


def test_open_regression_marks_passing_machine_and_hides_fluctuation() -> None:
    noisy = {
        "machine": "MTL-01", "model": "qwen3-8b", "in_token": 40, "exec_mode": "2nd",
        "status": "fluctuation", "fluctuation_level_pct": 0.066,
        "fluctuation_band_pct": 0.073,
    }
    digest = {
        "summary": {"status": "yellow"},
        "machines": [
            {"machine": "MTL-01", "status": "success", "performance": {"regressed": 0},
             "unresolved_regressions": 1},
            {"machine": "LNL-03", "status": "success", "performance": {"regressed": 0},
             "unresolved_regressions": 0},
        ],
        "regression_events": [{**noisy, "model": "gemma-2", "status": "ongoing"}, noisy],
    }
    rendered = render_fleet_html(digest, "http://viewer.local")

    mtl, lnl = rendered.split("MTL-01</td>", 1)[1], rendered.split("LNL-03</td>", 1)[1]
    assert 'title="yellow"' in mtl[:300] and 'title="success"' in lnl[:300]
    table = rendered.split("Unresolved Performance Regressions", 1)[1].split("</table>")[0]
    assert "gemma-2" in table and "qwen3-8b" not in table
    assert "Excluded as normal fluctuation (1)" in rendered
    assert "6.6% &le; normal 7.3%" in rendered


def test_confirmed_regression_marks_machine_and_fleet_red() -> None:
    event = {"machine": "MTL-01", "model": "gemma-2", "status": "ongoing",
             "confirmed": True}
    digest = {
        "summary": {"status": "red", "failed_machines": 0},
        "machines": [
            {"machine": "MTL-01", "status": "success", "performance": {"regressed": 0},
             "unresolved_regressions": 2, "confirmed_regressions": 1},
        ],
        "regression_events": [event, {**event, "model": "qwen3", "confirmed": False}],
    }
    rendered = render_fleet_html(digest, "http://viewer.local")

    assert 'title="red"' in rendered.split("MTL-01</td>", 1)[1][:300]
    assert "Persistent performance regressions beyond normal fluctuation" in rendered
    assert rendered.count(">Ongoing - confirmed</td>") == 1


@pytest.mark.parametrize("has_fluctuation", [False, True])
def test_state_definitions_require_follow_up_data(has_fluctuation: bool) -> None:
    digest = {
        "regression_events": [
            {"machine": "MTL-01", "model": "qwen3", "status": "fluctuation"},
        ] if has_fluctuation else [],
    }

    rendered = render_fleet_html(digest, "http://viewer.local")

    assert ("<h3>State definitions</h3>" in rendered) is has_fluctuation
    if has_fluctuation:
        assert "<strong>Within normal fluctuation:</strong>" in rendered


def test_delivery_key_ignores_unrendered_machine_fields(tmp_path) -> None:
    config = _config(tmp_path)
    digest = {
        "machines": [{"machine": "LNL-03", "status": "success", "run_id": "run-1"}],
    }
    changed = {
        "machines": [{
            "machine": "LNL-03", "status": "success", "run_id": "run-1",
            "performance": {"improved": 4},
        }],
    }

    assert _delivery_key(config, "23107", digest) == _delivery_key(config, "23107", changed)


def test_load_config_allows_mail_free_dry_run_config(tmp_path) -> None:
        config_path = tmp_path / "fleet.json"
        config_path.write_text("""{
            "mcp_url": "http://mcp.local",
            "viewer_base_url": "http://viewer.local",
            "purpose": "daily_pipeline timer",
            "triggered_by": "scheduler",
            "expected_machines": ["LNL-03"]
        }""", encoding="utf-8")
        assert load_config(config_path).recipients == ()


def test_null_regression_limit_requests_all_rows(tmp_path) -> None:
    config_path = tmp_path / "fleet.json"
    config_path.write_text("""{
        "mcp_url": "http://mcp.local",
        "viewer_base_url": "http://viewer.local",
        "purpose": "daily_pipeline timer",
        "triggered_by": "timer",
        "expected_machines": ["LNL-03"],
        "report": {"top_regressions": null}
    }""", encoding="utf-8")

    assert _digest_arguments(load_config(config_path), "23107")["top_regressions"] == 500


def test_dry_run_reuses_one_mcp_session(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_path = tmp_path / "fleet.json"
    config_path.write_text("""{
        "mcp_url": "http://mcp.local",
        "viewer_base_url": "http://viewer.local",
        "purpose": "daily_pipeline timer",
        "triggered_by": "timer",
        "expected_machines": ["LNL-03"]
    }""", encoding="utf-8")
    calls: list[str] = []

    class Client:
        instances = 0

        def __init__(self, *_args, **_kwargs) -> None:
            Client.instances += 1

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

        def call_json_tool(self, name: str, _arguments: dict):
            calls.append(name)
            if name == "daily_results_list_builds":
                return [{"ov_build": "23107"}]
            return {
                "schema_version": 1,
                "summary": {"status": "green"},
                "selection": {"ov_build": "23107"},
                "machines": [],
            }

    monkeypatch.setattr(generate_fleet_report, "McpHttpClient", Client)
    monkeypatch.setattr(
        generate_fleet_report, "_parse_args",
        lambda: argparse.Namespace(
            config=config_path, build=None, dry_run=True, force=False
        ),
    )

    assert generate_fleet_report.main() == 0
    assert Client.instances == 1
    assert calls == ["daily_results_list_builds", "daily_results_daily_digest"]


@pytest.mark.parametrize(
    "already_sent,force,dry_run,incomplete,render_fails,mail_sent,expected",
    [
        (True, False, False, False, False, True, 5),
        (True, True, False, False, False, True, 0),
        (False, False, False, False, False, True, 0),
        (False, False, False, True, False, True, 4),
        (False, False, False, False, True, True, 2),
        (False, False, False, False, False, False, 3),
        (True, True, False, False, False, False, 3),
        (True, False, True, False, False, True, 0),
    ],
)
def test_delivery_exit_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    already_sent: bool,
    force: bool,
    dry_run: bool,
    incomplete: bool,
    render_fails: bool,
    mail_sent: bool,
    expected: int,
) -> None:
    config = replace(_config(tmp_path), output_dir=tmp_path / "output")
    digest = {"summary": {"status": "INCOMPLETE" if incomplete else "GREEN"}}
    delivery_key = _delivery_key(config, "23107", digest)
    state = {delivery_key: {"ov_build": "23107"}} if already_sent else {}
    render = Mock(return_value="<html>report</html>")
    if render_fails:
        render.side_effect = ValueError("report generation failed")
    send = Mock(return_value=mail_sent)
    write_state = Mock()
    monkeypatch.setattr(
        generate_fleet_report, "_parse_args",
        lambda: argparse.Namespace(config=tmp_path / "fleet.json", dry_run=dry_run, force=force),
    )
    monkeypatch.setattr(generate_fleet_report, "load_config", lambda _path: config)
    monkeypatch.setattr(generate_fleet_report, "McpHttpClient", lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(generate_fleet_report, "latest_build", lambda *_args, **_kwargs: "23107")
    monkeypatch.setattr(generate_fleet_report, "wait_for_digest", lambda *_args, **_kwargs: digest)
    monkeypatch.setattr(generate_fleet_report, "_state", lambda _path: state)
    monkeypatch.setattr(generate_fleet_report, "_write_state", write_state)
    monkeypatch.setattr(generate_fleet_report, "render_fleet_html", render)
    monkeypatch.setattr(generate_fleet_report, "send_mail", send)

    assert generate_fleet_report.main() == expected
    skipped = already_sent and not force and not dry_run
    assert render.call_count == int(not skipped)
    assert send.call_count == int(not skipped and not dry_run and not render_fails)
    assert write_state.call_count == int(not skipped and not dry_run and not render_fails and mail_sent)
    assert len(list(config.output_dir.glob("*.html"))) == int(not skipped and not render_fails)