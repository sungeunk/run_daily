"""Tests for the count-based viewer queries and machine-state attribution."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import pandas as pd

pytestmark = pytest.mark.dev_only

DAILY_DIR = Path(__file__).resolve().parent.parent
if str(DAILY_DIR) not in sys.path:
    sys.path.insert(0, str(DAILY_DIR))

from analysis.functional import aggregate_functional  # noqa: E402
from data import read as q  # noqa: E402
from data import write as w  # noqa: E402
from data.ingest import writer  # noqa: E402
from data.ingest.loader_new import _cases, _skipped_cases, classify_run_kind  # noqa: E402
from data.ingest.record import IssueRow, MonitorRow, PerfRow, RunRecord  # noqa: E402

MACHINE = "TEST-01"
BASE_TS = datetime(2026, 1, 1, 12, 0)


def _record(idx: int, *, value: float, run_kind: str = "daily",
            model: str = "llama",
            monitor: MonitorRow | None = None,
            triggered_by: str | None = None) -> RunRecord:
    ts = BASE_TS + timedelta(days=idx)
    rec = RunRecord(
        run_id=f"run-{idx:03d}",
        source_format="new",
        report_file=f"daily.{idx}.summary.json",
        machine=MACHINE,
        ts=ts,
        purpose=run_kind,
        triggered_by=triggered_by,
        run_kind=run_kind,
    )
    rec.perf.append(PerfRow(model, "INT4", 32, 128, "2nd", value, "ms"))
    if monitor is not None:
        rec.monitor.append(monitor)
    return rec


@pytest.fixture()
def db(tmp_path: Path) -> Path:
    path = tmp_path / "test.duckdb"
    con = writer.connect(path)
    writer.ensure_schema(con)
    con.close()
    return path


def _write(db_path: Path, records: list[RunRecord]) -> None:
    con = writer.connect(db_path)
    writer.ensure_schema(con)
    for rec in records:
        writer.upsert_run(con, rec)
    con.close()


class TestRunKind:
    def test_triggered_by_is_persisted(self, db: Path):
        _write(db, [_record(0, value=100.0, triggered_by="scheduler")])
        con = writer.connect(db)
        try:
            row = con.execute(
                "SELECT triggered_by FROM runs WHERE run_id = 'run-000'"
            ).fetchone()
        finally:
            con.close()
        assert row == ("scheduler",)

    def test_triggered_by_is_inferred_from_purpose_suffix(self):
        assert q.parse_triggered_by("daily pipeline sungeunk") == "sungeunk"
        assert q.parse_triggered_by("daily_pipeline timer") == "timer"
        assert q.parse_triggered_by("daily timer") == "timer"
        assert q.parse_triggered_by("daily_CB timer") == "timer"
        assert q.parse_triggered_by("manual timer") is None
        assert q.parse_triggered_by("daily_CB jenkins-user") == "jenkins-user"

    def test_legacy_timer_identity_is_backfilled(self, db: Path):
        scheduled = _record(0, value=100.0)
        scheduled.purpose = "daily timer"
        unrelated = _record(1, value=101.0)
        unrelated.purpose = "manual timer"
        _write(db, [scheduled, unrelated])

        con = writer.connect(db)
        try:
            writer.ensure_schema(con)
            rows = con.execute(
                "SELECT run_id, triggered_by FROM runs ORDER BY run_id"
            ).fetchall()
        finally:
            con.close()

        assert rows == [("run-000", "timer"), ("run-001", None)]

    def test_pr_and_test_runs_are_not_daily(self):
        assert classify_run_kind("PR-1234 validation") == "pr"
        assert classify_run_kind("jenkins test build") == "test"
        assert classify_run_kind("daily_CB") == "daily"
        assert classify_run_kind(None) == "manual"

    def test_pr_number_separators(self):
        for text in ("PR#36380 - SlideWindowSize sdpa", "pr 36380", "pr_36380"):
            assert classify_run_kind(text) == "pr", text

    def test_daily_variants_are_recognised(self):
        assert classify_run_kind("daily timer") == "daily"
        assert classify_run_kind("nightly") == "daily"

    def test_short_tokens_do_not_match_inside_words(self):
        # 'ci' must not match 'precision', 'pr' must not match 'preview'.
        assert classify_run_kind("precision sweep") == "manual"
        assert classify_run_kind("preview build") == "manual"


class TestDailyDigest:
    @staticmethod
    def _cycle_run(run_id: str, machine: str, ts, build: str,
                   *, triggered_by: str = "timer", sha: str = "abc"):
        rec = _record(0, value=100.0, triggered_by=triggered_by)
        rec.run_id = run_id
        rec.machine = machine
        rec.ts = ts
        rec.ov_build = build
        rec.ov_sha = sha
        rec.ov_version = f"2026.5.0-{build}-{sha}"
        rec.purpose = "daily_pipeline timer"
        rec.total_tests = rec.passed_tests = 1
        rec.failed_tests = rec.error_tests = rec.skipped_tests = 0
        return rec

    def test_groups_a_build_across_midnight_and_keeps_the_newest_run(self, db: Path):
        """Machines start their nightly run at their own local times, so the
        batch straddles midnight. A calendar date splits it; the build does
        not, and within the build only the newest run per machine counts."""
        stale = self._cycle_run("run-stale", MACHINE,
                                datetime(2026, 1, 1, 17, 30), "23107")
        late = self._cycle_run("run-late", MACHINE,
                               datetime(2026, 1, 1, 23, 50), "23107")
        # Next calendar day, same nightly batch.
        past_midnight = self._cycle_run("run-midnight", "TEST-02",
                                        datetime(2026, 1, 2, 0, 11), "23107")
        next_build = self._cycle_run("run-next", MACHINE,
                                     datetime(2026, 1, 2, 23, 50), "23120")
        other_trigger = self._cycle_run("run-manual", "TEST-02",
                                        datetime(2026, 1, 2, 1, 0), "23107",
                                        triggered_by="someone-else")
        _write(db, [stale, late, past_midnight, next_build, other_trigger])

        digest = q.daily_digest(
            db,
            ov_build="23107",
            purpose="daily_pipeline timer",
            triggered_by="timer",
            expected_machines=[MACHINE, "TEST-02", "MISSING"],
        )

        assert digest["selection"]["ov_build"] == "23107"
        assert digest["summary"]["status"] == "incomplete"
        assert digest["summary"]["completed_machines"] == 2
        rows = {row["machine"]: row for row in digest["machines"]}
        # Newest of the two runs this machine made on the build.
        assert rows[MACHINE]["run_id"] == "run-late"
        assert rows[MACHINE]["candidate_count"] == 2
        # Grouped in despite falling on the next calendar day.
        assert rows["TEST-02"]["run_id"] == "run-midnight"
        assert rows["MISSING"]["status"] == "missing"
        assert rows[MACHINE]["viewer_query"] == "?run_id=run-late"

    def test_digest_can_filter_same_build_by_sha(self, db: Path):
        target = self._cycle_run("run-target", MACHINE,
                                 datetime(2026, 1, 1, 23, 50), "23107",
                                 sha="targetsha")
        same_build_other_sha = self._cycle_run(
            "run-other-sha", MACHINE,
            datetime(2026, 1, 2, 23, 50), "23107", sha="othersha",
        )
        _write(db, [target, same_build_other_sha])

        digest = q.daily_digest(
            db,
            ov_build="23107",
            ov_sha="targetsha",
            purpose="daily_pipeline timer",
            triggered_by="timer",
            expected_machines=[MACHINE],
        )

        rows = {row["machine"]: row for row in digest["machines"]}
        assert digest["selection"]["ov_sha"] == "targetsha"
        assert rows[MACHINE]["run_id"] == "run-target"
        assert rows[MACHINE]["ov_sha"] == "targetsha"

    def test_retested_build_warns_once_instead_of_naming_every_machine(self, db: Path):
        """A build kept for a second night is re-tested fleet-wide, so every
        machine having two candidates is the norm and must not read as an
        anomaly report listing all of them."""
        recs = []
        for machine in (MACHINE, "TEST-02"):
            recs.append(self._cycle_run(f"{machine}-n1", machine,
                                        datetime(2026, 1, 1, 23, 50), "23107"))
            recs.append(self._cycle_run(f"{machine}-n2", machine,
                                        datetime(2026, 1, 2, 23, 50), "23107"))
        _write(db, recs)

        digest = q.daily_digest(
            db,
            ov_build="23107",
            purpose="daily_pipeline timer",
            triggered_by="timer",
            expected_machines=[MACHINE, "TEST-02"],
        )

        rows = {row["machine"]: row for row in digest["machines"]}
        assert rows[MACHINE]["run_id"] == f"{MACHINE}-n2"
        warnings = digest["warnings"]
        assert any("re-tested" in w for w in warnings), warnings
        assert not any("Multiple eligible runs existed" in w for w in warnings), warnings

    def test_unknown_build_reports_every_machine_missing(self, db: Path):
        _write(db, [self._cycle_run("run-1", MACHINE,
                                    datetime(2026, 1, 1, 23, 50), "23107")])

        digest = q.daily_digest(
            db,
            ov_build="99999",
            purpose="daily_pipeline timer",
            triggered_by="timer",
            expected_machines=[MACHINE],
        )

        assert digest["summary"]["status"] == "incomplete"
        assert digest["summary"]["completed_machines"] == 0

    def test_infer_series_is_not_counted_as_success(self, db: Path):
        """series_success is measured against expected_cases, which sums the
        tests' expected_series and so counts the token family only. Letting
        the infer twin in pushes success past total, and series_failed's
        max(0, ...) then clamps a genuinely missing series to zero."""
        rec = self._cycle_run("run-000", MACHINE,
                              datetime(2026, 1, 1, 23, 50), "23107")
        # Two token series were expected; one landed, and it carries an
        # infer twin. The second token series never arrived.
        rec.expected_cases = 2
        rec.skipped_cases = 0
        rec.perf.append(PerfRow("llama", "INT4", 32, 128, "2nd-infer", 99.0, "ms"))
        _write(db, [rec])

        digest = q.daily_digest(
            db,
            ov_build="23107",
            purpose="daily_pipeline timer",
            triggered_by="timer",
            expected_machines=[MACHINE],
        )

        row = {r["machine"]: r for r in digest["machines"]}[MACHINE]
        assert row["series_success"] == 1, "the infer twin is not a success"
        assert row["series_failed"] == 1, "the missing token series must show"

    def _regression_cycle(self, db: Path, values: list[float],
                          alert_idx: int = 1, *,
                          additional_alerts: tuple[int, ...] = ()) -> list[RunRecord]:
        records = [
            self._cycle_run(
                f"cycle-{idx}", MACHINE, BASE_TS + timedelta(days=idx), str(24227 + idx),
            )
            for idx in range(len(values))
        ]
        for idx, (record, value) in enumerate(zip(records, values)):
            is_alert = idx == alert_idx or idx in additional_alerts
            record.perf[0].value = value
            record.expected_cases = 1
            record.analysis = {
                "overall_status": "yellow" if is_alert else "green",
                "baseline": {"run_id": f"cycle-{max(0, idx - 1)}"},
                "performance": {
                    "compared": 1, "improved": 0,
                    "same": int(not is_alert),
                    "regressed": int(is_alert),
                },
                "regressions": [{
                    "model": "llama", "precision": "INT4", "in_token": 32,
                    "out_token": 128, "exec_mode": "2nd", "unit": "ms",
                    "baseline_value": values[idx - 1], "current_value": value,
                    "improvement_pct": -(value - values[idx - 1]) / values[idx - 1],
                    "verdict": "regressed",
                }] if is_alert else [],
            }
        _write(db, records)
        return records

    def _follow_up(self, db: Path, record: RunRecord) -> dict:
        return q.daily_digest(
            db, ov_build=record.ov_build, purpose="daily_pipeline timer",
            triggered_by="timer", expected_machines=[MACHINE], top_regressions=0,
        )

    def test_stable_daily_delta_keeps_original_regression_open(self, db: Path):
        records = self._regression_cycle(db, [100, 130, 129, 100, 100])

        digest = self._follow_up(db, records[2])

        assert digest["top_regressions"] == []
        assert digest["machines"][0]["performance"]["regressed"] == 0
        assert digest["machines"][0]["unresolved_regressions"] == 1
        assert digest["summary"]["status"] == "yellow"
        event, = digest["regression_events"]
        assert event["status"] == "ongoing"
        assert event["baseline_run_id"] == records[0].run_id
        assert event["baseline_ov_version"] == records[0].ov_version
        assert event["first_bad_ov_version"] == records[1].ov_version
        assert event["baseline_value"] == 100
        assert event["current_value"] == 129
        assert event["improvement_pct"] == pytest.approx(-0.29)
        assert event["age_days"] == 1

    @pytest.mark.parametrize("outside_window", [False, True])
    def test_follow_up_uses_a_21_day_window_from_the_selected_run(
            self, db: Path, outside_window: bool) -> None:
        records = self._regression_cycle(db, [100, 130, 129])
        records[-1].ts = records[1].ts + timedelta(
            days=21, seconds=int(outside_window),
        )
        _write(db, [records[-1]])

        digest = self._follow_up(db, records[-1])

        assert digest["machines"][0]["unresolved_regressions"] == int(not outside_window)
        assert digest["regression_events_total"] == int(not outside_window)
        assert digest["summary"]["status"] == ("green" if outside_window else "yellow")
        if outside_window:
            assert digest["regression_events"] == []
        else:
            event, = digest["regression_events"]
            assert event["first_bad_run_id"] == records[1].run_id
            assert event["age_days"] == 21

    def test_expired_alert_does_not_shadow_a_recent_reference(self, db: Path) -> None:
        records = self._regression_cycle(
            db, [100, 130, 130, 160, 159], additional_alerts=(3,),
        )
        for idx in range(2, len(records)):
            records[idx].ts = BASE_TS + timedelta(days=57 + idx)
        _write(db, records)

        digest = self._follow_up(db, records[-1])

        event, = digest["regression_events"]
        assert event["first_bad_run_id"] == records[3].run_id
        assert event["baseline_run_id"] == records[2].run_id
        assert event["baseline_value"] == 130
        assert event["age_days"] == 1
        assert digest["machines"][0]["unresolved_regressions"] == 1
        assert digest["regression_events_total"] == 1

    @pytest.mark.parametrize(("level", "expected"), [(109, "fluctuation"), (120, "ongoing")])
    def test_open_alert_within_prior_fluctuation_is_excluded(
            self, db: Path, level: float, expected: str):
        history = [100, 101, 99, 110, 100, 98, 111, 100, 101, 99]
        records = self._regression_cycle(
            db, [*history, 130, level, level], alert_idx=len(history))

        digest = self._follow_up(db, records[-1])

        event, = digest["regression_events"]
        assert event["status"] == expected
        assert event["fluctuation_band_pct"] == pytest.approx(0.1121, abs=0.001)
        unresolved = 0 if expected == "fluctuation" else 1
        assert digest["machines"][0]["unresolved_regressions"] == unresolved
        assert event["confirmed"] is bool(unresolved)
        assert digest["machines"][0]["confirmed_regressions"] == unresolved
        assert digest["summary"]["status"] == ("green" if unresolved == 0 else "red")

    def test_alert_without_fluctuation_history_is_not_confirmed(self, db: Path):
        records = self._regression_cycle(db, [100, 130, 129, 128, 130])

        digest = self._follow_up(db, records[-1])

        event, = digest["regression_events"]
        assert event["status"] == "ongoing" and event["confirmed"] is False
        assert digest["summary"]["status"] == "yellow"

    def test_normal_fluctuation_uses_only_the_reference_model_cache(self, db: Path) -> None:
        records = self._regression_cycle(db, [150] * 13 + [100] * 7 + [130] * 3, 20)
        for idx, record in enumerate(records):
            record.model_cache = "cache-a" if idx < 13 else "cache-b"
        _write(db, records)

        digest = self._follow_up(db, records[-1])

        event, = digest["regression_events"]
        assert event["status"] == "ongoing" and event["confirmed"] is True
        assert digest["summary"]["status"] == "red"

    def test_old_cache_alert_does_not_shadow_an_alert_in_a_new_cache(self, db: Path) -> None:
        records = self._regression_cycle(
            db, [100, 130] + [100] * 7 + [130] * 3, additional_alerts=(9,),
        )
        for idx, record in enumerate(records):
            record.model_cache = "cache-a" if idx < 2 else "cache-b"
        _write(db, records)

        digest = self._follow_up(db, records[-1])
        events = {event["first_bad_run_id"]: event for event in digest["regression_events"]}

        assert events[records[1].run_id]["status"] == "unknown"
        assert events[records[1].run_id]["current_value"] is None
        assert events[records[9].run_id]["confirmed"] is True
        assert digest["machines"][0]["unresolved_regressions"] == 2
        assert digest["summary"]["status"] == "red"

    def test_recovery_does_not_drop_a_new_alert_on_the_same_run(self, db: Path) -> None:
        records = self._regression_cycle(
            db, [100, 130, 90, 102, 102], additional_alerts=(3,),
        )

        events = self._follow_up(db, records[3])["regression_events"]
        assert {event["status"] for event in events} == {"new", "recovered"}
        digest = self._follow_up(db, records[4])
        event, = digest["regression_events"]
        assert event["baseline_value"] == 90
        assert event["first_bad_run_id"] == records[3].run_id
        assert event["status"] == "ongoing"
        assert digest["machines"][0]["performance"]["regressed"] == 0
        assert digest["summary"]["status"] == "yellow"

    def test_ingested_threshold_is_used_to_confirm_recovery(self, db: Path) -> None:
        records = self._regression_cycle(db, [100, 130, 104, 104])
        records[1].analysis["config_snapshot"] = {"pct_threshold": 0.03}
        _write(db, [records[1]])

        digest = self._follow_up(db, records[-1])

        event, = digest["regression_events"]
        assert event["status"] == "ongoing"
        assert event["recovery_tolerance"] == pytest.approx(0.03)
        assert digest["machines"][0]["unresolved_regressions"] == 1

    def test_follow_up_limits_detail_without_capping_alert_counts(self, db: Path) -> None:
        records = self._regression_cycle(db, [100] * 7 + [130] * 3, alert_idx=7)
        models = [f"model-{idx:02}" for idx in range(51)]
        for record in records:
            sample = record.perf[0]
            record.perf = [PerfRow(model, "INT4", 32, 128, "2nd", sample.value, "ms")
                           for model in models]
            record.expected_cases = len(models)
        alert = records[7].analysis
        alert["performance"].update(compared=len(models), regressed=len(models))
        alert["regressions"] = [{**alert["regressions"][0], "model": model}
                                for model in models]
        _write(db, records)

        digest = self._follow_up(db, records[-1])

        assert len(digest["regression_events"]) == 50
        assert digest["regression_events_total"] == 51
        assert digest["machines"][0]["unresolved_regressions"] == 51
        assert digest["machines"][0]["confirmed_regressions"] == 51
        assert digest["summary"]["status"] == "red"
        assert any("Showing 50 of 51" in warning for warning in digest["warnings"])

    def test_recovery_needs_two_consecutive_runs_and_can_reopen(self, db: Path):
        records = self._regression_cycle(db, [100, 130, 103, 130, 103, 102, 125])
        records[-1].analysis = records[1].analysis
        _write(db, [records[-1]])

        pending = self._follow_up(db, records[2])
        assert pending["regression_events"][0]["status"] == "recovery_pending"
        assert pending["summary"]["status"] == "yellow"
        assert self._follow_up(db, records[3])["regression_events"][0]["status"] == "ongoing"
        assert self._follow_up(db, records[4])["regression_events"][0]["recovery_count"] == 1
        recovered = self._follow_up(db, records[5])
        assert recovered["regression_events"][0]["status"] == "recovered"
        assert recovered["machines"][0]["unresolved_regressions"] == 0
        assert recovered["summary"]["status"] == "green"
        reopened = self._follow_up(db, records[6])
        assert reopened["regression_events"][0]["status"] == "new"
        assert reopened["regression_events"][0]["first_bad_run_id"] == records[6].run_id

    @pytest.mark.parametrize("change", ["missing", "tokens", "unit", "invalid", "cache"])
    def test_unmatched_measurement_never_clears_alert(self, db: Path, change: str):
        records = self._regression_cycle(db, [100, 130, 102, 101, 100])
        record = records[3]
        if change == "missing":
            record.perf.clear()
        elif change == "tokens":
            record.perf[0].in_token = 64
        elif change == "unit":
            record.perf[0].unit = "s"
        elif change == "cache":
            records[0].model_cache = records[1].model_cache = "original"
            record.model_cache = "replacement"
            records[4].model_cache = "original"
            _write(db, records[:2])
            _write(db, [records[4]])
        else:
            record.perf[0].value = float("nan")
        _write(db, [record])

        unknown = self._follow_up(db, record)
        assert unknown["regression_events"][0]["status"] == "unknown"
        assert unknown["summary"]["status"] == "yellow"
        assert any("recovery is unknown" in warning for warning in unknown["warnings"])
        assert self._follow_up(db, records[4])["regression_events"][0]["status"] == "recovery_pending"

    @pytest.mark.parametrize("scope", ["trigger", "purpose", "excluded", "partial"])
    def test_ineligible_runs_do_not_confirm_recovery(self, db: Path, scope: str):
        records = self._regression_cycle(db, [100, 130, 102, 101, 100])
        record = records[3]
        if scope == "trigger":
            record.triggered_by = "manual"
        elif scope == "purpose":
            record.purpose = "PR validation"
        elif scope == "partial":
            record.test_filter = "llama"
        _write(db, [record])
        if scope == "excluded":
            w.add_exclusion(db, record.run_id, MACHINE, "20260104_1200", "test")

        event, = self._follow_up(db, records[4])["regression_events"]
        assert event["status"] == "recovered"
        # Only the eligible samples (cycle-2 and cycle-4) count.
        assert event["recovery_count"] == 2

    def test_throughput_direction_is_preserved_within_the_history_window(self, db: Path):
        records = self._regression_cycle(db, [100, 70, 71])
        for record in records:
            record.perf[0].unit = "tps"
        records[1].analysis["regressions"][0]["unit"] = "tps"
        records[1].analysis["regressions"][0]["improvement_pct"] = -0.3
        records[2].ts += timedelta(days=20)
        _write(db, records)

        event, = self._follow_up(db, records[2])["regression_events"]
        assert event["status"] == "ongoing"
        assert event["improvement_pct"] == pytest.approx(-0.29)
        assert event["age_days"] == 21

    def test_later_alert_does_not_replace_reference_and_infer_is_diagnostic(self, db: Path):
        records = self._regression_cycle(db, [100, 130, 140])
        records[2].analysis = {
            **records[1].analysis,
            "baseline": {"run_id": records[1].run_id},
            "regressions": [
                {**records[1].analysis["regressions"][0], "baseline_value": 130},
                {**records[1].analysis["regressions"][0], "exec_mode": "2nd-infer"},
            ],
        }
        _write(db, [records[2]])

        event, = self._follow_up(db, records[2])["regression_events"]
        assert event["baseline_value"] == 100
        assert event["first_bad_run_id"] == records[1].run_id

    def test_missing_historical_details_are_not_reported_as_healthy(self, db: Path):
        records = self._regression_cycle(db, [100, 130, 100, 100])
        records[1].analysis["performance"]["regressed"] = 2
        _write(db, [records[1]])

        digest = self._follow_up(db, records[3])

        assert digest["summary"]["status"] == "yellow"
        assert digest["regression_events"][0]["status"] == "recovered"
        assert any("coverage is incomplete" in warning for warning in digest["warnings"])

    def test_mtl_ww50_regression_stays_visible(self, db: Path):
        records = self._regression_cycle(db, [338.27917, 3227.38892, 3225.13184])
        for record, version in zip(records, (
            "2027.0.0-24227-f32f9967126",
            "2027.0.0-24235-68beeef5156",
            "2027.0.0-24255-43afa564d34",
        )):
            record.ov_version = version
            record.ov_build = version.split("-")[1]
        _write(db, records)

        event, = self._follow_up(db, records[2])["regression_events"]
        assert event["status"] == "ongoing"
        assert event["baseline_ov_version"] == records[0].ov_version
        assert event["first_bad_ov_version"] == records[1].ov_version
        assert -event["improvement_pct"] * 100 == pytest.approx(853.39, abs=0.01)

    def test_missing_machine_keeps_open_alert_unknown(self, db: Path):
        self._regression_cycle(db, [100, 130])
        other = self._cycle_run("other", "TEST-02", BASE_TS + timedelta(days=2), "24255")
        _write(db, [other])

        digest = q.daily_digest(
            db, ov_build="24255", purpose="daily_pipeline timer",
            triggered_by="timer", expected_machines=[MACHINE, "TEST-02"],
        )

        assert digest["summary"]["status"] == "incomplete"
        assert digest["machines"][0]["unresolved_regressions"] == 1
        event, = digest["regression_events"]
        assert event["status"] == "unknown"
        assert event["current_value"] is None

    def test_run_detail_returns_exact_run_and_issues(self, db: Path):
        rec = _record(0, value=100.0, triggered_by="scheduler")
        rec.total_tests, rec.passed_tests, rec.failed_tests = 1, 0, 1
        rec.error_tests = rec.skipped_tests = 0
        rec.issues.append(IssueRow(
            nodeid="tests/test_llm.py::test_model",
            outcome="failed",
            message="boom",
            model="llama",
            precision="INT4",
        ))
        _write(db, [rec])

        detail = q.run_detail(db, rec.run_id).iloc[0]
        issues = q.functional_issues_for_runs(db, (rec.run_id,))

        assert detail["triggered_by"] == "scheduler"
        assert detail["failed_tests"] == 1
        assert issues.iloc[0]["message"] == "boom"


class TestCohort:
    def test_recent_runs_uses_count_not_days(self, db: Path):
        _write(db, [_record(i, value=100.0) for i in range(20)])
        cohort = q.recent_runs(db, MACHINE, limit=5)
        assert len(cohort) == 5
        # oldest first, newest last
        assert cohort.iloc[-1]["run_id"] == "run-019"
        assert cohort.iloc[0]["run_id"] == "run-015"

    def test_pr_runs_excluded_by_default(self, db: Path):
        records = [_record(i, value=100.0) for i in range(3)]
        records.append(_record(3, value=999.0, run_kind="pr"))
        _write(db, records)

        default_cohort = q.recent_runs(db, MACHINE, limit=10)
        assert "run-003" not in set(default_cohort["run_id"])

        both = q.recent_runs(db, MACHINE, limit=10, run_kinds=("daily", "pr"))
        assert "run-003" in set(both["run_id"])

    def test_runs_with_too_few_series_are_dropped(self, db: Path):
        # A partial run would otherwise collapse the common-series
        # intersection every cohort view is built on.
        records = []
        for i in range(3):
            rec = _record(i, value=100.0)
            for n in range(4):
                rec.perf.append(
                    PerfRow(f"m{n}", "INT4", 32, 128, "2nd", 50.0, "ms"))
            records.append(rec)
        records.append(_record(3, value=100.0))
        _write(db, records)

        cohort = q.recent_runs(db, MACHINE, limit=10, min_success_series=3)
        assert "run-003" not in set(cohort["run_id"])
        assert len(cohort) == 3

        unfiltered = q.recent_runs(db, MACHINE, limit=10)
        assert "run-003" in set(unfiltered["run_id"])


class TestSeriesTrend:
    def test_regression_detected_against_run_history(self, db: Path):
        records = [_record(i, value=100.0) for i in range(10)]
        records += [_record(i, value=120.0) for i in range(10, 12)]
        _write(db, records)

        trend = q.series_trend(db, MACHINE, recent_runs_n=2, history_runs_n=10)
        assert len(trend) == 1
        row = trend.iloc[0]
        assert row["status"] == "ok"
        assert row["recent_n"] == 2
        assert row["history_n"] == 10
        # ms is lower-is-better, so a rise is a regression (positive worsening)
        assert row["worsening_pct"] == pytest.approx(0.20)

    def test_pr_run_does_not_pollute_history(self, db: Path):
        records = [_record(i, value=100.0) for i in range(10)]
        records.append(_record(10, value=500.0, run_kind="pr"))
        records.append(_record(11, value=100.0))
        _write(db, records)

        trend = q.series_trend(db, MACHINE, recent_runs_n=1, history_runs_n=10)
        row = trend.iloc[0]
        assert row["worsening_pct"] == pytest.approx(0.0)

    def test_model_filter_limits_series(self, db: Path):
        records = []
        for i in range(6):
            rec = _record(i, value=100.0, model="llama")
            rec.perf.append(PerfRow("qwen", "INT4", 32, 128, "2nd", 50.0, "ms"))
            records.append(rec)
        _write(db, records)

        trend = q.series_trend(db, MACHINE, recent_runs_n=1, history_runs_n=5,
                               models=["qwen"])
        assert set(trend["model"]) == {"qwen"}

    def test_insufficient_history_is_flagged(self, db: Path):
        _write(db, [_record(i, value=100.0) for i in range(3)])
        trend = q.series_trend(db, MACHINE, recent_runs_n=1, history_runs_n=2)
        assert trend.iloc[0]["status"] == "insufficient_data"


class TestGeomean:
    def test_common_series_only_ignores_partial_runs(self, db: Path):
        records = []
        for i in range(3):
            rec = _record(i, value=100.0, model="llama")
            if i < 2:
                rec.perf.append(
                    PerfRow("qwen", "INT4", 32, 128, "2nd", 400.0, "ms"))
            records.append(rec)
        _write(db, records)

        run_ids = q.recent_runs(db, MACHINE, limit=3)["run_id"].tolist()
        geo = q.geomean_for_runs(db, run_ids)
        # 'qwen' is missing from the newest run, so it must not move the curve.
        assert geo["geomean"].nunique() == 1


class TestTrendAwareCompare:
    def test_compare_reports_history_context(self, db: Path):
        records = [_record(i, value=100.0) for i in range(10)]
        records.append(_record(10, value=130.0))
        _write(db, records)

        df = q.compare_runs_with_trend(db, MACHINE, "run-010", "run-009",
                                       history_runs_n=10)
        assert len(df) == 1
        row = df.iloc[0]
        assert row["value_a"] == 130.0
        assert row["value_b"] == 100.0
        assert row["median_a"] == pytest.approx(100.0)
        assert row["trend_context"] == "outside_history"

    def test_stable_series_is_within_history(self, db: Path):
        records = [_record(i, value=100.0 + (i % 2)) for i in range(11)]
        _write(db, records)

        df = q.compare_runs_with_trend(db, MACHINE, "run-010", "run-009",
                                       history_runs_n=10)
        assert df.iloc[0]["trend_context"] in {"within_history", "unknown"}

    def test_stored_regression_does_not_hide_other_series(self, db: Path):
        """analysis_comparisons only ever names the top regressions, so a
        stored row for one model must not make fetch_run_comparison return
        only that model -- every series either run reports has to be there,
        with the stored row overriding its own verdict/history only."""
        baseline = _record(0, value=655.8, model="gemma-2-9b-it")
        baseline.perf.append(PerfRow("llama", "INT4", 32, 128, "2nd", 100.0, "ms"))
        current = _record(1, value=779.8, model="gemma-2-9b-it")
        current.perf.append(PerfRow("llama", "INT4", 32, 128, "2nd", 90.0, "ms"))
        current.analysis = {
            "overall_status": "yellow",
            "baseline": {"run_id": baseline.run_id},
            "performance": {"compared": 2, "improved": 1, "same": 0,
                           "regressed": 1},
            "top_regressions": [
                {"model": "gemma-2-9b-it", "precision": "INT4", "in_token": 32,
                 "out_token": 128, "exec_mode": "2nd", "unit": "ms",
                 "current_value": 779.8, "baseline_value": 655.8,
                 "improvement_pct": -0.189, "verdict": "regressed",
                 "history_count": 10, "history_median": 642.9,
                 "reference_source": "baseline"},
            ],
        }
        _write(db, [baseline, current])

        df = q.fetch_run_comparison(db, current.run_id, baseline.run_id)

        assert set(df["model"]) == {"gemma-2-9b-it", "llama"}
        regressed = df[df["model"] == "gemma-2-9b-it"].iloc[0]
        assert regressed["verdict"] == "regressed"
        assert regressed["history_median"] == pytest.approx(642.9)
        assert regressed["reference_source"] == "baseline"
        improved = df[df["model"] == "llama"].iloc[0]
        assert improved["value_a"] == 90.0 and improved["value_b"] == 100.0
        assert pd.isna(improved["reference_source"])


class TestMachineState:
    def test_monitor_summary_is_ingested(self, db: Path):
        monitor = MonitorRow(
            nodeid="tests/test_llm.py::test_llama",
            model="llama",
            samples=100,
            gpu_clock_mhz_mean=2000.0,
            gpu_clock_max_mhz=2400.0,
            throttled_sample_ratio=0.0,
        )
        _write(db, [_record(0, value=100.0, monitor=monitor)])

        health = q.machine_health_for_runs(db, ["run-000"])
        assert len(health) == 1
        assert health.iloc[0]["gpu_clock_ratio"] == pytest.approx(2000 / 2400)

    def test_throttled_run_is_classified(self, db: Path):
        monitor = MonitorRow(nodeid="t", model="llama", samples=10,
                             gpu_clock_mhz_mean=2000.0,
                             gpu_clock_max_mhz=2400.0,
                             throttled_sample_ratio=0.9)
        _write(db, [_record(0, value=100.0, monitor=monitor)])
        health = q.machine_health_for_runs(db, ["run-000"])
        assert q.classify_machine_state(health.iloc[0]) == "throttled"

    def test_brief_throttling_is_not_flagged(self, db: Path):
        # Short throttle stretches show up in nearly every run, so one test
        # blipping must not label the whole run machine-limited.
        brief = MonitorRow(nodeid="a", model="llama", samples=100,
                           gpu_clock_mhz_mean=2350.0,
                           gpu_clock_max_mhz=2400.0,
                           throttled_sample_ratio=0.08)
        clean = MonitorRow(nodeid="b", model="qwen", samples=100,
                           gpu_clock_mhz_mean=2350.0,
                           gpu_clock_max_mhz=2400.0,
                           throttled_sample_ratio=0.0)
        rec = _record(0, value=100.0, monitor=brief)
        rec.monitor.append(clean)
        _write(db, [rec])
        health = q.machine_health_for_runs(db, ["run-000"])
        assert q.classify_machine_state(health.iloc[0]) == "stable"

    def test_low_clock_ratio_is_throttled(self, db: Path):
        monitor = MonitorRow(nodeid="t", model="llama", samples=10,
                             gpu_clock_mhz_mean=1000.0,
                             gpu_clock_max_mhz=2400.0,
                             throttled_sample_ratio=0.0)
        _write(db, [_record(0, value=100.0, monitor=monitor)])
        health = q.machine_health_for_runs(db, ["run-000"])
        assert q.classify_machine_state(health.iloc[0]) == "throttled"

    def test_stable_machine(self, db: Path):
        monitor = MonitorRow(nodeid="t", model="llama", samples=10,
                             gpu_clock_mhz_mean=2350.0,
                             gpu_clock_max_mhz=2400.0,
                             throttled_sample_ratio=0.0)
        _write(db, [_record(0, value=100.0, monitor=monitor)])
        health = q.machine_health_for_runs(db, ["run-000"])
        assert q.classify_machine_state(health.iloc[0]) == "stable"

    def test_missing_telemetry_is_unknown(self, db: Path):
        _write(db, [_record(0, value=100.0)])
        assert q.machine_health_for_runs(db, ["run-000"]).empty


class TestCaseCounts:
    def test_skipped_cases_sums_expected_series(self):
        summary = {
            "tests": [
                # One pytest test can stand for several benchmark cases.
                {"outcome": "skipped", "metrics": {"expected_series": 4}},
                {"outcome": "skipped", "metrics": {"expected_series": 2}},
                {"outcome": "passed", "metrics": {"expected_series": 8}},
            ],
        }
        assert _skipped_cases(summary) == 6

    def test_missing_expected_series_counts_as_zero(self):
        summary = {"tests": [{"outcome": "skipped", "metrics": {}}]}
        assert _skipped_cases(summary) == 0

    def test_expected_cases_counts_every_outcome(self):
        summary = {
            "tests": [
                {"outcome": "passed", "metrics": {"expected_series": 8}},
                {"outcome": "failed", "metrics": {"expected_series": 4}},
                {"outcome": "skipped", "metrics": {"expected_series": 2}},
            ],
        }
        assert _cases(summary) == 14

    def test_expected_cases_comes_from_the_run_itself(self, db: Path):
        # The run declares 4 cases but produced 1, so 3 are unaccounted for
        # even though the machine has never produced more than 1.
        rec = _record(0, value=100.0)
        rec.expected_cases = 4
        rec.skipped_cases = 1
        _write(db, [rec])

        row = q.machines_overview(db, [MACHINE]).iloc[0]
        assert row["success_cases"] == 1
        assert row["expected_cases"] == 4

    def test_expected_cases_falls_back_to_the_machines_best_run(self, db: Path):
        # Runs ingested before ``expected_cases`` existed: a run that broke
        # early must not lower what the machine is expected to produce,
        # otherwise its failures would vanish from the table.
        healthy = _record(0, value=100.0)
        healthy.perf.append(PerfRow("qwen", "INT4", 32, 128, "2nd", 50.0, "ms"))
        healthy.perf.append(PerfRow("qwen", "INT4", 64, 128, "2nd", 55.0, "ms"))
        broken = _record(1, value=100.0)
        _write(db, [healthy, broken])

        ov = q.machines_overview(db, [MACHINE])
        row = ov.iloc[0]
        assert row["success_cases"] == 1
        assert row["expected_cases"] == 3

    def test_infer_twin_does_not_inflate_success_cases(self, db: Path):
        # success_cases is weighed against expected_cases, which counts the
        # token family only, so counting the infer twin would report more
        # cases than the run could ever have been expected to produce.
        rec = _record(0, value=100.0)
        rec.expected_cases = 2
        rec.skipped_cases = 0
        rec.perf.append(PerfRow("llama", "INT4", 32, 128, "2nd-infer", 99.0, "ms"))
        _write(db, [rec])

        row = q.machines_overview(db, [MACHINE]).iloc[0]
        assert row["success_cases"] == 1
        assert row["expected_cases"] == 2


class TestSuccessCounts:
    def test_infer_twin_is_not_a_benchmark_case(self, db: Path):
        """The viewer's 'Success count' row predates the infer family and is
        read against expected_cases, which counts the token family only."""
        rec = _record(0, value=100.0)
        rec.perf.append(PerfRow("llama", "INT4", 32, 128, "2nd-infer", 99.0, "ms"))
        rec.perf.append(PerfRow("qwen", "INT4", 32, 128, "1st", 70.0, "ms"))
        rec.perf.append(PerfRow("qwen", "INT4", 32, 128, "1st-infer", 69.0, "ms"))
        _write(db, [rec])

        assert q.success_counts(db, ["run-000"]) == {"run-000": 2}


class TestFleetStatus:
    def _full(self, idx: int) -> RunRecord:
        rec = _record(idx, value=100.0)
        rec.perf.append(PerfRow("qwen", "INT4", 32, 128, "2nd", 50.0, "ms"))
        rec.total_tests, rec.passed_tests = 2, 2
        rec.failed_tests = rec.error_tests = rec.skipped_tests = 0
        rec.expected_cases = 2
        return rec

    def test_partial_run_is_not_a_success(self, db: Path):
        # A run that only measured a fraction of the suite must not be
        # reported as the machine's last success.
        partial = self._full(1)
        partial.perf.pop()
        partial.total_tests = partial.passed_tests = 1
        partial.expected_cases = 1
        _write(db, [self._full(0), partial])

        row = q.machines_overview(db, [MACHINE]).iloc[0]
        assert row["latest_failed"]
        assert row["last_success_stamp"] == "20260101_1200"
        assert row["last_fail_stamp"] == "20260102_1200"

    def test_status_and_stamps_agree(self, db: Path):
        broken = self._full(1)
        broken.failed_tests, broken.passed_tests = 1, 1
        broken.perf.pop()
        _write(db, [self._full(0), broken])

        row = q.machines_overview(db, [MACHINE]).iloc[0]
        assert row["latest_failed"]
        assert row["last_fail_stamp"] == row["stamp"]

    def test_clean_run_is_not_a_failure(self, db: Path):
        _write(db, [self._full(0), self._full(1)])

        row = q.machines_overview(db, [MACHINE]).iloc[0]
        assert not row["latest_failed"]
        assert row["last_success_stamp"] == row["stamp"]
        assert row["last_fail_stamp"] is None

    def test_failed_models_are_named(self, db: Path):
        broken = self._full(1)
        broken.failed_tests, broken.passed_tests = 1, 1
        broken.perf.pop()
        broken.issues.append(IssueRow(
            nodeid="tests/test_llm_benchmark.py::test_llm_benchmark[qwen]",
            outcome="failed", model="qwen", precision="INT4"))
        _write(db, [self._full(0), broken])

        row = q.failing_models_overview(db, [MACHINE]).iloc[0]
        assert row["model"] == "qwen"
        assert not row["failed_before"]

    def test_a_model_failing_before_is_flagged(self, db: Path):
        records = []
        for i in range(2):
            rec = self._full(i)
            rec.failed_tests, rec.passed_tests = 1, 1
            rec.perf.pop()
            rec.issues.append(IssueRow(
                nodeid="tests/test_llm_benchmark.py::test_llm_benchmark[qwen]",
                outcome="failed", model="qwen", precision="INT4"))
            records.append(rec)
        _write(db, records)

        row = q.failing_models_overview(db, [MACHINE]).iloc[0]
        assert row["failed_before"]
        assert row["failed_runs"] == 2
        assert row["first_seen"] == "20260101_1200"

    def test_model_cache_change_is_flagged(self, db: Path):
        # The model passed on the old cache, then failed on the new one.
        passing = self._full(0)
        passing.model_cache = "WW24_llm-optimum_2026.3.0-22130"

        records = [passing]
        for i in (1, 2):
            rec = self._full(i)
            rec.model_cache = "WW35_llm-optimum_2026.4.0-22930-RC1"
            rec.failed_tests, rec.passed_tests = 1, 1
            rec.perf.pop()
            rec.issues.append(IssueRow(
                nodeid="tests/test_llm_benchmark.py::test_llm_benchmark[qwen]",
                outcome="failed", model="qwen", precision="INT4"))
            records.append(rec)
        _write(db, records)

        row = q.failing_models_overview(db, [MACHINE]).iloc[0]
        assert row["model_cache"] == "WW35_llm-optimum_2026.4.0-22930-RC1"
        # The immediately preceding run already used the new cache; the
        # comparison must reach back to the last run the model passed in.
        assert row["last_pass_model_cache"] == "WW24_llm-optimum_2026.3.0-22130"
        assert row["last_pass_stamp"] == "20260101_1200"
        assert row["model_cache_changed"]


class TestCurrentBuildAnchor:
    def _full(self, idx: int, purpose: str = "daily") -> RunRecord:
        rec = _record(idx, value=100.0)
        rec.purpose = purpose
        rec.perf.append(PerfRow("qwen", "INT4", 32, 128, "2nd", 50.0, "ms"))
        rec.total_tests, rec.passed_tests = 2, 2
        rec.failed_tests = rec.error_tests = rec.skipped_tests = 0
        rec.expected_cases = 2
        return rec

    def test_master_pipeline_only_in_dashboard_scope(self, db: Path):
        versions = [
            "2026.5.0-23408-8fb83963347",
            "2026.5.0-23448-852353a50b7-pull/38441/head",
            "2026.5.0-23449-852353a50b7-release",
            "2026.5.0-23450-852353a50b7",
            "2026.5.0-23451-852353a50b7",
        ]
        records = [self._full(idx, purpose="daily_pipeline timer")
                   for idx in range(len(versions))]
        for record, version in zip(records, versions):
            record.ov_version = version
        records[-2].purpose = "daily timer"
        _write(db, records)

        scope = ("daily_pipeline timer",)
        expected = [versions[-1], versions[0]]
        points = q.build_points(db, [MACHINE], run_kinds=scope)
        overview = q.machines_overview(db, [MACHINE], run_kinds=scope)
        matrix = q.geomean_matrix(db, [MACHINE], run_kinds=scope)
        assert list(points["ov_version"]) == expected
        assert overview.iloc[0]["ov_version"] == versions[-1]
        assert set(matrix["ov_version"]) == set(expected)

    def test_anchor_moves_the_current_run(self, db: Path):
        _write(db, [self._full(i) for i in range(3)])
        anchor = BASE_TS + timedelta(days=1)

        assert q.machines_overview(db, [MACHINE]).iloc[0]["stamp"] \
            == "20260103_1200"
        row = q.machines_overview(db, [MACHINE], as_of_ts=anchor).iloc[0]
        assert row["stamp"] == "20260102_1200"
        # Age is measured from the anchor, not from now, or a historical view
        # would report the whole fleet as stale.
        assert row["age_hours"] == pytest.approx(0.0, abs=1e-6)

    def test_anchor_trims_the_geomean_trend(self, db: Path):
        _write(db, [self._full(i) for i in range(3)])
        anchor = BASE_TS + timedelta(days=1)

        matrix = q.geomean_matrix(db, [MACHINE], as_of_ts=anchor)
        assert set(matrix["stamp"]) == {"20260101_1200", "20260102_1200"}

    def test_anchored_run_keeps_its_failures(self, db: Path):
        broken = self._full(1)
        broken.failed_tests, broken.passed_tests = 1, 1
        broken.perf.pop()
        broken.issues.append(IssueRow(
            nodeid="tests/test_llm_benchmark.py::test_llm_benchmark[qwen]",
            outcome="failed", model="qwen", precision="INT4"))
        _write(db, [self._full(0), broken, self._full(2)])
        anchor = BASE_TS + timedelta(days=1)

        assert q.failing_models_overview(db, [MACHINE]).empty
        row = q.failing_models_overview(db, [MACHINE],
                                        as_of_ts=anchor).iloc[0]
        assert row["model"] == "qwen"

    def test_build_points_are_labelled_by_date_stamp_and_purpose(self, db: Path):
        _write(db, [self._full(0), self._full(1, purpose="PR-1234 sdpa fix")])

        points = q.build_points(db, [MACHINE], run_kinds=None)
        assert list(points["stamp"]) == ["20260102_1200", "20260101_1200"]
        assert points.iloc[0]["run_date"] == "2026-01-02"
        assert points.iloc[0]["purpose"] == "PR-1234 sdpa fix"
        assert points.iloc[0]["machines"] == MACHINE


class TestPartialRuns:
    """``runs.test_filter`` is the authoritative partial-run signal.

    A narrowed run still measures full token lengths and the full iteration
    count, so its numbers stay comparable — it just covers fewer series. That
    makes it usable in a trend but unsafe as a cohort-wide baseline.
    """

    def test_full_run_is_not_partial(self, db: Path):
        _write(db, [_record(0, value=100.0)])
        with q._read_only(db) as con:
            assert con.execute(
                "SELECT is_partial FROM runs_with_flags").fetchone()[0] is False

    def test_test_filter_marks_a_run_partial(self, db: Path):
        rec = _record(0, value=100.0)
        rec.test_filter = "llama"
        _write(db, [rec])
        with q._read_only(db) as con:
            assert con.execute(
                "SELECT is_partial FROM runs_with_flags").fetchone()[0] is True

    def test_skipped_cases_alone_do_not_mark_a_run_partial(self, db: Path):
        # Measured on the central DB, 117 of 208 daily runs skip at least one
        # case. Treating a skip as a narrowing would empty the baseline
        # cohort, so selected_cases deliberately does not subtract them.
        rec = _record(0, value=100.0)
        rec.expected_cases = 10
        rec.selected_cases = 10
        rec.skipped_cases = 4
        _write(db, [rec])
        with q._read_only(db) as con:
            assert con.execute(
                "SELECT is_partial FROM runs_with_flags").fetchone()[0] is False

    def test_partial_run_is_not_the_machines_latest(self, db: Path):
        full = _record(0, value=100.0)
        narrowed = _record(1, value=100.0)
        narrowed.test_filter = "llama"
        _write(db, [full, narrowed])
        with q._read_only(db) as con:
            latest = con.execute(
                "SELECT run_id FROM latest_run_per_machine").fetchone()[0]
        assert latest == "run-000"


class TestShortRunColumnIsGone:
    def test_a_legacy_short_run_column_is_dropped_on_next_ingest(self, db: Path):
        con = writer.connect(db)
        con.execute("ALTER TABLE runs ADD COLUMN IF NOT EXISTS short_run BOOLEAN DEFAULT FALSE")
        con.close()

        _write(db, [_record(0, value=100.0)])

        con = writer.connect(db)
        cols = {r[0] for r in con.execute("DESCRIBE runs").fetchall()}
        # The teardown that DuckDB forces (views + indexes) must be rebuilt.
        views = {r[0] for r in con.execute(
            "SELECT view_name FROM duckdb_views() WHERE NOT internal").fetchall()}
        indexes = {r[0] for r in con.execute(
            "SELECT index_name FROM duckdb_indexes() WHERE table_name = 'runs'").fetchall()}
        rows = con.execute("SELECT count(*) FROM runs").fetchone()[0]
        con.close()

        assert "short_run" not in cols
        assert {"runs_with_flags", "perf_flat", "perf_stats",
                "latest_run_per_machine"} <= views
        assert {"idx_runs_ts_machine", "idx_runs_machine_ts"} <= indexes
        assert rows == 1

    def test_drop_is_a_noop_once_the_column_is_gone(self, db: Path):
        _write(db, [_record(0, value=100.0)])
        con = writer.connect(db)
        writer.ensure_schema(con)  # second pass must not disturb anything
        indexes = {r[0] for r in con.execute(
            "SELECT index_name FROM duckdb_indexes() WHERE table_name = 'runs'").fetchall()}
        con.close()
        assert {"idx_runs_ts_machine", "idx_runs_machine_ts"} <= indexes


class TestExclusionsReachTheBaseline:
    def test_excluded_run_is_dropped_from_perf_stats(self, db: Path):
        _write(db, [_record(i, value=100.0) for i in range(3)])
        w.add_exclusion(db, "run-001", MACHINE, "20260102_1200", "bad build")
        with q._read_only(db) as con:
            ids = {r[0] for r in con.execute(
                "SELECT run_id FROM perf_stats").fetchall()}
        assert ids == {"run-000", "run-002"}

    def test_excluded_run_is_not_the_machines_latest(self, db: Path):
        _write(db, [_record(i, value=100.0) for i in range(2)])
        w.add_exclusion(db, "run-001", MACHINE, "20260102_1200", "bad build")
        with q._read_only(db) as con:
            latest = con.execute(
                "SELECT run_id FROM latest_run_per_machine").fetchone()[0]
        assert latest == "run-000"

    def test_excluded_run_is_dropped_from_series_history(self, db: Path):
        _write(db, [_record(i, value=100.0) for i in range(3)])
        w.add_exclusion(db, "run-001", MACHINE, "20260102_1200", "bad build")
        hist = q.series_history(db, MACHINE, "llama", "INT4", 32, 128, "2nd",
                                days=100_000)
        assert len(hist) == 2

    def test_a_reason_is_required(self, db: Path):
        _write(db, [_record(0, value=100.0)])
        with pytest.raises(ValueError, match="reason is required"):
            w.add_exclusion(db, "run-000", MACHINE, "20260101_1200", "   ")

    def test_explicit_run_picker_still_sees_an_excluded_run(self, db: Path):
        # perf_flat exposes `excluded` as a column instead of filtering it, so
        # the Excel tab can still select an excluded run on purpose.
        _write(db, [_record(i, value=100.0) for i in range(2)])
        w.add_exclusion(db, "run-001", MACHINE, "20260102_1200", "bad build")
        rows = q.perf_for_runs(db, ["run-001"])
        assert len(rows) == 1


class TestTrendGuards:
    """``series_history`` / ``trend_regressions`` were the only two query
    paths applying neither the run-kind nor the exclusion filter."""

    def test_series_history_excludes_pr_runs_by_default(self, db: Path):
        records = [_record(i, value=100.0) for i in range(3)]
        records.append(_record(3, value=999.0, run_kind="pr"))
        _write(db, records)

        default = q.series_history(db, MACHINE, "llama", "INT4", 32, 128,
                                   "2nd", days=100_000)
        assert len(default) == 3
        assert 999.0 not in set(default["value"])

        both = q.series_history(db, MACHINE, "llama", "INT4", 32, 128, "2nd",
                                days=100_000, run_kinds=("daily", "pr"))
        assert len(both) == 4

    def test_series_history_accepts_free_text_run_kind(self, db: Path):
        # The Run-kinds selector accepts free-typed text, matched against
        # purpose/description — so perf_flat must expose both columns.
        _write(db, [_record(0, value=100.0)])
        assert len(q.series_history(db, MACHINE, "llama", "INT4", 32, 128,
                                    "2nd", days=100_000,
                                    run_kinds=("daily",))) == 1
        assert len(q.series_history(db, MACHINE, "llama", "INT4", 32, 128,
                                    "2nd", days=100_000,
                                    run_kinds=("nonesuch",))) == 0

    def test_trend_regressions_excludes_pr_runs_by_default(self, db: Path):
        records = [_record(i, value=100.0) for i in range(10)]
        # A burst of slow PR runs in the recent window must not read as a
        # regression of the daily build.
        records += [_record(i, value=400.0, run_kind="pr")
                    for i in range(10, 16)]
        _write(db, records)

        default = q.trend_regressions(db, MACHINE, recent_days=100_000,
                                      baseline_days=100_000)
        assert default.iloc[0]["recent_n"] == 10
        assert default.iloc[0]["recent_median"] == 100.0

        both = q.trend_regressions(db, MACHINE, recent_days=100_000,
                                   baseline_days=100_000,
                                   run_kinds=("daily", "pr"))
        assert both.iloc[0]["recent_n"] == 16

    def test_trend_regressions_excludes_excluded_runs(self, db: Path):
        _write(db, [_record(i, value=100.0) for i in range(5)])
        w.add_exclusion(db, "run-002", MACHINE, "20260103_1200", "bad build")

        trend = q.trend_regressions(db, MACHINE, recent_days=100_000,
                                    baseline_days=100_000)
        assert trend.iloc[0]["recent_n"] == 4


class TestShortDeviceName:
    @pytest.mark.parametrize("full,expected", [
        ("Intel(R) Arc(TM) 140T GPU (16GB) (iGPU)", "140T"),
        ("Intel(R) Arc(TM) B580 Graphics (dGPU)", "B580"),
        ("Intel(R) Arc(TM) 140V GPU (16GB) (iGPU)", "140V"),
        ("Intel(R) Arc(TM) B390 GPU (iGPU)", "B390"),
        ("Intel(R) Arc(TM) Pro B70 Graphics (dGPU)", "B70"),
        ("Intel(R) Arc(TM) A770 Graphics (dGPU)", "A770"),
    ])
    def test_model_token_is_extracted(self, full, expected):
        assert q.short_device_name(full) == expected

    def test_name_without_model_token_stays_readable(self):
        assert q.short_device_name("Intel(R) Arc(TM) Graphics (iGPU)") == "Arc"

    def test_missing_name_is_empty(self):
        assert q.short_device_name(None) == ""


class TestAttribution:
    def test_regression_on_disturbed_machine_is_machine_attributed(self):
        assert q.attribute_regression("regressed", "throttled") == "likely-machine"
        assert q.attribute_regression("regressed", "fluctuating") == "likely-machine"

    def test_regression_on_stable_machine_is_code_attributed(self):
        assert q.attribute_regression("regressed", "stable") == "likely-code"

    def test_unknown_machine_state_is_inconclusive(self):
        assert q.attribute_regression("regressed", "unknown") == "inconclusive"

    def test_non_regression_is_not_attributed(self):
        assert q.attribute_regression("same", "throttled") == "n/a"


class TestFunctionalModelColumn:
    def test_model_is_extracted_from_metrics(self):
        summary = {
            "totals": {"total": 1, "passed": 0, "failed": 1,
                       "error": 0, "skipped": 0},
            "tests": [{
                "nodeid": "tests/test_llm_benchmark.py::test_llm[case-1]",
                "outcome": "failed",
                "failure": "boom",
                # Recorded before the benchmark runs, so a failed test still
                # says which model it was exercising.
                "metrics": {"model": "llama-2-7b", "precision": "INT4"},
            }],
        }
        result = aggregate_functional(summary)
        assert len(result.issues) == 1
        assert result.issues[0].model == "llama-2-7b"
        assert result.issues[0].precision == "INT4"

    def test_missing_metrics_leaves_model_none(self):
        summary = {
            "totals": {"total": 1, "passed": 0, "failed": 1,
                       "error": 0, "skipped": 0},
            "tests": [{"nodeid": "t::x", "outcome": "failed"}],
        }
        issue = aggregate_functional(summary).issues[0]
        assert issue.model is None
        assert issue.precision is None

    def test_issues_round_trip_through_db_with_model(self, db: Path):
        _write(db, [_record(0, value=100.0)])
        con = writer.connect(db)
        con.execute(
            "INSERT INTO functional_issues "
            "(run_id, nodeid, outcome, message, model, precision) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ["run-000", "t::a", "failed", "boom", "qwen", "INT4"],
        )
        con.close()

        issues = q.functional_issues_for_runs(db, ["run-000"])
        assert issues.iloc[0]["model"] == "qwen"
        assert issues.iloc[0]["precision"] == "INT4"

    def test_model_filter_selects_matching_issues(self, db: Path):
        _write(db, [_record(0, value=100.0)])
        con = writer.connect(db)
        con.executemany(
            "INSERT INTO functional_issues "
            "(run_id, nodeid, outcome, message, model, precision) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [["run-000", "t::a", "failed", "", "qwen", "INT4"],
             ["run-000", "t::b", "failed", "", "llama", "INT4"]],
        )
        con.close()

        issues = q.functional_issues_for_runs(db, ["run-000"], models=["qwen"])
        assert set(issues["nodeid"]) == {"t::a"}

    def test_legacy_rows_without_model_stay_visible(self, db: Path):
        _write(db, [_record(0, value=100.0)])
        con = writer.connect(db)
        con.execute(
            "INSERT INTO functional_issues (run_id, nodeid, outcome, message) "
            "VALUES (?, ?, ?, ?)",
            ["run-000", "t::legacy", "failed", "old row"],
        )
        con.close()

        issues = q.functional_issues_for_runs(db, ["run-000"], models=["qwen"])
        assert "t::legacy" in set(issues["nodeid"])


class TestAnalysisIngest:
    """T2: the machine's verdict has to reach the central DB.

    Analysis runs on the benchmark machine and lands in its local DB and in
    the summary JSON. Only the summary travels, and ingest used to drop its
    `analysis` block — so the central tables were empty and every fleet
    report read "Performance comparison unavailable" for the whole fleet.
    """

    ANALYSIS = {
        "overall_status": "yellow",
        "baseline": {"run_id": "base-1", "stamp": "20260910_2358"},
        "performance": {"compared": 81, "improved": 0, "same": 78,
                        "regressed": 3, "unavailable": 76},
        "functional": {"total": 35, "passed": 34, "failed": 1, "error": 1,
                       "skipped": 1, "issue_count": 2},
        "top_regressions": [
            {"model": "gemma-2-9b-it", "precision": "INT4", "in_token": 1033,
             "out_token": 256, "exec_mode": "1st", "unit": "ms",
             "current_value": 779.8, "baseline_value": 655.8,
             "improvement_pct": -0.189, "verdict": "regressed",
             "history_count": 10, "history_median": 642.9,
             "reference_source": "baseline"},
        ],
        "regressions": [
            {"model": "gemma-2-9b-it", "precision": "INT4", "in_token": 1033,
             "out_token": 256, "exec_mode": "1st", "unit": "ms",
             "current_value": 779.8, "baseline_value": 655.8,
             "improvement_pct": -0.189, "verdict": "regressed",
             "history_count": 10, "history_median": 642.9,
             "reference_source": "baseline"},
            {"model": "llama-3", "precision": "INT4", "in_token": 32,
             "out_token": 128, "exec_mode": "2nd", "unit": "ms",
             "current_value": 22.5, "baseline_value": 20.0,
             "improvement_pct": -0.125, "verdict": "regressed",
             "history_count": 10, "history_median": 20.0,
             "reference_source": "baseline"},
        ],
    }

    def _write_with_analysis(self, db: Path, analysis):
        rec = _record(0, value=100.0, triggered_by="timer")
        rec.analysis = analysis
        _write(db, [rec])
        return rec

    def test_summary_analysis_block_reaches_the_aggregate_tables(self, db: Path):
        self._write_with_analysis(db, self.ANALYSIS)

        con = writer.connect(db)
        try:
            result = con.execute(
                "SELECT overall_status, baseline_run_id, compared_count, "
                "improved_count, same_count, regressed_count, "
                "functional_fail_count FROM analysis_results").fetchone()
            comparisons = con.execute(
                "SELECT model, exec_mode, verdict, reference_source "
                "FROM analysis_comparisons").fetchall()
        finally:
            con.close()

        assert result == ("yellow", "base-1", 81, 0, 78, 3, 2)
        assert comparisons == [
            ("gemma-2-9b-it", "1st", "regressed", "baseline"),
            ("llama-3", "2nd", "regressed", "baseline"),
        ]

    def test_digest_counts_verdicts_from_the_aggregate_not_the_top_rows(
            self, db: Path):
        """Only the top regressions travel, so counting analysis_comparisons
        would report 1 regressed out of 1 and call the machine 100%
        regressed. The totals must come from analysis_results."""
        rec = _record(0, value=100.0, triggered_by="timer")
        rec.purpose = "daily_pipeline timer"
        rec.ov_build = "23107"
        rec.total_tests = rec.passed_tests = 1
        rec.failed_tests = rec.error_tests = rec.skipped_tests = 0
        rec.analysis = self.ANALYSIS
        _write(db, [rec])

        digest = q.daily_digest(
            db, ov_build="23107", purpose="daily_pipeline timer",
            triggered_by="timer", expected_machines=[MACHINE])

        perf = {r["machine"]: r for r in digest["machines"]}[MACHINE]["performance"]
        assert perf == {"improved": 0, "same": 78, "regressed": 3,
                        "compared": 81}

    def test_a_run_without_analysis_writes_nothing(self, db: Path):
        self._write_with_analysis(db, None)
        con = writer.connect(db)
        try:
            assert con.execute("SELECT count(*) FROM analysis_results").fetchone()[0] == 0
        finally:
            con.close()

    def test_digest_returns_all_regressions_and_per_run_html_url(self, db: Path):
        rec = _record(0, value=100.0, triggered_by="timer")
        rec.purpose = "daily_pipeline timer"
        rec.ov_build = "23107"
        rec.report_file = "daily.20260913_2342.summary.json"
        rec.total_tests = rec.passed_tests = 1
        rec.analysis = self.ANALYSIS
        _write(db, [rec])

        digest = q.daily_digest(
            db, ov_build="23107", purpose="daily_pipeline timer",
            triggered_by="timer", expected_machines=[MACHINE], top_regressions=None,
            html_report_base_url="http://reports.local",
        )

        assert len(digest["top_regressions"]) == 2
        assert digest["machines"][0]["html_report_url"] == (
            "http://reports.local/daily/TEST-01/2026.09/daily.20260913_2342.html"
        )

    def test_digest_resolves_last_good_html_report_for_issue(self, db: Path):
        last_good = _record(-1, value=100.0, triggered_by="timer")
        last_good.run_id = "last-good"
        last_good.report_file = "daily.20251231_2358.summary.json"
        current = _record(0, value=100.0, triggered_by="timer")
        current.purpose = "daily_pipeline timer"
        current.ov_build = "23107"
        current.report_file = "daily.20260101_1200.summary.json"
        current.total_tests = current.passed_tests = 1
        current.analysis = {
            **self.ANALYSIS,
            "last_known_good": {"status": "found", "run_id": "last-good"},
        }
        current.issues.append(IssueRow("test", "failed", model="llama", precision="INT4"))
        _write(db, [last_good, current])

        digest = q.daily_digest(
            db, ov_build="23107", purpose="daily_pipeline timer",
            triggered_by="timer", expected_machines=[MACHINE],
            html_report_base_url="http://reports.local",
        )

        issue = digest["functional_issues"][0]
        assert issue["last_good_run_id"] == "last-good"
        assert issue["last_good_html_report_url"] == (
            "http://reports.local/daily/TEST-01/2025.12/daily.20251231_2358.html"
        )


class TestValidationReachesTheReport:
    def test_an_inconsistent_run_is_named_in_the_digest_warnings(self, db: Path):
        """Recording the violation is only half the point; it has to be
        visible where someone reads the numbers."""
        rec = _record(0, value=100.0, triggered_by="timer")
        rec.purpose = "daily_pipeline timer"
        rec.ov_build = "23107"
        rec.total_tests = rec.passed_tests = 1
        rec.failed_tests = rec.error_tests = rec.skipped_tests = 0
        # One token series stored, but the run claimed to expect none of it.
        rec.expected_cases = 0
        rec.perf.append(PerfRow("qwen", "INT4", 32, 128, "1st", 70.0, "ms"))
        _write(db, [rec])

        digest = q.daily_digest(
            db, ov_build="23107", purpose="daily_pipeline timer",
            triggered_by="timer", expected_machines=[MACHINE])

        codes = {v["code"] for v in digest["validations"]}
        assert "expectation_missing" in codes
        assert any("expectation_missing" in v["code"]
                   for v in digest["machines"][0]["validations"])
        assert any("declared no expected" in w for w in digest["warnings"])

    def test_a_clean_run_adds_no_validation_noise(self, db: Path):
        rec = _record(0, value=100.0, triggered_by="timer")
        rec.purpose = "daily_pipeline timer"
        rec.ov_build = "23107"
        rec.total_tests = rec.passed_tests = 1
        rec.failed_tests = rec.error_tests = rec.skipped_tests = 0
        rec.expected_cases = 4
        rec.skipped_cases = 3
        _write(db, [rec])

        digest = q.daily_digest(
            db, ov_build="23107", purpose="daily_pipeline timer",
            triggered_by="timer", expected_machines=[MACHINE])

        assert digest["validations"] == []
        assert not any(w.startswith("[") for w in digest["warnings"])
