"""DuckDB writer for RunRecord + display profile loader.

The writer is the only code that knows about the DB schema. Loaders hand
it :class:`RunRecord` instances; it upserts and commits per run.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import duckdb

from .. import validate
from .record import DeviceRecord, RunRecord

log = logging.getLogger(__name__)

DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schema.sql"


def connect(db_path: Path, *, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    db_path = Path(db_path)
    if not read_only:
        db_path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(db_path), read_only=read_only)


def ensure_schema(con: duckdb.DuckDBPyConnection,
                  schema_path: Path | None = None) -> None:
    schema_path = Path(schema_path or DEFAULT_SCHEMA_PATH)
    # Migrations run first: schema.sql recreates views that reference columns
    # added below, which would fail on a pre-existing DB.
    _apply_schema_migrations(con)
    _drop_short_run_column(con)
    con.execute(schema_path.read_text(encoding="utf-8"))


def _drop_short_run_column(con: duckdb.DuckDBPyConnection) -> None:
    """Drop the retired ``runs.short_run`` column from a long-lived DB.

    ``short_run`` set ``out_token`` to 32 and ``benchmark_iter_num`` to 1,
    which made a run incomparable with its own history while still sitting in
    the baseline selection key. The column is dropped rather than left dead so
    a stale query referencing it fails loudly instead of silently filtering on
    an all-FALSE column. Measured before removal: every row in the central and
    per-machine DBs was FALSE, so no information is lost.

    Guarded on the column still existing, because DuckDB refuses
    ``DROP COLUMN`` while *any* view or index references the table — so the
    drop has to tear those down first, and doing that on every ingest would
    rebuild the ``runs`` indexes for nothing. ``schema.sql`` runs straight
    after and recreates both.
    """
    exists = con.execute(
        "SELECT count(*) FROM information_schema.columns "
        "WHERE table_name = 'runs' AND column_name = 'short_run'"
    ).fetchone()[0]
    if not exists:
        return
    try:
        for view in con.execute(
            "SELECT view_name FROM duckdb_views() WHERE NOT internal"
        ).fetchall():
            con.execute(f"DROP VIEW IF EXISTS {view[0]}")
        for index in con.execute(
            "SELECT index_name FROM duckdb_indexes() WHERE table_name = 'runs'"
        ).fetchall():
            con.execute(f"DROP INDEX IF EXISTS {index[0]}")
        con.execute("ALTER TABLE runs DROP COLUMN IF EXISTS short_run")
        log.info("dropped retired runs.short_run column")
    except Exception:  # noqa: BLE001
        try:
            con.rollback()
        except Exception:  # noqa: BLE001
            pass
        # Best-effort, like the rest of schema setup: schema.sql below still
        # recreates every view and index, so a DB that keeps the dead column
        # stays fully usable.
        log.warning("could not drop runs.short_run; leaving it in place",
                    exc_info=True)


def _apply_schema_migrations(con: duckdb.DuckDBPyConnection) -> None:
    """Apply idempotent column migrations for long-lived existing DBs."""
    migrations = [
        "ALTER TABLE analysis_results ADD COLUMN IF NOT EXISTS updated_at TIMESTAMP DEFAULT now()",
        "ALTER TABLE analysis_results ADD COLUMN IF NOT EXISTS last_known_good_run_id TEXT",
        "ALTER TABLE analysis_comparisons ADD COLUMN IF NOT EXISTS threshold_pct DOUBLE",
        "ALTER TABLE runs ADD COLUMN IF NOT EXISTS host_info TEXT",
        "ALTER TABLE runs ADD COLUMN IF NOT EXISTS host_memory_size_gb DOUBLE",
        "ALTER TABLE runs ADD COLUMN IF NOT EXISTS host_memory_speed_mhz DOUBLE",
        "ALTER TABLE runs ADD COLUMN IF NOT EXISTS run_kind TEXT",
        "ALTER TABLE runs ADD COLUMN IF NOT EXISTS triggered_by TEXT",
                """
                UPDATE runs SET triggered_by = 'timer'
                WHERE triggered_by IS NULL
                    AND run_kind = 'daily'
                    AND lower(trim(purpose)) IN (
                            'daily timer', 'daily_cb timer', 'daily_pipeline timer'
                    )
                """,
        # Backfill only rows never classified: an ADD COLUMN default would
        # label historical PR/CI runs as 'daily' and quietly pull them into
        # every trend comparison.
        """
        UPDATE runs SET run_kind = CASE
            WHEN regexp_matches(lower(COALESCE(purpose, '') || ' ' || COALESCE(description, '')),
                 '\\bpr[-_# ]*\\d+|\\bpull[-_ ]?request\\b|\\bpre-?commit\\b') THEN 'pr'
            WHEN regexp_matches(lower(COALESCE(purpose, '') || ' ' || COALESCE(description, '')),
                 '\\bdaily|\\bnightly\\b|\\bweekly\\b') THEN 'daily'
            WHEN regexp_matches(lower(COALESCE(purpose, '') || ' ' || COALESCE(description, '')),
                 '\\btest|\\btrial\\b|\\bdebug\\b|\\bexperiment|\\bjenkins\\b|\\bci\\b|\\bvalidation\\b') THEN 'test'
            ELSE 'manual'
        END
        WHERE run_kind IS NULL
        """,
        "ALTER TABLE perf ADD COLUMN IF NOT EXISTS prompt_idx INTEGER DEFAULT 0",
        "ALTER TABLE analysis_comparisons ADD COLUMN IF NOT EXISTS history_count INTEGER",
        "ALTER TABLE analysis_comparisons ADD COLUMN IF NOT EXISTS history_median DOUBLE",
        "ALTER TABLE analysis_comparisons ADD COLUMN IF NOT EXISTS history_mad DOUBLE",
        "ALTER TABLE analysis_comparisons ADD COLUMN IF NOT EXISTS history_sigma DOUBLE",
        "ALTER TABLE analysis_comparisons ADD COLUMN IF NOT EXISTS history_cv DOUBLE",
        "ALTER TABLE analysis_comparisons ADD COLUMN IF NOT EXISTS worsening_z DOUBLE",
        "ALTER TABLE analysis_comparisons ADD COLUMN IF NOT EXISTS reference_source TEXT",
        "ALTER TABLE analysis_comparisons ADD COLUMN IF NOT EXISTS within_fluctuation BOOLEAN",
        "ALTER TABLE analysis_comparisons ADD COLUMN IF NOT EXISTS release_run_id TEXT",
        "ALTER TABLE analysis_comparisons ADD COLUMN IF NOT EXISTS release_value DOUBLE",
        "ALTER TABLE analysis_comparisons ADD COLUMN IF NOT EXISTS release_improvement_pct DOUBLE",
        "ALTER TABLE functional_issues ADD COLUMN IF NOT EXISTS model TEXT",
        "ALTER TABLE functional_issues ADD COLUMN IF NOT EXISTS precision TEXT",
        "ALTER TABLE runs ADD COLUMN IF NOT EXISTS total_tests INTEGER",
        "ALTER TABLE runs ADD COLUMN IF NOT EXISTS passed_tests INTEGER",
        "ALTER TABLE runs ADD COLUMN IF NOT EXISTS failed_tests INTEGER",
        "ALTER TABLE runs ADD COLUMN IF NOT EXISTS error_tests INTEGER",
        "ALTER TABLE runs ADD COLUMN IF NOT EXISTS skipped_tests INTEGER",
        "ALTER TABLE runs ADD COLUMN IF NOT EXISTS skipped_cases INTEGER",
        "ALTER TABLE runs ADD COLUMN IF NOT EXISTS expected_cases INTEGER",
        "ALTER TABLE runs ADD COLUMN IF NOT EXISTS selected_cases INTEGER",
        "ALTER TABLE runs ADD COLUMN IF NOT EXISTS test_filter TEXT",
        "ALTER TABLE runs ADD COLUMN IF NOT EXISTS model_cache TEXT",
        "ALTER TABLE runs ADD COLUMN IF NOT EXISTS duration_sec DOUBLE",
        "ALTER TABLE runs ADD COLUMN IF NOT EXISTS build_url TEXT",
        "ALTER TABLE runs ADD COLUMN IF NOT EXISTS gpu_info TEXT",
        "ALTER TABLE runs ADD COLUMN IF NOT EXISTS gpu_driver_version TEXT",
        "ALTER TABLE runs ADD COLUMN IF NOT EXISTS gpu_dedicated_memory_mb DOUBLE",
        "ALTER TABLE runs ADD COLUMN IF NOT EXISTS gpu_shared_memory_mb DOUBLE",
    ]
    for sql in migrations:
        try:
            con.execute(sql)
        except Exception:
            # A failed statement leaves DuckDB's transaction in an aborted
            # state; without the rollback every later statement (including
            # schema.sql) fails with "Current transaction is aborted".
            try:
                con.rollback()
            except Exception:
                pass
            # Keep schema setup best-effort for mixed-version deployments.
            log.debug("schema migration skipped: %s", sql)


def already_ingested(con: duckdb.DuckDBPyConnection, file_hash: str) -> bool:
    if not file_hash:
        return False
    row = con.execute(
        "SELECT 1 FROM runs WHERE file_hash = ? LIMIT 1", [file_hash]
    ).fetchone()
    return row is not None


def profile_exists(con: duckdb.DuckDBPyConnection, profile: str) -> bool:
    row = con.execute(
        "SELECT 1 FROM display_rows WHERE profile = ? LIMIT 1", [profile]
    ).fetchone()
    return row is not None


def upsert_run(con: duckdb.DuckDBPyConnection, rec: RunRecord) -> None:
    """Upsert a single RunRecord (runs + system_devices + perf) transactionally."""
    devices_to_write = rec.devices
    if not devices_to_write and (rec.gpu_info or rec.gpu_driver_version):
        devices_to_write = [
            DeviceRecord(
                device_index=0,
                device=rec.gpu_info,
                driver=rec.gpu_driver_version,
            )
        ]

    con.begin()
    try:
        con.execute(
            """
            INSERT INTO runs (
                run_id, source_format, report_file, machine, device,
                purpose, triggered_by, description, run_kind, ts, ww,
                ov_version, ov_build, ov_sha,
                host_info, host_memory_size_gb, host_memory_speed_mhz,
                gpu_info, gpu_driver_version,
                gpu_dedicated_memory_mb, gpu_shared_memory_mb,
                genai_version, genai_commit, tok_commit, model_cache,
                test_filter, source_path, rawlog_path, file_hash,
                total_tests, passed_tests, failed_tests, error_tests,
                skipped_tests, skipped_cases, expected_cases, selected_cases,
                duration_sec, build_url
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (run_id) DO UPDATE SET
                source_format = excluded.source_format,
                report_file   = excluded.report_file,
                machine       = excluded.machine,
                device        = excluded.device,
                purpose       = excluded.purpose,
                triggered_by  = excluded.triggered_by,
                description   = excluded.description,
                run_kind      = excluded.run_kind,
                ts            = excluded.ts,
                ww            = excluded.ww,
                ov_version    = excluded.ov_version,
                ov_build      = excluded.ov_build,
                ov_sha        = excluded.ov_sha,
                host_info     = excluded.host_info,
                host_memory_size_gb = excluded.host_memory_size_gb,
                host_memory_speed_mhz = excluded.host_memory_speed_mhz,
                gpu_info      = excluded.gpu_info,
                gpu_driver_version = excluded.gpu_driver_version,
                gpu_dedicated_memory_mb = excluded.gpu_dedicated_memory_mb,
                gpu_shared_memory_mb = excluded.gpu_shared_memory_mb,
                genai_version = excluded.genai_version,
                genai_commit  = excluded.genai_commit,
                tok_commit    = excluded.tok_commit,
                model_cache   = excluded.model_cache,
                test_filter   = excluded.test_filter,
                source_path   = excluded.source_path,
                rawlog_path   = excluded.rawlog_path,
                file_hash     = excluded.file_hash,
                total_tests   = excluded.total_tests,
                passed_tests  = excluded.passed_tests,
                failed_tests  = excluded.failed_tests,
                error_tests   = excluded.error_tests,
                skipped_tests = excluded.skipped_tests,
                skipped_cases = excluded.skipped_cases,
                expected_cases = excluded.expected_cases,
                selected_cases = excluded.selected_cases,
                duration_sec  = excluded.duration_sec,
                build_url     = excluded.build_url
            """,
            [
                rec.run_id, rec.source_format, rec.report_file, rec.machine, rec.device,
                rec.purpose, rec.triggered_by, rec.description, rec.run_kind, rec.ts, rec.ww,
                rec.ov_version, rec.ov_build, rec.ov_sha,
                rec.host_info, rec.host_memory_size_gb, rec.host_memory_speed_mhz,
                rec.gpu_info, rec.gpu_driver_version,
                rec.gpu_dedicated_memory_mb, rec.gpu_shared_memory_mb,
                rec.genai_version, rec.genai_commit, rec.tok_commit,
                rec.model_cache,
                rec.test_filter, rec.source_path, rec.rawlog_path, rec.file_hash,
                rec.total_tests, rec.passed_tests, rec.failed_tests,
                rec.error_tests, rec.skipped_tests, rec.skipped_cases,
                rec.expected_cases, rec.selected_cases,
                rec.duration_sec, rec.build_url,
            ],
        )

        # Replace child rows wholesale: simpler than diffing and the run is
        # the natural unit.
        con.execute("DELETE FROM system_devices WHERE run_id = ?", [rec.run_id])
        if devices_to_write:
            con.executemany(
                """
                INSERT INTO system_devices (
                    run_id, device_index, device, driver, eu,
                    clock_freq_mhz, global_mem_size_gb
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (rec.run_id, d.device_index, d.device, d.driver, d.eu,
                     d.clock_freq_mhz, d.global_mem_size_gb)
                    for d in devices_to_write
                ],
            )

        con.execute("DELETE FROM perf WHERE run_id = ?", [rec.run_id])
        if rec.perf:
            # Deduplicate on PK — a single run can accidentally contain the
            # same (model, precision, in, out, exec) twice if the pytest
            # retry logic re-ran a test. Keep the last one.
            dedup: dict[tuple, tuple] = {}
            for p in rec.perf:
                key = (p.model, p.precision, p.in_token, p.out_token, p.exec_mode)
                dedup[key] = (rec.run_id, *key, p.value, p.unit, p.prompt_idx)
            con.executemany(
                """
                INSERT INTO perf (
                    run_id, model, precision, in_token, out_token,
                    exec_mode, value, unit, prompt_idx
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                list(dedup.values()),
            )

        con.execute("DELETE FROM machine_monitor_stats WHERE run_id = ?", [rec.run_id])
        if rec.monitor:
            monitor_dedup: dict[str, tuple] = {}
            for m in rec.monitor:
                monitor_dedup[m.nodeid] = (
                    rec.run_id, m.nodeid, m.model, m.precision, m.samples,
                    m.duration_sec,
                    m.gpu_clock_mhz_mean, m.gpu_clock_mhz_min, m.gpu_clock_mhz_max,
                    m.gpu_clock_max_mhz, m.gpu_utilization_mean,
                    m.gpu_power_watts_mean, m.gpu_power_watts_max,
                    m.gpu_temp_c_mean, m.gpu_temp_c_max,
                    m.cpu_clock_mhz_mean, m.cpu_usage_percent_mean, m.cpu_temp_c_max,
                    m.host_memory_usage_mean, m.page_faults_per_sec_mean,
                    m.throttled_sample_ratio, m.throttle_reasons,
                    m.sample_duration_ms_max, m.monitor_file,
                )
            con.executemany(
                """
                INSERT INTO machine_monitor_stats (
                    run_id, nodeid, model, precision, samples, duration_sec,
                    gpu_clock_mhz_mean, gpu_clock_mhz_min, gpu_clock_mhz_max,
                    gpu_clock_max_mhz, gpu_utilization_mean,
                    gpu_power_watts_mean, gpu_power_watts_max,
                    gpu_temp_c_mean, gpu_temp_c_max,
                    cpu_clock_mhz_mean, cpu_usage_percent_mean, cpu_temp_c_max,
                    host_memory_usage_mean, page_faults_per_sec_mean,
                    throttled_sample_ratio, throttle_reasons,
                    sample_duration_ms_max, monitor_file
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                list(monitor_dedup.values()),
            )

        con.execute("DELETE FROM perf_phase_stats WHERE run_id = ?", [rec.run_id])
        if rec.phase_stats:
            phase_dedup: dict[tuple, tuple] = {}
            for p in rec.phase_stats:
                key = (p.model, p.precision, p.in_token, p.out_token, p.exec_mode)
                phase_dedup[key] = (
                    rec.run_id, *key, p.window_sec, p.samples,
                    p.gpu_clock_mhz_mean, p.gpu_clock_mhz_min,
                    p.gpu_utilization_mean, p.gpu_power_watts_mean,
                    p.gpu_temp_c_max, p.cpu_clock_mhz_mean,
                    p.cpu_usage_percent_mean, p.throttled_sample_ratio,
                    p.throttle_reasons,
                )
            con.executemany(
                """
                INSERT INTO perf_phase_stats (
                    run_id, model, precision, in_token, out_token, exec_mode,
                    window_sec, samples,
                    gpu_clock_mhz_mean, gpu_clock_mhz_min,
                    gpu_utilization_mean, gpu_power_watts_mean,
                    gpu_temp_c_max, cpu_clock_mhz_mean,
                    cpu_usage_percent_mean, throttled_sample_ratio,
                    throttle_reasons
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                list(phase_dedup.values()),
            )

        con.execute("DELETE FROM functional_issues WHERE run_id = ?", [rec.run_id])
        if rec.issues:
            issue_dedup: dict[tuple, tuple] = {}
            for i in rec.issues:
                issue_dedup[(i.nodeid, i.outcome)] = (
                    rec.run_id, i.nodeid, i.outcome, i.message,
                    i.model, i.precision,
                )
            con.executemany(
                """
                INSERT INTO functional_issues (
                    run_id, nodeid, outcome, message, model, precision
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                list(issue_dedup.values()),
            )

        _upsert_analysis(con, rec)
        validate.store(con, rec.run_id, validate.check_run(rec))
        con.commit()
    except Exception:
        con.rollback()
        raise


def _table_exists(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    return bool(con.execute(
        "SELECT 1 FROM information_schema.tables "
        "WHERE table_schema = 'main' AND table_name = ? LIMIT 1", [name],
    ).fetchone())


def _upsert_analysis(con: duckdb.DuckDBPyConnection, rec: RunRecord) -> None:
    """Carry the machine's own verdict into the central aggregate tables.

    Analysis runs on the benchmark machine, against that machine's history,
    and lands in two places: the machine's local DB and the summary JSON.
    Only the summary travels, and until now ingest dropped its ``analysis``
    block -- so ``analysis_results`` and ``analysis_comparisons`` were empty
    on the central DB and every fleet report said "Performance comparison
    unavailable" for all nine machines. The numbers were never missing, just
    never carried across.

    What travels is the aggregate plus the top regressions, not every series:
    the summary has no room for the full comparison set. So the per-verdict
    totals come from ``analysis_results`` and ``analysis_comparisons`` holds
    only the rows worth naming. Counting the latter would under-report.
    """
    analysis = rec.analysis
    if not isinstance(analysis, dict):
        return
    if not all(_table_exists(con, name)
               for name in ("analysis_results", "analysis_comparisons")):
        return

    performance = analysis.get("performance") or {}
    functional = analysis.get("functional") or {}
    baseline = analysis.get("baseline") or {}
    last_known_good = analysis.get("last_known_good") or {}

    def _count(source: dict, key: str) -> int:
        try:
            return int(source.get(key) or 0)
        except (TypeError, ValueError):
            return 0

    con.execute("DELETE FROM analysis_results WHERE run_id = ?", [rec.run_id])
    con.execute(
        """
        INSERT INTO analysis_results (
            run_id, baseline_run_id, last_known_good_run_id, overall_status, compared_count,
            improved_count, same_count, regressed_count, functional_fail_count
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [rec.run_id,
         baseline.get("run_id"),
         last_known_good.get("run_id") if last_known_good.get("status") == "found" else None,
         str(analysis.get("overall_status") or "unknown"),
         _count(performance, "compared"),
         _count(performance, "improved"),
         _count(performance, "same"),
         _count(performance, "regressed"),
         _count(functional, "failed") + _count(functional, "error")],
    )

    con.execute("DELETE FROM analysis_comparisons WHERE run_id = ?", [rec.run_id])
    rows = []
    comparison_entries = analysis.get("regressions") or analysis.get("top_regressions") or []
    config = analysis.get("config_snapshot")
    threshold = config.get("pct_threshold") if isinstance(config, dict) else None
    if threshold is not None and (
        isinstance(threshold, bool) or not isinstance(threshold, (float, int))
        or not math.isfinite(threshold) or threshold <= 0
    ):
        log.warning("Ignoring invalid analysis percentage threshold for run %s", rec.run_id)
        threshold = None
    for entry in comparison_entries:
        if not isinstance(entry, dict):
            continue
        rows.append((
            rec.run_id, baseline.get("run_id"),
            entry.get("model"), entry.get("precision"),
            int(entry.get("in_token") or 0), int(entry.get("out_token") or 0),
            entry.get("exec_mode"), entry.get("unit"),
            entry.get("current_value"), entry.get("baseline_value"),
            entry.get("improvement_pct"),
            str(entry.get("verdict") or "regressed"),
            threshold,
            entry.get("history_count"), entry.get("history_median"),
            entry.get("history_mad"), entry.get("worsening_z"),
            entry.get("reference_source"),
        ))
    if rows:
        # Dedup on the comparison PK; a malformed summary could repeat one.
        deduped = {row[2:8]: row for row in rows}
        con.executemany(
            """
            INSERT INTO analysis_comparisons (
                run_id, baseline_run_id, model, precision, in_token,
                out_token, exec_mode, unit, current_value, baseline_value,
                improvement_pct, verdict, threshold_pct, history_count, history_median,
                history_mad, worsening_z, reference_source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            list(deduped.values()),
        )


def load_display_profile(con: duckdb.DuckDBPyConnection, yaml_path: Path) -> int:
    """Load one profile YAML into display_rows. Returns number of rows written."""
    import yaml

    data = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    profile = data["profile"]
    rows = data.get("rows", []) or []

    con.begin()
    try:
        con.execute("DELETE FROM display_rows WHERE profile = ?", [profile])
        payload = []
        for seq, r in enumerate(rows):
            payload.append((
                profile, seq,
                str(r["model"]), str(r["precision"]),
                str(r["in_spec"]), str(r["out_spec"]),
                str(r["exec_mode"]),
                r.get("label"),
            ))
        if payload:
            con.executemany(
                """
                INSERT INTO display_rows (
                    profile, seq, model, precision, in_spec, out_spec, exec_mode, label
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                payload,
            )
        con.commit()
    except Exception:
        con.rollback()
        raise

    return len(rows)


def profile_name_from_yaml(yaml_path: Path) -> str:
    import yaml

    data = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    return str(data["profile"])
