"""Reference and release runs, read from the central ``daily_results`` server.

Scheduled ("timer") runs land in the shared DuckDB behind the daily_results
MCP server, not in the local per-machine database, so both the reference run
and the history behind sigma/CV have to come from there. A failed lookup is
reported as ``unavailable`` and never silently downgraded to a local guess:
comparing today's numbers against the wrong reference is worse than showing
no comparison at all.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from data.ingest.record import RunRecord

from .types import AnalysisConfig, BaselineInfo, ReleaseInfo

log = logging.getLogger(__name__)

SeriesKeyTuple = tuple[str, str, int, int, str]
SeriesValues = dict[SeriesKeyTuple, tuple[float, str | None]]
SeriesHistory = dict[SeriesKeyTuple, list[float]]
_PERF_PAGE_SIZE = 200
_PERF_KEY_COLUMNS = ("run_id", "model", "precision", "in_token", "out_token", "exec_mode")
RUN_META_COLUMNS = ("machine", "purpose", "ov_version", "host_info",
                    "host_memory_size_gb", "host_memory_speed_mhz",
                    "gpu_info", "gpu_driver_version",
                    "gpu_dedicated_memory_mb", "gpu_shared_memory_mb", "model_cache")
RELEASE_PURPOSE = "release 2026.5 sungeunk"
RELEASE_RUN_IDS: dict[str, str] = {
    "ARLH-01": "71edd23b11715d4c8e60",
    "BMG-02": "021fc0783063918b118f",
    "LNL-03": "a199306d1c4a02d29ad2",
    "LNL-04": "203d9db8aa2526961066",
    "MTL-01": "78e2c61deb702663374a",
    "PTLH-01": "cce190f6aba17445b2bd",
    "PTLH-02": "b20c82e2116f38de1428",
    "RAPTOR-ELLY": "57050609ab211c9b4c32",
    "dg2alderlake": "841309fec8d8207b8dfe",
}


class ReferenceResult:
    """Reference run metadata plus the series data derived from it."""

    def __init__(
        self,
        info: BaselineInfo,
        values: SeriesValues | None = None,
        history: SeriesHistory | None = None,
    ) -> None:
        self.info = info
        self.values: SeriesValues = values or {}
        self.history: SeriesHistory = history or {}


def _run_sql(config: AnalysisConfig, sql: str, client=None) -> list[dict]:
    if client is not None:
        return client.run_sql(sql)
    from common.mcp_client import run_sql

    return run_sql(config.mcp_url, sql, timeout=config.mcp_timeout_sec)


def fetch_reference(config: AnalysisConfig, rec: "RunRecord", *, client=None) -> ReferenceResult:
    """Return the newest successful scheduled run older than *rec*, plus its history.

    Paged queries pull the last ``config.history_window`` scheduled runs;
    the newest of them is the reference and all of them feed the sigma/CV
    statistics.
    """
    machine = getattr(rec, "machine", None)
    url = config.mcp_url
    if not machine:
        return ReferenceResult(
            BaselineInfo(status="not_found", source_url=url,
                         detail="current run has no machine name")
        )

    from common.mcp_client import McpError

    try:
        runs = _run_sql(config, _reference_runs_sql(config, rec), client)
    except McpError as exc:
        return ReferenceResult(
            BaselineInfo(status="unavailable", machine=machine, source_url=url, detail=str(exc))
        )

    if not runs:
        return ReferenceResult(
            BaselineInfo(
                status="not_found",
                machine=machine,
                source_url=url,
                detail=(f"no earlier successful run with performance data on {machine} with purpose like "
                        f"{config.reference_purpose_like!r}"),
            )
        )

    newest = runs[0]
    run_ids = [str(row.get("run_id") or "") for row in runs if row.get("run_id")]
    try:
        perf_rows = _fetch_perf_rows(config, run_ids, client=client)
    except McpError as exc:
        return ReferenceResult(
            BaselineInfo(status="unavailable", machine=machine, source_url=url, detail=str(exc))
        )

    values, history = _split_perf(perf_rows, newest_run_id=run_ids[0], order=run_ids)
    info = BaselineInfo(
        status="found",
        run_id=run_ids[0],
        stamp=newest.get("stamp") or None,
        ov_version=newest.get("ov_version") or None,
        machine=newest.get("machine") or machine,
        source_url=url,
        selection_reason=(f"newest of {len(run_ids)} successful run(s) on {machine} with purpose like "
                          f"{config.reference_purpose_like!r} (daily_results)"),
    )
    return ReferenceResult(info, values, history)


def fetch_release(config: AnalysisConfig, machine: str | None, *, client=None) -> tuple[ReleaseInfo, SeriesValues]:
    """Return the pinned release run for *machine*, without candidate selection."""
    if not config.release_enabled:
        return ReleaseInfo(status="disabled"), {}

    url = config.mcp_url
    if not machine:
        return ReleaseInfo(status="not_found", source_url=url,
                           detail="current run has no machine name"), {}

    run_id = RELEASE_RUN_IDS.get(machine)
    if run_id is None:
        return ReleaseInfo(status="not_found", machine=machine, source_url=url,
                           detail=f"no pinned run for {RELEASE_PURPOSE!r} on {machine}"), {}

    from common.mcp_client import McpError

    try:
        runs = _run_sql(config, _pinned_release_sql(machine, run_id, config.release_purpose_like), client)
    except McpError as exc:
        return ReleaseInfo(status="unavailable", machine=machine,
                           source_url=url, detail=str(exc)), {}

    if not runs:
        return (
            ReleaseInfo(
                status="not_found",
                machine=machine,
                source_url=url,
                run_id=run_id,
                detail=(f"pinned release run {run_id} on {machine} is missing, excluded, "
                    f"partial, or does not match {config.release_purpose_like!r}"),
            ),
            {},
        )

    run = runs[0]
    run_id = str(run.get("run_id") or "")
    try:
        perf_rows = _fetch_perf_rows(config, [run_id], client=client)
    except McpError as exc:
        return ReleaseInfo(status="unavailable", machine=machine,
                           source_url=url, detail=str(exc)), {}

    values, _ = _split_perf(perf_rows, newest_run_id=run_id, order=[run_id])
    if not values:
        return ReleaseInfo(status="not_found", run_id=run_id, machine=machine, source_url=url,
                           detail=f"pinned release run {run_id} has no usable performance data"), {}
    return (
        ReleaseInfo(
            status="found",
            run_id=run_id,
            stamp=run.get("stamp") or None,
            ov_version=run.get("ov_version") or None,
            machine=run.get("machine") or machine,
            source_url=url,
            matched_count=len(values),
        ),
        values,
    )


def fetch_run_meta(config: AnalysisConfig, run_id: str | None, *, client=None) -> dict:
    """Rig details of *run_id* shaped like a summary ``meta`` block, or ``{}`` if unavailable."""
    if not run_id:
        return {}
    from common.mcp_client import McpError

    sql = (f"SELECT {', '.join(RUN_META_COLUMNS)} FROM runs "
           f"WHERE run_id = {_quote(run_id)} LIMIT 1")
    try:
        rows = _run_sql(config, sql, client)
    except McpError as exc:
        log.warning("Run metadata lookup failed for %s: %s", run_id, exc)
        return {}
    if not rows:
        return {}
    return {k: v for k, v in rows[0].items() if k in RUN_META_COLUMNS and v not in (None, "")}


def fetch_series_values(config: AnalysisConfig, run_id: str, *, client=None) -> SeriesValues:
    """Fetch one run's complete performance series through daily_results."""
    rows = _fetch_perf_rows(config, [run_id], client=client)
    values, _ = _split_perf(rows, newest_run_id=run_id, order=[run_id])
    return values


# ---------------------------------------------------------------------------
# SQL builders — the MCP tool takes a bare statement, so literals are inlined
# ---------------------------------------------------------------------------

def _quote(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _reference_runs_sql(config: AnalysisConfig, rec: "RunRecord") -> str:
    ts = getattr(rec, "ts", None)
    ts_clause = f"AND ts < TIMESTAMP {_quote(ts.strftime('%Y-%m-%d %H:%M:%S'))} " if ts else ""
    return (
        "SELECT run_id, strftime(ts, '%Y%m%d_%H%M') AS stamp, "
        "COALESCE(ov_version, '') AS ov_version, machine "
        "FROM runs_with_flags "
        f"WHERE machine = {_quote(rec.machine)} "
        f"AND lower(COALESCE(purpose, '')) LIKE lower({_quote(config.reference_purpose_like)}) "
        "AND NOT is_partial AND NOT excluded "
        "AND total_tests > 0 AND passed_tests > 0 AND COALESCE(failed_tests, 0) = 0 "
        "AND COALESCE(error_tests, 0) = 0 "
        "AND EXISTS (SELECT 1 FROM perf WHERE perf.run_id = runs_with_flags.run_id) "
        f"{ts_clause}"
        f"ORDER BY ts DESC LIMIT {int(config.history_window)}"
    )


def _pinned_release_sql(machine: str, run_id: str, purpose_like: str) -> str:
    return (
        "SELECT run_id, strftime(ts, '%Y%m%d_%H%M') AS stamp, "
        "COALESCE(ov_version, '') AS ov_version, machine "
        "FROM runs_with_flags "
        f"WHERE machine = {_quote(machine)} "
        f"AND run_id = {_quote(run_id)} "
        f"AND lower(trim(COALESCE(purpose, ''))) = {_quote(RELEASE_PURPOSE)} "
        f"AND lower(COALESCE(purpose, '')) LIKE lower({_quote(purpose_like)}) "
        "AND NOT is_partial AND NOT excluded"
    )


def _fetch_perf_rows(config: AnalysisConfig, run_ids: list[str], *, client=None) -> list[dict]:
    """Fetch complete grouped performance data within the MCP response limit."""
    from common.mcp_client import McpError

    if not run_ids:
        return []
    sql = _perf_sql(run_ids)
    count_sql = f"SELECT count(*) AS total FROM ({sql}) AS series"

    def row_count() -> int:
        counts = _run_sql(config, count_sql, client)
        if len(counts) != 1 or type(counts[0].get("total")) is not int or counts[0]["total"] < 0:
            raise McpError("Incomplete performance lookup: invalid row count")
        return counts[0]["total"]

    expected = row_count()
    rows: list[dict] = []
    keys: set[tuple] = set()
    order = ", ".join(_PERF_KEY_COLUMNS)
    for offset in range(0, expected, _PERF_PAGE_SIZE):
        limit = min(_PERF_PAGE_SIZE, expected - offset)
        page = _run_sql(config, f"{sql} ORDER BY {order} LIMIT {limit} OFFSET {offset}", client)
        if len(page) != limit:
            raise McpError(
                f"Incomplete performance lookup: expected {limit} rows at offset {offset}, "
                f"received {len(page)}"
            )
        for row in page:
            key = tuple(row.get(column) for column in _PERF_KEY_COLUMNS)
            if None in key or key in keys:
                raise McpError("Incomplete performance lookup: missing or duplicate series key")
            keys.add(key)
        rows.extend(page)

    if len(keys) != expected or row_count() != expected:
        raise McpError("Incomplete performance lookup: row count changed during pagination")
    return rows


def _perf_sql(run_ids: list[str]) -> str:
    # Grouping guards against a series ever being stored once per prompt_idx.
    ids = ", ".join(_quote(run_id) for run_id in run_ids)
    return (
        "SELECT run_id, model, precision, in_token, out_token, exec_mode, "
        "min(unit) AS unit, avg(value) AS value "
        "FROM perf "
        f"WHERE run_id IN ({ids}) "
        "GROUP BY run_id, model, precision, in_token, out_token, exec_mode"
    )


# ---------------------------------------------------------------------------
# Row shaping
# ---------------------------------------------------------------------------

def _split_perf(
    rows: list[dict],
    *,
    newest_run_id: str,
    order: list[str],
) -> tuple[SeriesValues, SeriesHistory]:
    """Split flat perf rows into the newest run's values and the full history."""
    rank = {run_id: i for i, run_id in enumerate(order)}
    by_run: dict[str, SeriesValues] = {}
    for row in rows:
        parsed = _parse_row(row)
        if parsed is None:
            continue
        key, value, unit = parsed
        by_run.setdefault(str(row.get("run_id") or ""), {})[key] = (value, unit)

    values = by_run.get(newest_run_id, {})
    history: SeriesHistory = {}
    for run_id in sorted(by_run, key=lambda r: rank.get(r, len(order))):
        for key, (value, _unit) in by_run[run_id].items():
            history.setdefault(key, []).append(value)
    return values, history


def _parse_row(row: dict) -> tuple[SeriesKeyTuple, float, str | None] | None:
    try:
        key = (
            row["model"],
            row["precision"],
            int(row["in_token"]),
            int(row["out_token"]),
            row["exec_mode"],
        )
        value = float(row["value"])
    except (KeyError, TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return key, value, row.get("unit")
