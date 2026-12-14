"""DuckDB query helpers used by the Streamlit viewer.

All functions accept a path to the DuckDB file and open a read-only
connection per call. Streamlit caches at the dataframe level, so the
per-call connection cost is paid once per cache bucket.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Iterator, Sequence
import datetime as dt
from functools import lru_cache
from itertools import groupby
from pathlib import Path
import logging
import math
import re
import statistics
import time
from urllib.parse import quote, urlparse

import duckdb
import pandas as pd

from .counts import (count_success_series, counts_are_consistent,
                     failed_series, success_series_scalar_sql)
from .filters import parse_triggered_by
from .series import (direction_label_sql, direction_sign,
                     exclude_infer_sql, normalize_unit_sql,
                     normalize_value_sql, series_key_sql, SERIES_KEY_COLUMNS,
                     SeriesKey)
from .stats import MAD_TO_SIGMA
from .verdict import VerdictThresholds, improvement_pct, verdict_from_pct

log = logging.getLogger(__name__)


_COMPARE_CONFIG = VerdictThresholds()

# Cache table existence per database file + mtime so the cache stays bounded
# and automatically refreshes when the DuckDB file is rewritten.


def _read_only(db_path: Path) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(db_path), read_only=True)


@lru_cache(maxsize=8)
def _cached_tables(db_path_str: str, mtime_ns: int) -> frozenset[str]:
    with _read_only(Path(db_path_str)) as con:
        return frozenset(
            r[0]
            for r in con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
            ).fetchall()
        )


def _tables_for_db(db_path: Path) -> set[str]:
    stat = db_path.stat()
    return set(_cached_tables(str(db_path), stat.st_mtime_ns))


@lru_cache(maxsize=32)
def _cached_columns(db_path_str: str, relation: str,
                    mtime_ns: int) -> frozenset[str]:
    with _read_only(Path(db_path_str)) as con:
        try:
            return frozenset(r[0] for r in
                             con.execute(f"DESCRIBE {relation}").fetchall())
        except duckdb.Error:
            return frozenset()


def _has_column(db_path: Path, relation: str, column: str) -> bool:
    """Whether a table/view exposes a column.

    The viewer opens the DB read-only and so cannot migrate it. A deployment
    where ingest has not yet run with the current schema must degrade to the
    columns it does have instead of failing to render.
    """
    stat = db_path.stat()
    return column in _cached_columns(str(db_path), relation, stat.st_mtime_ns)


def _apply_fallback_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Derive improvement_pct/verdict for raw fallback rows via canonical helpers."""
    if df.empty:
        return df

    def _to_float(value) -> float | None:
        if pd.isna(value):
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _row_metrics(row: pd.Series) -> tuple[float | None, str]:
        current_unit = row.get("current_unit")
        baseline_unit = row.get("baseline_unit")
        unit = row.get("unit")
        cur = _to_float(row.get("value_a"))
        base = _to_float(row.get("value_b"))

        if current_unit is not None and baseline_unit is not None and current_unit != baseline_unit:
            return None, "unavailable"

        pct = improvement_pct(cur, base, unit)
        return pct, verdict_from_pct(pct, _COMPARE_CONFIG)

    metrics = df.apply(_row_metrics, axis=1)
    df["improvement_pct"] = [m[0] for m in metrics]
    if "verdict" not in df.columns:
        df["verdict"] = pd.NA
    df["verdict"] = df["verdict"].where(df["verdict"].notna(), [m[1] for m in metrics])
    return df


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------

def list_machines(db_path: Path) -> list[str]:
    with _read_only(db_path) as con:
        return [r[0] for r in con.execute(
            "SELECT DISTINCT machine FROM runs ORDER BY machine").fetchall()]


# ---------------------------------------------------------------------------
# Run cohort: the shared "which runs are we looking at" primitive.
#
# Every analysis view resolves its scope through here so the tabs agree on
# machine, run kind and history depth. History depth is a *run count* because
# benchmark cadence is irregular — a day-based window silently under- or
# over-samples depending on how often the rig happened to run.
# ---------------------------------------------------------------------------

RUN_KINDS = ("daily", "pr", "test", "manual")
DEFAULT_RUN_KINDS = ("daily",)


def _run_kind_predicate(run_kinds: Sequence[str] | None,
                        alias: str | None = "r") -> tuple[str, list]:
    """Boolean predicate (no leading ``AND``) for the sidebar's Run kinds
    selector.

    The selector accepts free-typed text alongside the canonical kinds
    (``accept_new_options`` in the multiselect). Anything that isn't one of
    ``RUN_KINDS`` is treated as a keyword and matched as a case-insensitive
    substring of ``purpose``/``description`` — the same free text the
    canonical kinds were classified from — so a user can narrow to e.g. a PR
    number or username the fixed categories don't capture. The dashboard's
    ``daily_pipeline timer`` scope matches the exact purpose and master
    OpenVINO version only.

    ``alias=None`` emits unqualified column names, for a single-table select
    straight from ``perf_flat`` where there is nothing to qualify against.
    """
    if not run_kinds:
        return "", []
    kinds = [k for k in run_kinds if k in RUN_KINDS]
    keywords = [k.strip() for k in run_kinds if k not in RUN_KINDS and k.strip()]
    col = f"{alias}." if alias else ""

    parts: list[str] = []
    params: list = []
    if kinds:
        placeholders = ",".join(["?"] * len(kinds))
        parts.append(f"COALESCE({col}run_kind, 'daily') IN ({placeholders})")
        params.extend(kinds)
    for kw in keywords:
        if kw.lower() == "daily_pipeline timer":
            parts.append(
                f"(LOWER(COALESCE({col}purpose, '')) = ? AND "
                f"regexp_full_match(COALESCE({col}ov_version, ''), ?))"
            )
            params.extend([
                kw.lower(),
                r"[0-9]{4}\.[0-9]+\.[0-9]+-[0-9]+-[0-9a-fA-F]+",
            ])
            continue
        parts.append(
            f"(LOWER(COALESCE({col}purpose, '')) LIKE ? "
            f"OR LOWER(COALESCE({col}description, '')) LIKE ?)"
        )
        like = f"%{kw.lower()}%"
        params.extend([like, like])

    if not parts:
        return "", []
    predicate = parts[0] if len(parts) == 1 else f"({' OR '.join(parts)})"
    return predicate, params


def _exclusion_predicate(db_path: Path, alias: str = "r") -> str:
    """``NOT EXISTS`` predicate hiding manually-excluded runs (no leading ``AND``).

    Populated by the viewer's Exclusions tab (``run_exclusions`` table) for
    e.g. a build that only measured a handful of models, which would
    otherwise collapse the common-series intersection in
    ``geomean_matrix``/``machines_overview`` for the whole cohort. Guarded by
    ``_tables_for_db`` so a DB from before this table existed degrades to "no
    exclusions" instead of failing.
    """
    if "run_exclusions" not in _tables_for_db(db_path):
        return ""
    return (f"NOT EXISTS (SELECT 1 FROM run_exclusions e "
            f"WHERE e.run_id = {alias}.run_id)")


def _perf_flat_kind_clause(db_path: Path,
                           run_kinds: Sequence[str] | None,
                           ) -> tuple[str, list]:
    """``AND``-prefixed run-kind filter for a query selecting from perf_flat.

    Returns ``("", [])`` on a DB predating the ``run_kind`` column so an old
    file degrades to "no filter" rather than failing.
    """
    if not _has_column(db_path, "perf_flat", "run_kind"):
        return "", []
    predicate, params = _run_kind_predicate(run_kinds, alias=None)
    return (f"AND {predicate}" if predicate else ""), list(params)


def _perf_flat_exclusion_clause(db_path: Path) -> str:
    """``AND``-prefixed filter dropping manually-excluded runs from perf_flat.

    ``perf_flat`` exposes ``excluded`` as a column rather than filtering it
    away, so that the Excel tab's explicit run picker can still reach an
    excluded run. Cohort queries opt in here.
    """
    if not _has_column(db_path, "perf_flat", "excluded"):
        return ""
    return "AND NOT excluded"


def _run_kind_clause(run_kinds: Sequence[str] | None,
                     alias: str = "r") -> tuple[str, list]:
    predicate, params = _run_kind_predicate(run_kinds, alias)
    if not predicate:
        return "", []
    return f" AND {predicate}", params


def recent_runs(db_path: Path, machine: str, *, limit: int = 10,
                run_kinds: Sequence[str] | None = DEFAULT_RUN_KINDS,
                min_success_series: int = 0,
                before_ts=None) -> pd.DataFrame:
    """Return the newest ``limit`` runs matching the filters, oldest first.

    Runs with ``min_success_series`` or fewer successful series are dropped:
    every cohort view reduces its metrics to the series *all* runs measured,
    so one partial run (``-k`` selection, an aborted launch) would collapse
    the comparison for the whole cohort.
    """
    has_kind = _has_column(db_path, "runs", "run_kind")
    clause, params = _run_kind_clause(run_kinds if has_kind else None)
    kind_select = ("COALESCE(run_kind, 'daily')" if has_kind else "'daily'")
    excl_predicate = _exclusion_predicate(db_path)
    excl_clause = f" AND {excl_predicate}" if excl_predicate else ""
    ts_clause = ""
    ts_params: list = []
    if before_ts is not None:
        ts_clause = " AND r.ts <= ?"
        ts_params = [before_ts]

    with _read_only(db_path) as con:
        return con.execute(f"""
            SELECT run_id, machine, ts,
                   strftime(ts, '%Y%m%d_%H%M') AS stamp,
                   ww, ov_version, ov_build, ov_sha,
                   purpose, {kind_select} AS run_kind,
                   description, source_format,
                   source_path, rawlog_path
            FROM (
                SELECT r.*
                FROM runs r
                WHERE r.machine = ?{clause}{excl_clause}{ts_clause}
                  AND {success_series_scalar_sql('r.run_id')} > ?
                ORDER BY r.ts DESC
                LIMIT ?
            )
            ORDER BY ts
        """, [machine, *params, *ts_params,
              int(min_success_series), int(limit)]).fetchdf()


def list_models(db_path: Path, machine: str | None = None,
                run_kinds: Sequence[str] | None = None) -> list[str]:
    """Model names available for filtering, optionally scoped to a machine."""
    filters = []
    params: list = []
    if machine:
        filters.append("r.machine = ?")
        params.append(machine)
    predicate, kind_params = _run_kind_predicate(
        run_kinds if _has_column(db_path, "runs", "run_kind") else None)
    if predicate:
        filters.append(predicate)
        params.extend(kind_params)
    excl_predicate = _exclusion_predicate(db_path)
    if excl_predicate:
        filters.append(excl_predicate)
    where = f"WHERE {' AND '.join(filters)}" if filters else ""
    with _read_only(db_path) as con:
        return [r[0] for r in con.execute(f"""
            SELECT DISTINCT p.model
            FROM perf p JOIN runs r USING (run_id)
            {where}
            ORDER BY p.model
        """, params).fetchall()]


def series_values_for_run(con, run_id: str,
                         *, normalize_units: bool = False,
                         ) -> dict[tuple, tuple[float, str | None]]:
    """Per-series value of one run, as ``{series_key: (value, unit)}``.

    Takes an open connection because the analysis engine owns one for the
    length of a run; every other reader here takes a path.

    ``normalize_units`` is off by default, which keeps the raw stored unit.
    That is deliberately *different* from what the viewer shows: perf_flat
    serves ``viewer_value``/``viewer_unit``, so the three image-generation
    models that report seconds read as milliseconds there and as seconds
    here. Comparisons are unaffected -- current and baseline both come
    through this function, so the ratio is the same either way -- but the
    absolute numbers the analysis stores and the ones the dashboard draws
    differ for those models. Flipping the default is a visible change to
    stored values, so it is a decision of its own rather than a side effect
    of moving this query.
    """
    value_expr = normalize_value_sql("value") if normalize_units else "value"
    unit_expr = normalize_unit_sql("unit") if normalize_units else "unit"
    rows = con.execute(
        f"""
        SELECT {series_key_sql()},
               min({unit_expr}) AS unit,
               avg({value_expr}) AS value
        FROM perf
        WHERE run_id = ?
        GROUP BY {series_key_sql()}
        """,
        [run_id],
    ).fetchall()

    out: dict[tuple, tuple[float, str | None]] = {}
    for model, precision, in_token, out_token, exec_mode, unit, value in rows:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            out[(model, precision, int(in_token), int(out_token),
                 exec_mode)] = (number, unit)
    return out


def perf_for_runs(db_path: Path, run_ids: Sequence[str], *,
                  models: Sequence[str] | None = None,
                  exec_modes: Sequence[str] | None = None) -> pd.DataFrame:
    """Perf rows for an explicit run cohort, with run metadata attached."""
    if not run_ids:
        return pd.DataFrame()
    filters = ["f.run_id IN ({})".format(",".join(["?"] * len(run_ids)))]
    params: list = list(run_ids)
    if models:
        filters.append("f.model IN ({})".format(",".join(["?"] * len(models))))
        params.extend(models)
    if exec_modes:
        filters.append("f.exec_mode IN ({})".format(",".join(["?"] * len(exec_modes))))
        params.extend(exec_modes)
    kind_select = ("f.run_kind" if _has_column(db_path, "perf_flat", "run_kind")
                   else "'daily'")
    with _read_only(db_path) as con:
        return con.execute(f"""
            SELECT f.run_id, f.ts, f.ww, f.ov_version, {kind_select} AS run_kind,
                   f.model, f.precision, f.in_token, f.out_token,
                   f.exec_mode, f.value, f.unit
            FROM perf_flat f
            WHERE {' AND '.join(filters)}
              AND f.value > 0
            ORDER BY f.ts, f.model, f.precision, f.in_token, f.out_token, f.exec_mode
        """, params).fetchdf()


#: Rig details a report quotes when describing the baseline it compared
#: against. Not the code under test -- a change here explains a difference
#: without being a regression.
def list_runs(db_path: Path, machine: str | None = None) -> pd.DataFrame:
    """Return runs metadata with one row per run, newest first."""
    where = "" if machine is None else "WHERE machine = ?"
    params = [] if machine is None else [machine]
    with _read_only(db_path) as con:
        return con.execute(f"""
            SELECT run_id,
                   machine,
                   ts,
                   strftime(ts, '%Y%m%d_%H%M') AS stamp,
                   ww,
                   ov_version,
                   ov_build,
                   ov_sha,
                   purpose,
                   description,
                   source_format,
                   report_file,
                     source_path,
                   rawlog_path
            FROM runs
            {where}
            ORDER BY ts DESC
        """, params).fetchdf()


# ---------------------------------------------------------------------------
# Manual run exclusions (viewer's Exclusions tab) -- read side
#
# The mutating half lives in data.write: a module named `read` that
# quietly opened a read-write connection was how the layering blurred in
# the first place.
# ---------------------------------------------------------------------------

def list_exclusions(db_path: Path) -> pd.DataFrame:
    """Currently-excluded runs across all machines, newest first."""
    if "run_exclusions" not in _tables_for_db(db_path):
        return pd.DataFrame(columns=["run_id", "machine", "stamp", "reason",
                                     "excluded_at"])
    with _read_only(db_path) as con:
        return con.execute("""
            SELECT run_id, machine, stamp, reason, excluded_at
            FROM run_exclusions
            ORDER BY excluded_at DESC
        """).fetchdf()


# ---------------------------------------------------------------------------
# Excel-paste: ordered rows for selected runs using display_rows
# ---------------------------------------------------------------------------

def list_profiles(db_path: Path) -> list[str]:
    with _read_only(db_path) as con:
        return [r[0] for r in con.execute(
            "SELECT DISTINCT profile FROM display_rows ORDER BY profile").fetchall()]


def success_counts(db_path: Path, run_ids: list[str]) -> dict[str, int]:
    """Count of perf value rows ingested per run — mirrors the legacy
    viewer's 'Success count' (number of benchmark data points that produced
    a parsable value), independent of pytest pass/fail status.

    The infer-only family is excluded: the legacy count predates it, it is a
    diagnostic twin of a row already counted here rather than a benchmark
    case of its own, and every expectation this is read against
    (``expected_cases``) counts the token family only.

    ``distinct=False`` because this row counts stored measurements, matching
    the legacy viewer; the fleet digest counts distinct series instead.
    """
    with _read_only(db_path) as con:
        return count_success_series(con, run_ids, distinct=False)


def legacy_geomean_summary(db_path: Path, run_ids: list[str]) -> pd.DataFrame:
    """Reproduce the legacy report viewer's summary geomean rows per run:
    'geomean' (all perf values, SD seconds converted to ms to match the old
    unit convention) plus 'geomean (LLM/<1st|2nd>/<Short|Long>)' — LLM-only
    (exec_mode in ('1st','2nd')), bucketed by raw in_token (<400 short,
    401-1200 long, matching the legacy classify_token_size thresholds)."""
    if not run_ids:
        return pd.DataFrame()
    placeholders = ",".join(["?"] * len(run_ids))
    sql = f"""
    WITH base AS (
        SELECT run_id, exec_mode, in_token,
               {normalize_value_sql()} AS value
        FROM perf
        WHERE run_id IN ({placeholders}) AND value > 0
    )
    SELECT
        run_id,
        exp(avg(ln(value))) AS geomean,
        exp(avg(ln(value)) FILTER (
            WHERE exec_mode = '2nd' AND in_token > 0 AND in_token < 400)) AS geomean_2nd_short,
        exp(avg(ln(value)) FILTER (
            WHERE exec_mode = '1st' AND in_token > 0 AND in_token < 400)) AS geomean_1st_short,
        exp(avg(ln(value)) FILTER (
            WHERE exec_mode = '2nd' AND in_token BETWEEN 401 AND 1200)) AS geomean_2nd_long,
        exp(avg(ln(value)) FILTER (
            WHERE exec_mode = '1st' AND in_token BETWEEN 401 AND 1200)) AS geomean_1st_long
    FROM base
    GROUP BY run_id
    """
    with _read_only(db_path) as con:
        return con.execute(sql, run_ids).fetchdf().set_index("run_id")


def build_excel_matrix(db_path: Path, run_ids: list[str],
                       profile: str = "default") -> pd.DataFrame:
    """Return a wide dataframe: rows = display_rows order, columns = run stamps.

    Matching rules:
      in_spec: '*' → any prompt; otherwise exact match against perf.prompt_idx
               (prompt index is a stable join key — token counts for the
               same prompt slot can shift slightly between models/runs,
               which made bucket-based ('short'/'long') matching brittle).
      out_spec: '*' → any; otherwise exact numeric equality against out_token
    """
    if not run_ids:
        return pd.DataFrame()

    # Preserve the caller's run order. The Excel paste headers are generated
    # from the selected run_ids in app.py, so matrix columns must follow the
    # same order rather than sorting stamps alphabetically.
    run_order = {run_id: idx for idx, run_id in enumerate(run_ids)}
    placeholders = ",".join(["?"] * len(run_ids))

    sql = f"""
    WITH rs AS (
        SELECT run_id, stamp
        FROM (
            SELECT run_id, strftime(ts, '%Y%m%d_%H%M') AS stamp, ts
            FROM runs
            WHERE run_id IN ({placeholders})
        )
    ),
    joined AS (
        SELECT
            d.seq,
            d.model    AS d_model,
            d.precision AS d_precision,
            d.in_spec,
            d.out_spec,
            d.exec_mode AS d_exec,
            d.label,
            rs.run_id,
            rs.stamp,
            p.viewer_value AS value,
            p.in_token,
            p.viewer_unit AS unit
        FROM display_rows d
        CROSS JOIN rs
        LEFT JOIN perf_with_buckets p
          ON p.run_id = rs.run_id
         AND p.model = d.model
         AND p.precision = d.precision
         AND p.exec_mode = d.exec_mode
         AND (
               d.in_spec = '*'
            OR TRY_CAST(d.in_spec AS INTEGER) = p.prompt_idx
         )
         AND (
               d.out_spec = '*'
            OR TRY_CAST(d.out_spec AS INTEGER) = p.out_token
         )
        WHERE d.profile = ?
    )
        SELECT seq, d_model AS model, d_precision AS precision,
           in_spec, out_spec, d_exec AS exec_mode, label,
            run_id, stamp, median(value) AS value,
            max(in_token) AS matched_in_token, max(unit) AS unit
    FROM joined
        GROUP BY seq, d_model, d_precision, in_spec, out_spec, d_exec, label,
              run_id, stamp
        ORDER BY seq
    """
    with _read_only(db_path) as con:
        df = con.execute(sql, [*run_ids, profile]).fetchdf()

    if df.empty:
        return df

    # display_rows.in_spec holds a prompt index (e.g. '0', '1', '2', ...),
    # not a token count — show the actual matched input token count in the
    # preview instead of the raw index number.
    actual_in = df.groupby("seq")["matched_in_token"].max()

    def _resolve_in_spec(spec: str, actual) -> str:
        if spec != "*" and pd.notna(actual):
            return str(int(actual))
        return spec

    df["in_spec"] = [
        _resolve_in_spec(spec, actual_in.get(seq))
        for seq, spec in zip(df["seq"], df["in_spec"])
    ]

    # Build one row per (seq, spec) with a column per run stamp. pivot_table
    # drops NaN index values and also explodes on large cross-products when
    # dropna=False, so we do it manually.
    spec_cols = ["seq", "model", "precision", "in_spec", "out_spec",
                 "exec_mode", "unit", "label"]
    specs = (df[spec_cols]
             .drop_duplicates(subset="seq")
             .sort_values("seq")
             .reset_index(drop=True))
    run_stamps = (df[["run_id", "stamp"]]
                  .drop_duplicates()
                  .assign(_order=lambda frame: frame["run_id"].map(run_order))
                  .sort_values("_order"))
    result = specs.copy()
    for _, run in run_stamps.iterrows():
        vals = (df[df["run_id"] == run["run_id"]]
                .set_index("seq")["value"])
        result[run["stamp"]] = result["seq"].map(vals)
    return result.drop(columns=["seq"])


def extra_rows(db_path: Path, run_ids: list[str],
               profile: str = "default") -> pd.DataFrame:
    """Perf rows in the selected runs that match no display_row (QA/sanity)."""
    if not run_ids:
        return pd.DataFrame()
    placeholders = ",".join(["?"] * len(run_ids))
    # The infer-only series is expected to have no display row — it is a
    # diagnostic, not part of any profile — so listing it here would bury
    # the genuinely unexpected series this check exists to surface.
    sql = f"""
    WITH m AS (
        SELECT DISTINCT model, precision, in_token, out_token, exec_mode, prompt_idx
        FROM perf
        WHERE run_id IN ({placeholders})
          AND {exclude_infer_sql()}
    )
    SELECT m.model, m.precision, m.in_token, m.out_token, m.exec_mode
    FROM m
    LEFT JOIN display_rows d
      ON  d.profile = ?
     AND d.model = m.model
     AND d.precision = m.precision
     AND d.exec_mode = m.exec_mode
     AND (
           d.in_spec = '*'
        OR TRY_CAST(d.in_spec AS INTEGER) = m.prompt_idx
     )
     AND (
           d.out_spec = '*'
        OR TRY_CAST(d.out_spec AS INTEGER) = m.out_token
     )
    WHERE d.profile IS NULL
    ORDER BY m.model, m.precision, m.in_token, m.out_token, m.exec_mode
    """
    with _read_only(db_path) as con:
        return con.execute(sql, [*run_ids, profile]).fetchdf()


# ---------------------------------------------------------------------------
# Trend + Regression
# ---------------------------------------------------------------------------

def series_history(db_path: Path, machine: str, model: str, precision: str,
                   in_token: int, out_token: int, exec_mode: str,
                   days: int = 60,
                   purpose_filter: str | None = None,
                   run_kinds: Sequence[str] | None = DEFAULT_RUN_KINDS,
                   ) -> pd.DataFrame:
    """Time-series of one perf point with rolling baseline stats.

    ``run_kinds`` defaults to daily-only: PR and ad-hoc test runs sit in the
    same table and would otherwise feed the rolling baseline (measured, 547
    ``pr`` and 112 ``test`` perf rows in a 10-day window). Manually excluded
    runs are dropped too — this and ``trend_regressions`` were the only two
    query paths that applied neither guard.
    """
    start = time.time()
    purpose_like = f"%{purpose_filter}%" if purpose_filter else None
    kind_clause, kind_params = _perf_flat_kind_clause(db_path, run_kinds)
    excl_clause = _perf_flat_exclusion_clause(db_path)
    with _read_only(db_path) as con:
        result = con.execute(f"""
            WITH base AS (
                SELECT ts, date, ov_version, ov_build, ww,
                       value, unit
                FROM perf_flat
                WHERE machine = ?
                  AND model = ? AND precision = ?
                  AND in_token = ? AND out_token = ?
                  AND exec_mode = ?
                  AND (? IS NULL OR COALESCE(purpose, '') ILIKE ?)
                  {kind_clause}
                  {excl_clause}
                  AND ts >= current_date - (? || ' DAY')::INTERVAL
            ),
            with_baseline AS (
                SELECT
                    b.*,
                    (
                        SELECT median(b2.value)
                        FROM base b2
                        WHERE b2.ts < b.ts
                          AND b2.ts >= b.ts - INTERVAL '30 DAY'
                    ) AS win_median,
                    (
                        SELECT count(*)
                        FROM base b2
                        WHERE b2.ts < b.ts
                          AND b2.ts >= b.ts - INTERVAL '30 DAY'
                    ) AS win_n
                FROM base b
            ),
            with_mad AS (
                SELECT
                    w.*,
                    (
                        SELECT median(abs(b2.value - w.win_median))
                        FROM base b2
                        WHERE b2.ts < w.ts
                          AND b2.ts >= w.ts - INTERVAL '30 DAY'
                    ) AS win_mad
                FROM with_baseline w
            )
            SELECT
                ts, date, ov_version, ov_build, ww,
                value, unit,
                win_median, win_mad, 1.4826 * win_mad AS win_sigma, win_n,
                CASE
                    WHEN win_mad IS NULL OR win_median IS NULL OR win_mad = 0 THEN NULL
                    ELSE (value - win_median) / (1.4826 * win_mad)
                END AS z_score,
                CASE
                    WHEN win_median IS NULL OR win_median = 0 THEN NULL
                    ELSE (value - win_median) / win_median
                END AS pct_diff,
                CASE
                    WHEN win_median IS NULL OR win_median = 0 OR win_mad IS NULL THEN NULL
                    ELSE win_mad / win_median
                END AS cv
            FROM with_mad
            ORDER BY ts
        """, [machine, model, precision, in_token, out_token, exec_mode,
               purpose_filter, purpose_like, *kind_params, days]
                           ).fetchdf()
        elapsed = time.time() - start
        log.debug(f"series_history({model}, {precision}, {in_token}, {out_token}) took {elapsed:.2f}s")
        return result


# ---------------------------------------------------------------------------
# Trend-based regression detection: recent window vs older baseline.
# ---------------------------------------------------------------------------

def trend_regressions(db_path: Path, machine: str,
                      *, recent_days: int = 7,
                      baseline_days: int = 21,
                      min_recent_points: int = 5,
                      min_baseline_points: int = 7,
                      purpose_filter: str | None = None,
                      run_kinds: Sequence[str] | None = DEFAULT_RUN_KINDS,
                      ) -> pd.DataFrame:
    """Per-series regression signal based on median comparison between two
    time windows.

    We want to answer 'has this series drifted slower in the last N days
    vs the N-days-before-that window?', not 'is today's point an outlier'.
    Single-point outliers and ingest noise get washed out by the medians.

    Rules:
      - recent window:  last ``recent_days``, ending now.
      - baseline window: the ``baseline_days`` preceding the recent window.
      - both windows need enough points (>= min_*_points) to be meaningful;
        otherwise ``status`` = 'insufficient_data'.

    Direction handling comes from ``data.series``: for latency units higher
    is worse, for throughput units lower is worse. ``pct_change`` is signed so that positive means "worse"
    regardless of unit, making sort-by-worst trivial.

    ``run_kinds`` defaults to daily-only, and manually excluded runs are
    dropped: both windows are medians over whatever rows land in them, so a
    burst of PR runs in the recent window is otherwise reported as a
    regression of the daily build.
    """
    start = time.time()
    purpose_like = f"%{purpose_filter}%" if purpose_filter else None
    kind_clause, kind_params = _perf_flat_kind_clause(db_path, run_kinds)
    excl_clause = _perf_flat_exclusion_clause(db_path)
    sql = f"""
    WITH base AS (
        SELECT machine, model, precision, in_token, out_token, exec_mode, unit,
               ts, value
        FROM perf_flat
        WHERE machine = ?
          AND ts >= current_date - ((? + ?) || ' DAY')::INTERVAL
          AND (? IS NULL OR COALESCE(purpose, '') ILIKE ?)
          {kind_clause}
          {excl_clause}
          AND value > 0
    ),
    tagged AS (
        SELECT *,
            CASE
                WHEN ts >= current_date - (? || ' DAY')::INTERVAL THEN 'recent'
                ELSE 'baseline'
            END AS window_tag
        FROM base
    ),
    window_medians AS (
        SELECT machine, model, precision, in_token, out_token, exec_mode,
               median(value) FILTER (WHERE window_tag = 'recent')   AS recent_median,
               median(value) FILTER (WHERE window_tag = 'baseline') AS baseline_median
        FROM tagged
        GROUP BY machine, model, precision, in_token, out_token, exec_mode
    ),
    window_mads AS (
        -- DuckDB can't mix GROUP BY with a named window that references
        -- an aggregate. Compute MAD in a separate pass, per series.
        SELECT t.machine, t.model, t.precision, t.in_token, t.out_token,
               t.exec_mode,
               median(abs(t.value - wm.recent_median))
                   FILTER (WHERE t.window_tag = 'recent') AS recent_mad,
               median(abs(t.value - wm.baseline_median))
                   FILTER (WHERE t.window_tag = 'baseline') AS baseline_mad
        FROM tagged t
        JOIN window_medians wm
          USING (machine, model, precision, in_token, out_token, exec_mode)
        GROUP BY t.machine, t.model, t.precision, t.in_token, t.out_token, t.exec_mode
    ),
    agg AS (
        SELECT t.machine, t.model, t.precision, t.in_token, t.out_token,
               t.exec_mode, t.unit,
               any_value(wm.recent_median) AS recent_median,
               any_value(wm.baseline_median) AS baseline_median,
               count(*)        FILTER (WHERE window_tag = 'recent')   AS recent_n,
               count(*)        FILTER (WHERE window_tag = 'baseline') AS baseline_n,
               any_value(wmad.recent_mad) AS recent_mad,
               any_value(wmad.baseline_mad) AS baseline_mad
        FROM tagged t
        LEFT JOIN window_medians wm
          USING (machine, model, precision, in_token, out_token, exec_mode)
        LEFT JOIN window_mads wmad
          USING (machine, model, precision, in_token, out_token, exec_mode)
        GROUP BY t.machine, t.model, t.precision, t.in_token, t.out_token,
                 t.exec_mode, t.unit
    )
    SELECT
        machine, model, precision, in_token, out_token, exec_mode, unit,
        recent_median, baseline_median, recent_n, baseline_n,
        recent_mad, baseline_mad,
        {direction_label_sql()} AS direction,
        CASE
            WHEN baseline_median IS NULL OR recent_median IS NULL
              OR baseline_median = 0 THEN NULL
            -- Signed positive = worse for both directions, so the UI can
            -- just sort DESC to surface regressions.
            WHEN {direction_label_sql()} = 'lower_is_better'
              THEN (recent_median - baseline_median) / baseline_median
            ELSE -((recent_median - baseline_median) / baseline_median)
        END AS worsening_pct,
        -- data.stats.mad_ratio, not a coefficient of variation: no 1.4826.
        -- The analysis engine's `cv` is the rescaled one; the column name
        -- here is historical and the two are not interchangeable.
        CASE
            WHEN recent_median IS NULL OR recent_median = 0 THEN NULL
            ELSE recent_mad / recent_median
        END AS recent_cv
    FROM agg
    """
    params = [machine, recent_days, baseline_days,
              purpose_filter, purpose_like, *kind_params, recent_days]
    with _read_only(db_path) as con:
        df = con.execute(sql, params).fetchdf()

    if df.empty:
        return df

    # Status derived in Python so we can thread sidebar thresholds through
    # without re-running SQL (viewer caches on threshold tuple).
    # Vectorized status check
    insufficient = (df["recent_median"].isna() | df["baseline_median"].isna() |
                    (df["recent_n"] < min_recent_points) |
                    (df["baseline_n"] < min_baseline_points))
    df["status"] = "ok"
    df.loc[insufficient, "status"] = "insufficient_data"

    # Vectorized direction sign (1 for lower_is_better units, -1 otherwise)
    signs = df["unit"].apply(direction_sign)
    sigma = MAD_TO_SIGMA * df["baseline_mad"]
    df["worsening_z"] = (signs
                          * (df["recent_median"] - df["baseline_median"])
                          / sigma.where(sigma > 0))
    result = df.sort_values("worsening_pct", ascending=False,
                            na_position="last").reset_index(drop=True)
    elapsed = time.time() - start
    log.debug(f"trend_regressions(machine={machine}, recent_days={recent_days}) returned {len(result)} rows in {elapsed:.2f}s")
    return result


# ---------------------------------------------------------------------------
# Run-to-run comparison
# ---------------------------------------------------------------------------

#: analysis_comparisons only ever names the top regressions (see
#: ingest/writer.py:_upsert_analysis), so it can enrich a series the fallback
#: join already found but must never be the sole source of the row list --
#: that would silently drop every improved/unchanged series whenever the pair
#: happens to have a stored regression.
_STORED_HISTORY_COLUMNS = (
    "history_count", "history_median", "history_mad", "history_sigma",
    "history_cv", "worsening_z", "reference_source", "within_fluctuation",
)


def fetch_run_comparison(
    db_path: Path,
    run_id_a: str,
    run_id_b: str,
) -> pd.DataFrame:
    """Compare two runs at the series level, complete, enriched with analysis.

    Every series either run reports comes from a direct ``perf`` join, so the
    result is never a subset. Where ``analysis_comparisons`` has a stored row
    for a series, its verdict/improvement_pct/history context -- computed
    once by the analysis engine and not re-derivable from a join -- overrides
    the freshly computed ones; series it does not name keep the fallback
    values.
    """
    keys = ["model", "precision", "in_token", "out_token", "exec_mode"]
    with _read_only(db_path) as con:
        df = con.execute("""
            WITH a AS (SELECT * FROM perf WHERE run_id = ?),
                 b AS (SELECT * FROM perf WHERE run_id = ?)
            SELECT
                COALESCE(a.model,     b.model)     AS model,
                COALESCE(a.precision, b.precision) AS precision,
                COALESCE(a.in_token,  b.in_token)  AS in_token,
                COALESCE(a.out_token, b.out_token) AS out_token,
                COALESCE(a.exec_mode, b.exec_mode) AS exec_mode,
                COALESCE(a.unit,      b.unit)       AS unit,
                a.unit AS current_unit,
                b.unit AS baseline_unit,
                a.value AS value_a,
                b.value AS value_b
            FROM a
            FULL OUTER JOIN b
              ON a.model     = b.model
             AND a.precision = b.precision
             AND a.in_token  = b.in_token
             AND a.out_token = b.out_token
             AND a.exec_mode = b.exec_mode
            ORDER BY model, precision, in_token, out_token, exec_mode
        """, [run_id_a, run_id_b]).fetchdf()
        df = _apply_fallback_metrics(df)
        if df.empty or "analysis_comparisons" not in _tables_for_db(db_path):
            return df

        history_cols = [c for c in _STORED_HISTORY_COLUMNS
                        if _has_column(db_path, "analysis_comparisons", c)]
        extra_select = "".join(f", ac.{c}" for c in history_cols)
        stored = con.execute(f"""
            SELECT ac.model, ac.precision, ac.in_token, ac.out_token,
                   ac.exec_mode,
                   ac.improvement_pct AS stored_improvement_pct,
                   ac.verdict AS stored_verdict{extra_select}
            FROM analysis_comparisons ac
            WHERE ac.run_id = ? AND ac.baseline_run_id = ?
        """, [run_id_a, run_id_b]).fetchdf()

    if stored.empty:
        return df

    # validate="one_to_one": both sides are already unique per series key.
    merged = df.merge(stored, on=keys, how="left", validate="one_to_one")
    has_stored = merged["stored_verdict"].notna()
    merged.loc[has_stored, "improvement_pct"] = merged.loc[has_stored, "stored_improvement_pct"]
    merged.loc[has_stored, "verdict"] = merged.loc[has_stored, "stored_verdict"]
    return merged.drop(columns=["stored_improvement_pct", "stored_verdict"])


# ---------------------------------------------------------------------------
# Count-based trend analysis
# ---------------------------------------------------------------------------

#: Kept as a module-level alias so the many call sites below read the same as
#: before; the definition itself lives in data.series with the other
#: cross-layer semantics.
_direction_sign = direction_sign


def series_trend(db_path: Path, machine: str, *, recent_runs_n: int = 3,
                 history_runs_n: int = 10,
                 run_kinds: Sequence[str] | None = DEFAULT_RUN_KINDS,
                 models: Sequence[str] | None = None,
                 exec_modes: Sequence[str] | None = None,
                 min_success_series: int = 0,
                 min_history_points: int = 3) -> pd.DataFrame:
    """Per-series comparison of the newest runs against the runs before them.

    Both windows are counted in *runs*, not days. The recent window is the
    last ``recent_runs_n`` runs; the history window is the ``history_runs_n``
    runs immediately preceding it. Medians and MAD make the comparison robust
    to the single-point outliers that iGPU rigs produce routinely.
    """
    cohort = recent_runs(db_path, machine,
                         limit=recent_runs_n + history_runs_n,
                         run_kinds=run_kinds,
                         min_success_series=min_success_series)
    if cohort.empty:
        return pd.DataFrame()

    run_ids = cohort["run_id"].tolist()
    recent_ids = set(run_ids[-recent_runs_n:])
    history_ids = set(run_ids[:-recent_runs_n])
    if not history_ids:
        return pd.DataFrame()

    perf = perf_for_runs(db_path, run_ids, models=models, exec_modes=exec_modes)
    if perf.empty:
        return pd.DataFrame()

    perf["window"] = perf["run_id"].map(
        lambda r: "recent" if r in recent_ids else "history"
    )
    keys = ["model", "precision", "in_token", "out_token", "exec_mode", "unit"]

    rows = []
    for key, group in perf.groupby(keys, dropna=False):
        recent = group.loc[group["window"] == "recent", "value"]
        history = group.loc[group["window"] == "history", "value"]
        unit = key[-1]
        row = dict(zip(keys, key))
        row["recent_n"] = int(recent.size)
        row["history_n"] = int(history.size)
        row["recent_median"] = float(recent.median()) if recent.size else None
        row["history_median"] = float(history.median()) if history.size else None
        row["latest_value"] = (float(group.sort_values("ts")["value"].iloc[-1])
                               if group.size else None)

        if history.size >= min_history_points and recent.size and history.median():
            mad = float((history - history.median()).abs().median())
            sigma = 1.4826 * mad
            median = float(history.median())
            delta = row["recent_median"] - median
            sign = _direction_sign(unit)
            row["history_mad"] = mad
            row["history_sigma"] = sigma
            row["history_cv"] = mad / median if median else None
            row["worsening_pct"] = sign * delta / median
            row["worsening_z"] = (sign * delta / sigma) if sigma > 0 else None
            row["status"] = "ok"
        else:
            row.update(history_mad=None, history_sigma=None, history_cv=None,
                       worsening_pct=None, worsening_z=None,
                       status="insufficient_data")
        row["direction"] = ("lower_is_better" if _direction_sign(unit) == 1
                            else "higher_is_better")
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values("worsening_pct", ascending=False,
                          na_position="last").reset_index(drop=True)


def series_history_for_runs(db_path: Path, machine: str, *,
                            model: str, precision: str,
                            in_token: int, out_token: int, exec_mode: str,
                            runs_n: int = 20,
                            run_kinds: Sequence[str] | None = DEFAULT_RUN_KINDS,
                            min_success_series: int = 0) -> pd.DataFrame:
    """Value history for one series over the newest ``runs_n`` runs."""
    cohort = recent_runs(db_path, machine, limit=runs_n, run_kinds=run_kinds,
                         min_success_series=min_success_series)
    if cohort.empty:
        return pd.DataFrame()
    run_ids = cohort["run_id"].tolist()
    placeholders = ",".join(["?"] * len(run_ids))
    kind_select = ("f.run_kind" if _has_column(db_path, "perf_flat", "run_kind")
                   else "'daily'")
    with _read_only(db_path) as con:
        return con.execute(f"""
            SELECT f.run_id, f.ts, f.ww, f.ov_version, {kind_select} AS run_kind,
                   f.value, f.unit
            FROM perf_flat f
            WHERE f.run_id IN ({placeholders})
              AND f.model = ? AND f.precision = ?
              AND f.in_token = ? AND f.out_token = ?
              AND f.exec_mode = ?
            ORDER BY f.ts
        """, [*run_ids, model, precision, in_token, out_token,
              exec_mode]).fetchdf()


def geomean_for_runs(db_path: Path, run_ids: Sequence[str], *,
                     models: Sequence[str] | None = None,
                     exec_modes: Sequence[str] | None = None,
                     common_series_only: bool = True) -> pd.DataFrame:
    """Geomean per run.

    With ``common_series_only`` the geomean is restricted to series present in
    every run of the cohort, so a run that simply measured fewer models does
    not look like a performance change.
    """
    perf = perf_for_runs(db_path, run_ids, models=models, exec_modes=exec_modes)
    if perf.empty:
        return pd.DataFrame()

    keys = ["model", "precision", "in_token", "out_token", "exec_mode"]
    if common_series_only:
        counts = perf.groupby(keys, dropna=False)["run_id"].nunique()
        complete = counts[counts == perf["run_id"].nunique()].index
        if len(complete):
            perf = perf.set_index(keys).loc[complete].reset_index()

    if perf.empty:
        return pd.DataFrame()

    import numpy as np

    grouped = perf.groupby(["run_id", "ts", "ww", "ov_version"], dropna=False)
    out = grouped["value"].agg(
        geomean=lambda v: float(np.exp(np.log(v).mean())),
        n_samples="size",
    ).reset_index()
    return out.sort_values("ts").reset_index(drop=True)


# Dashboard metric panels. 'throughput' is unit-driven rather than
# exec_mode-driven because throughput is recorded under several exec_mode
# names ('batch:1', 'batch:64', 'tps') depending on the benchmark.
GEOMEAN_METRICS: tuple[str, ...] = ("1st", "2nd", "pipeline", "throughput")


def _metric_rows(perf: pd.DataFrame, metric: str) -> pd.DataFrame:
    if metric == "throughput":
        unit = perf["unit"].fillna("").str.upper()
        return perf[(unit == "FPS") | (perf["exec_mode"] == "tps")]
    return perf[perf["exec_mode"] == metric]


def geomean_matrix(db_path: Path, machines: Sequence[str], *,
                   limit: int = 10,
                   run_kinds: Sequence[str] | None = DEFAULT_RUN_KINDS,
                   min_success_series: int = 0,
                   models: Sequence[str] | None = None,
                   as_of_ts=None) -> pd.DataFrame:
    """Per-machine, per-metric geomean trend, each over that machine's cohort.

    Every metric is reduced to the series that all of the machine's runs
    measured before the geomean is taken, so a run that lost models to
    failures moves the success count instead of the geomean. The intersection
    is per machine and per metric — mixing machines would compare rigs whose
    model sets differ.

    ``as_of_ts`` moves the trend's right edge back in time: each machine's
    cohort ends at its newest run at or before that instant.

    Returns one row per (machine, run, metric) with the run's success count
    attached for context.
    """
    import numpy as np

    keys = ["model", "precision", "in_token", "out_token", "exec_mode"]
    frames: list[pd.DataFrame] = []

    for machine in machines:
        cohort = recent_runs(db_path, machine, limit=limit,
                             run_kinds=run_kinds,
                             min_success_series=min_success_series,
                             before_ts=as_of_ts)
        if cohort.empty:
            continue

        run_ids = [str(r) for r in cohort["run_id"]]
        perf = perf_for_runs(db_path, run_ids, models=models)
        if perf.empty:
            continue

        counts = success_counts(db_path, run_ids)
        meta = cohort[["run_id", "ts", "stamp", "ov_version",
                       "purpose"]].copy()
        meta["machine"] = machine
        meta["success_count"] = meta["run_id"].map(counts).fillna(0).astype(int)
        # Runs that produced nothing drop out of the merge below, so carry the
        # cohort size along to keep them countable.
        meta["cohort_runs"] = len(run_ids)

        for metric in GEOMEAN_METRICS:
            sub = _metric_rows(perf, metric)
            if sub.empty:
                continue

            per_series = sub.groupby(keys, dropna=False)["run_id"].nunique()
            complete = per_series[per_series == sub["run_id"].nunique()]
            if complete.empty:
                continue
            sub = sub.merge(complete.reset_index()[keys], on=keys)

            agg = sub.groupby("run_id")["value"].agg(
                geomean=lambda v: float(np.exp(np.log(v).mean())),
                n_series="size",
            ).reset_index()
            agg["metric"] = metric
            agg["unit"] = next(iter(sub["unit"].dropna()), "")
            frames.append(agg.merge(meta, on="run_id"))

    if not frames:
        return pd.DataFrame()
    return (pd.concat(frames, ignore_index=True)
            .sort_values(["machine", "metric", "ts"])
            .reset_index(drop=True))


def phase_stats_for_runs(db_path: Path,
                         run_ids: Sequence[str]) -> pd.DataFrame:
    """Machine state during each phase of a run.

    ``machine_health_for_runs`` averages a whole test, blending the compile, the
    warm-up, the first token and the decode together. This keeps them apart, so
    a first token that got slower can be checked against the clock and throttle
    state of that phase alone. ``exec_mode`` names the phase; 'compile' and
    'warmup' rows carry no tokens and match no series. Only runs recorded by a
    llm_bench build that emits token timestamps have rows here.
    """
    if not run_ids or "perf_phase_stats" not in _tables_for_db(db_path):
        return pd.DataFrame()
    placeholders = ",".join(["?"] * len(run_ids))
    with _read_only(db_path) as con:
        return con.execute(f"""
            SELECT s.*, strftime(r.ts, '%Y%m%d_%H%M') AS stamp
            FROM perf_phase_stats s
            JOIN runs r USING (run_id)
            WHERE s.run_id IN ({placeholders})
            ORDER BY s.model, s.precision, s.in_token, s.exec_mode
        """, list(run_ids)).fetchdf()


def machine_health_for_runs(db_path: Path,
                            run_ids: Sequence[str]) -> pd.DataFrame:
    """Per-run machine telemetry summary for an explicit cohort."""
    if not run_ids or "machine_monitor_stats" not in _tables_for_db(db_path):
        return pd.DataFrame()
    placeholders = ",".join(["?"] * len(run_ids))
    with _read_only(db_path) as con:
        return con.execute(f"""
            SELECT h.*, r.ts, strftime(r.ts, '%Y%m%d_%H%M') AS stamp,
                   r.ov_version
            FROM run_machine_health h
            JOIN runs r USING (run_id)
            WHERE h.run_id IN ({placeholders})
            ORDER BY r.ts
        """, list(run_ids)).fetchdf()


def functional_issues_for_runs(db_path: Path,
                               run_ids: Sequence[str],
                               models: Sequence[str] | None = None) -> pd.DataFrame:
    """Functional issues for an explicit run cohort."""
    if not run_ids or "functional_issues" not in _tables_for_db(db_path):
        return pd.DataFrame()
    filters = ["fi.run_id IN ({})".format(",".join(["?"] * len(run_ids)))]
    params: list = list(run_ids)
    has_model = _has_column(db_path, "functional_issues", "model")
    if models and has_model:
        # Issues recorded before the model column existed have NULL there;
        # keep them visible rather than silently dropping old failures.
        filters.append(
            "(fi.model IN ({}) OR fi.model IS NULL)".format(
                ",".join(["?"] * len(models)))
        )
        params.extend(models)
    model_select = ("fi.model, fi.precision" if has_model
                    else "CAST(NULL AS TEXT) AS model, CAST(NULL AS TEXT) AS precision")
    with _read_only(db_path) as con:
        return con.execute(f"""
            SELECT fi.run_id, r.machine,
                   strftime(r.ts, '%Y%m%d_%H%M') AS stamp,
                   r.ts, r.ov_version,
                   fi.nodeid, fi.outcome, fi.message,
                   {model_select}
            FROM functional_issues fi
            JOIN runs r USING (run_id)
            WHERE {' AND '.join(filters)}
            ORDER BY r.ts DESC, fi.nodeid
        """, params).fetchdf()


def run_detail(db_path: Path, run_id: str) -> pd.DataFrame:
    """Return the metadata and outcome counters for one exact run."""
    with _read_only(db_path) as con:
        return con.execute("""
            SELECT run_id, machine, ts, strftime(ts, '%Y%m%d_%H%M') AS stamp,
                   purpose, triggered_by, ov_version, device,
                   total_tests, passed_tests, failed_tests,
                   error_tests, skipped_tests, build_url
            FROM runs
            WHERE run_id = ?
        """, [run_id]).fetchdf()


def analysis_for_run(db_path: Path, run_id: str) -> pd.DataFrame:
    """Return noteworthy persisted performance comparisons for one run."""
    if "analysis_comparisons" not in _tables_for_db(db_path):
        return pd.DataFrame()
    with _read_only(db_path) as con:
        return con.execute("""
            SELECT model, precision, in_token, out_token, exec_mode, unit,
                   current_value, baseline_value, improvement_pct,
                   verdict, worsening_z
            FROM analysis_comparisons
            WHERE run_id = ? AND verdict IN ('regressed', 'improved')
            ORDER BY CASE WHEN verdict = 'regressed' THEN 0 ELSE 1 END,
                     improvement_pct
        """, [run_id]).fetchdf()


def _effective_triggered_by(row: dict, *, fallback: str) -> str:
    """Resolve the trigger identity for a legacy row with missing metadata."""
    value = row.get("triggered_by")
    if isinstance(value, str) and value.strip():
        return value.strip()
    purpose = str(row.get("purpose") or "")
    description = str(row.get("description") or "")
    parsed = parse_triggered_by(purpose, description)
    if parsed:
        return parsed
    text = f"{purpose} {description}".strip().lower()
    if "timer" in text and fallback == "scheduler":
        return "scheduler"
    return fallback if fallback else "unknown"


def recent_builds(db_path: Path, *, purpose: str, triggered_by: str,
                  limit: int = 10) -> list[dict]:
    """Builds a scheduled cycle has covered, newest first.

    Companion to ``daily_digest``: it answers "which build do I report on"
    without the caller having to guess a date. ``machines`` is the count of
    distinct machines that produced an eligible run for the build, so a
    caller can skip a build the fleet has only partly finished.
    """
    machines_sql = """
        SELECT ov_build,
               count(DISTINCT machine) AS machines,
               count(*)                AS runs,
               min(ts)                 AS first_ts,
               max(ts)                 AS last_ts,
               any_value(ov_version)   AS ov_version,
               any_value(ov_sha)       AS ov_sha
        FROM runs_with_flags r
        WHERE COALESCE(r.ov_build, '') <> ''
          AND COALESCE(r.purpose, '') = ?
          AND COALESCE(r.triggered_by, '') = ?
          AND NOT r.is_partial
          AND NOT r.excluded
        GROUP BY ov_build
        ORDER BY max(ts) DESC
        LIMIT ?
    """
    with _read_only(db_path) as con:
        rows = con.execute(machines_sql,
                           [purpose, triggered_by, max(1, int(limit))]).fetchdf()
    return rows.to_dict(orient="records")


def _html_report_url(base_url: str | None, row: dict) -> str | None:
    if not base_url:
        return None
    parsed = urlparse(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    report_file = str(row.get("report_file") or "")
    match = re.fullmatch(r"daily\.(\d{8}_\d{4})\.summary\.json", report_file)
    machine = str(row.get("machine") or "")
    if match is None or not machine:
        return None
    stamp = match.group(1)
    return (
        f"{base_url.rstrip('/')}/daily/{quote(machine, safe='')}/"
        f"{stamp[:4]}.{stamp[4:6]}/daily.{stamp}.html"
    )


#: Pre-regression samples used to describe a series' normal fluctuation.
_FLUCTUATION_HISTORY_RUNS = 20
#: Follow-up states that neither count as unresolved nor color the fleet.
_CLOSED_EVENT_STATES = frozenset({"recovered", "fluctuation"})
#: Latest post-regression samples whose median is compared with that band.
_FLUCTUATION_LEVEL_RUNS = 3
_REGRESSION_HISTORY_DAYS = 21
_MAX_REGRESSION_EVENT_DETAILS = 50
_RegressionCohort = tuple[SeriesKey, str | None, str | None]


def _fluctuation_band(values: Sequence[float], reference: float,
                      unit: str | None) -> float | None:
    """Worst worsening fraction a series reached before its alert, as noise.

    The band is the larger of the 90th percentile of pre-regression worsening
    excursions and their median + z_threshold robust sigmas, both relative to
    the frozen reference, so a series that routinely swings by 8% does not
    keep an 8% alert open. ``None`` when there are too few samples.
    """
    worsening = sorted(
        -pct for pct in (improvement_pct(v, reference, unit) for v in values)
        if pct is not None
    )
    if len(worsening) < _COMPARE_CONFIG.min_baseline_points:
        return None
    position = 0.9 * (len(worsening) - 1)
    lower = math.floor(position)
    upper = min(lower + 1, len(worsening) - 1)
    p90 = worsening[lower] + (worsening[upper] - worsening[lower]) * (position - lower)
    center = statistics.median(worsening)
    mad = statistics.median(abs(value - center) for value in worsening)
    return max(p90, center + _COMPARE_CONFIG.z_threshold * MAD_TO_SIGMA * mad)


def _regression_samples(
    con: duckdb.DuckDBPyConnection, run_ids: list[str],
) -> Iterator[dict]:
    """Stream alerts and exact-series measurements in replay order."""
    cursor = con.execute(f"""
        WITH eligible AS (
            SELECT unnest(ids) AS run_id, generate_subscripts(ids, 1) AS replay_order
            FROM (SELECT ?::VARCHAR[] AS ids)
        ), alerts AS (
            SELECT a.run_id, r.machine, {series_key_sql('a')}, a.unit,
                   a.baseline_run_id, a.baseline_value, a.threshold_pct,
                   a.reference_source, b.ov_version AS baseline_ov_version,
                   b.model_cache AS baseline_model_cache
            FROM analysis_comparisons a JOIN eligible e USING (run_id)
            JOIN runs r USING (run_id)
            LEFT JOIN runs b ON b.run_id = a.baseline_run_id
                AND b.machine = r.machine AND b.ts < r.ts
            WHERE a.verdict = 'regressed' AND {exclude_infer_sql('a.exec_mode')}
        ), keys AS (
            SELECT DISTINCT machine, {series_key_sql()}, unit FROM alerts
        ), samples AS (
            SELECT p.run_id, {series_key_sql('p')}, p.unit, p.value
            FROM perf p JOIN eligible e USING (run_id) JOIN runs r USING (run_id)
            JOIN keys k ON r.machine = k.machine
                AND {' AND '.join(f'p.{c} = k.{c}' for c in SERIES_KEY_COLUMNS)}
                AND p.unit IS NOT DISTINCT FROM k.unit
        ), matched AS (
            SELECT COALESCE(a.run_id, p.run_id) AS run_id,
                   {', '.join(f'COALESCE(a.{c}, p.{c}) AS {c}' for c in (*SERIES_KEY_COLUMNS, 'unit'))},
                   p.value, a.run_id IS NOT NULL AS is_alert, a.baseline_run_id,
                   a.baseline_value, a.threshold_pct, a.reference_source,
                   a.baseline_ov_version, a.baseline_model_cache
            FROM samples p FULL OUTER JOIN alerts a ON p.run_id = a.run_id
                AND {' AND '.join(f'p.{c} = a.{c}' for c in SERIES_KEY_COLUMNS)}
                AND p.unit IS NOT DISTINCT FROM a.unit
        )
        SELECT e.replay_order, m.* EXCLUDE (run_id)
        FROM eligible e LEFT JOIN matched m USING (run_id)
        ORDER BY e.replay_order
    """, [run_ids])
    columns = [column[0] for column in cursor.description]
    while batch := cursor.fetchmany(2048):
        yield from (dict(zip(columns, row)) for row in batch)


def _regression_lifecycle(
    con: duckdb.DuckDBPyConnection, selected_rows: list[dict], *,
    purpose: str, triggered_by: str, html_report_base_url: str | None,
) -> tuple[list[dict], list[str]]:
    """Replay the last 21 days of alerts against frozen references."""
    if not selected_rows:
        return [], []
    values = ",".join("(?, ?)" for _ in selected_rows)
    params = [
        value for row in selected_rows for value in (row["machine"], row["ts"])
    ]
    history = con.execute(f"""
        WITH cutoffs(machine, ts) AS (VALUES {values}), historical_runs AS (
            SELECT r.machine, r.run_id, r.ts, r.ingested_at, r.purpose,
                   r.triggered_by, r.description, r.ov_version, r.model_cache,
                   r.report_file, r.rawlog_path
            FROM runs_with_flags r JOIN cutoffs c ON r.machine = c.machine
            WHERE r.ts BETWEEN c.ts - INTERVAL '{_REGRESSION_HISTORY_DAYS} days' AND c.ts
              AND COALESCE(r.purpose, '') = ?
              AND NOT r.is_partial AND NOT r.excluded
        )
        SELECT h.*, ar.regressed_count AS stored_regressed_count,
               COALESCE(details.n, 0) AS stored_regression_details
        FROM historical_runs h
        LEFT JOIN analysis_results ar USING (run_id)
        LEFT JOIN (
            SELECT run_id, count(*) AS n FROM analysis_comparisons a
            JOIN historical_runs USING (run_id)
            WHERE a.verdict = 'regressed' AND {exclude_infer_sql('a.exec_mode')}
            GROUP BY run_id
        ) details USING (run_id)
        ORDER BY h.ts, h.ingested_at ASC NULLS FIRST, h.run_id
    """, [*params, purpose]).fetchdf().to_dict(orient="records")
    history = [
        row for row in history
        if _effective_triggered_by(row, fallback=triggered_by) == triggered_by
    ]
    # Stop at the selected run even when another run has the same timestamp.
    selected_ids = {str(row["machine"]): str(row["run_id"]) for row in selected_rows}
    stopped: set[str] = set()
    eligible = []
    for row in history:
        machine = str(row["machine"])
        if machine not in stopped:
            eligible.append(row)
        if str(row["run_id"]) == selected_ids[machine]:
            stopped.add(machine)
    run_ids = [str(row["run_id"]) for row in eligible]
    incomplete_machines = sorted({
        str(row["machine"]) for row in eligible
        if row["stored_regressed_count"] is not None
        and row["stored_regressed_count"] > row["stored_regression_details"]
    })
    warnings = [
        "Regression follow-up coverage is incomplete for "
        + ", ".join(incomplete_machines)
        + ": historical stored totals exceed available detail rows; "
        "unresolved counts cover known alerts only."
    ] if incomplete_machines else []
    if not any(row["stored_regression_details"] for row in eligible):
        return [], warnings

    series_history: dict[str, dict[_RegressionCohort, deque[float]]] = {}
    active_by_machine: dict[str, dict[_RegressionCohort, dict]] = {}
    resolved: list[dict] = []
    for order, rows in groupby(
        _regression_samples(con, run_ids), key=lambda row: row["replay_order"],
    ):
        run = eligible[order - 1]
        run_id, machine = str(run["run_id"]), str(run["machine"])
        cache = run["model_cache"] or None
        active = active_by_machine.setdefault(machine, {})
        pre_values = series_history.setdefault(machine, {})
        samples: dict[_RegressionCohort, float] = {}
        alerts: dict[_RegressionCohort, dict] = {}
        for row in rows:
            if row["model"] is None:
                continue
            cohort = (SeriesKey.from_row(row), row["unit"], cache)
            value = row["value"]
            if value is not None and math.isfinite(value) and value > 0:
                samples[cohort] = value
            if row["is_alert"]:
                alerts[cohort] = row

        report_url = _html_report_url(html_report_base_url, run)
        for cohort, event in list(active.items()):
            current = samples.get(cohort)
            pct = improvement_pct(current, event["baseline_value"], cohort[1])
            event.update(
                run_id=run_id, current_value=current if pct is not None else None,
                improvement_pct=pct,
                ov_version=run["ov_version"], ts=run["ts"],
                report_file=run["report_file"], rawlog_path=run["rawlog_path"],
                html_report_url=report_url,
                age_days=(run["ts"] - event["first_bad_ts"]).days,
            )
            if pct is None:
                event.update(status="unknown", recovery_count=0)
                event["_worsening"].clear()
            elif pct <= -event["recovery_tolerance"]:
                event.update(status="ongoing", recovery_count=0)
                event["_worsening"].append(-pct)
            else:
                event["_worsening"].append(-pct)
                event["recovery_count"] += 1
                event["status"] = (
                    "recovered" if event["recovery_count"] >= 2 else "recovery_pending"
                )
                if event["status"] == "recovered":
                    if run_id == selected_ids[machine]:
                        resolved.append(event)
                    del active[cohort]
        for cohort, alert in alerts.items():
            series, unit, _ = cohort
            tolerance = alert.get("threshold_pct")
            if tolerance is None or not math.isfinite(tolerance) or tolerance <= 0:
                tolerance = _COMPARE_CONFIG.pct_threshold
            baseline = alert.get("baseline_value")
            reference_cache = alert.get("baseline_model_cache") or None
            valid_reference = (
                baseline is not None and math.isfinite(baseline) and baseline > 0
                and (reference_cache is None or reference_cache == cache)
            )
            existing = active.get(cohort)
            if existing is not None and (existing["baseline_value"] is not None
                                         or not valid_reference):
                continue
            first_value = samples.get(cohort)
            first_pct = (
                improvement_pct(first_value, baseline, unit)
                if valid_reference else None
            )
            active[cohort] = {
                **dict(zip(SERIES_KEY_COLUMNS, series.as_tuple())),
                "machine": machine,
                "unit": unit,
                "run_id": run_id,
                "baseline_run_id": alert["baseline_run_id"],
                "baseline_ov_version": alert["baseline_ov_version"],
                "baseline_value": baseline if valid_reference else None,
                "reference_source": alert["reference_source"],
                "current_value": first_value if first_pct is not None else None,
                "improvement_pct": first_pct,
                "status": "new" if first_pct is not None else "unknown",
                "first_bad_run_id": run_id,
                "first_bad_ov_version": run["ov_version"],
                "first_bad_ts": run["ts"],
                "ov_version": run["ov_version"],
                "ts": run["ts"],
                "report_file": run["report_file"],
                "rawlog_path": run["rawlog_path"],
                "age_days": 0,
                "recovery_count": 0,
                "recovery_tolerance": tolerance,
                "reference_model_cache": reference_cache or cache,
                "html_report_url": report_url,
                "_band": (
                    _fluctuation_band(pre_values.get(cohort, ()), baseline, unit)
                    if valid_reference else None
                ),
                "_worsening": deque(
                    [] if first_pct is None else [-first_pct], maxlen=_FLUCTUATION_LEVEL_RUNS,
                ),
            }
        for cohort, value in samples.items():
            if cohort not in pre_values:
                pre_values[cohort] = deque(maxlen=_FLUCTUATION_HISTORY_RUNS)
            pre_values[cohort].append(value)
    result = [event for active in active_by_machine.values() for event in active.values()]
    result.extend(resolved)
    for event in result:
        band = event.pop("_band")
        recent = event.pop("_worsening")
        event["confirmed"] = False
        if selected_ids[event["machine"]] == "":
            event.update(status="unknown", current_value=None, improvement_pct=None,
                         recovery_count=0)
        elif (event["status"] in {"ongoing", "recovery_pending"}
              and band is not None and len(recent) == _FLUCTUATION_LEVEL_RUNS):
            level = statistics.median(recent)
            event.update(fluctuation_band_pct=band, fluctuation_level_pct=level)
            if level <= band:
                event["status"] = "fluctuation"
            elif event["status"] == "ongoing":
                event["confirmed"] = True
    result.sort(key=lambda row: (
        not row["confirmed"],
        row["status"] in _CLOSED_EVENT_STATES,
        float(row["improvement_pct"]) if row["improvement_pct"] is not None
        and math.isfinite(row["improvement_pct"]) else 0,
        row["machine"], row["model"], row["precision"], row["in_token"], row["out_token"],
        row["exec_mode"], row["unit"] or "", row["first_bad_run_id"],
    ))
    return result, warnings


def daily_digest(db_path: Path, *, ov_build: str, purpose: str,
                 triggered_by: str, expected_machines: Sequence[str],
                 max_functional_issues: int = 20,
                 top_regressions: int | None = 10,
                 top_improvements: int = 5,
                 html_report_base_url: str | None = None,
                 ov_sha: str | None = None) -> dict:
    """Build a bounded fleet summary for one OpenVINO build across the fleet.

    The cycle is identified by ``ov_build`` rather than by a calendar date:
    machines start their nightly run at their own local times, so a batch
    straddles midnight (observed 23:41 -> 00:11) and no ``day_start_hour``
    splits it the same way for every machine. A build is the thing actually
    under test, and it pins the code exactly -- ``ov_build`` maps 1:1 to
    ``ov_sha`` across the fleet.

    A build that stays current for more than one night is re-tested, so this
    keeps only the newest eligible run per machine and reports how many
    candidates each machine had in ``candidate_count``.
    """
    ov_build = str(ov_build).strip()
    if not ov_build:
        raise ValueError("ov_build must not be empty")
    ov_sha = str(ov_sha).strip() if ov_sha else None
    machines = list(dict.fromkeys(expected_machines))
    if not machines:
        raise ValueError("expected_machines must not be empty")

    placeholders = ",".join(["?"] * len(machines))
    sha_clause = "AND COALESCE(r.ov_sha, '') = ?" if ov_sha else ""
    params = [ov_build, *machines, purpose]
    if ov_sha:
        params.append(ov_sha)
    with _read_only(db_path) as con:
        selected = con.execute(f"""
            SELECT machine, run_id, ts, strftime(ts, '%Y%m%d_%H%M') AS stamp,
                   ov_version, ov_build, ov_sha, purpose, triggered_by,
                   description,
                   device, total_tests, passed_tests, failed_tests,
                   error_tests, skipped_tests, skipped_cases, expected_cases,
                   duration_sec, report_file, rawlog_path, build_url
            FROM runs_with_flags r
            WHERE COALESCE(r.ov_build, '') = ?
              AND r.machine IN ({placeholders})
              AND COALESCE(r.purpose, '') = ?
                            {sha_clause}
              AND NOT r.is_partial
              AND NOT r.excluded
            ORDER BY machine, ts DESC, ingested_at DESC, run_id DESC
                """, params).fetchdf()

        eligible_rows = [
            {
                **row,
                "effective_triggered_by": _effective_triggered_by(row, fallback=triggered_by),
            }
            for row in selected.to_dict(orient="records")
        ]
        eligible_rows = [
            row for row in eligible_rows
            if row["effective_triggered_by"] == triggered_by
        ]
        candidate_counts: dict[str, int] = {}
        for row in eligible_rows:
            machine = str(row["machine"])
            candidate_counts[machine] = candidate_counts.get(machine, 0) + 1
        selected_by_machine: dict[str, dict] = {}
        for row in eligible_rows:
            selected_by_machine.setdefault(str(row["machine"]), row)
        selected_rows = list(selected_by_machine.values())
        for row in selected_rows:
            row["candidate_count"] = candidate_counts[str(row["machine"])]

        if selected_rows:
            # Counted against `expected_cases`, which sums the tests'
            # `expected_series` and therefore knows only the token family.
            # data.counts owns both halves of that contract.
            counts_by_run = count_success_series(
                con, [str(row["run_id"]) for row in selected_rows],
            )
            for row in selected_rows:
                success = counts_by_run.get(str(row["run_id"]), 0)
                skipped = int(row.get("skipped_cases") or 0)
                total = int(row.get("expected_cases") or 0)
                row["series_total"] = total
                row["series_skipped"] = skipped
                row["series_success"] = success
                row["series_failed"] = failed_series(total, skipped, success)
                # The clamp inside failed_series is what hid the infer
                # overflow, so the inconsistency is reported rather than
                # absorbed.
                row["counts_consistent"] = counts_are_consistent(
                    total, skipped, success)
        run_ids = [str(row["run_id"]) for row in selected_rows]
        issue_rows: list[dict] = []
        comparison_rows: list[dict] = []
        analysis_totals: list[dict] = []
        validation_rows: list[dict] = []
        if run_ids:
            run_placeholders = ",".join(["?"] * len(run_ids))
            last_good_by_run: dict[str, dict] = {}
            if "analysis_results" in _tables_for_db(db_path):
                last_good_rows = con.execute(f"""
                    SELECT current.run_id, previous.run_id AS last_good_run_id,
                           previous.machine AS last_good_machine,
                           previous.report_file AS last_good_report_file
                    FROM analysis_results current
                    JOIN runs current_run ON current_run.run_id = current.run_id
                    LEFT JOIN runs previous ON previous.run_id = current.last_known_good_run_id
                        AND previous.machine = current_run.machine
                        AND previous.ts < current_run.ts
                    WHERE current.run_id IN ({run_placeholders})
                """, run_ids).fetchdf().to_dict(orient="records")
                last_good_by_run = {str(row["run_id"]): row for row in last_good_rows}
            issue_rows = con.execute(f"""
                  SELECT r.machine, fi.run_id, fi.nodeid, fi.outcome,
                      fi.message, fi.model, fi.precision, r.rawlog_path
                FROM functional_issues fi
                JOIN runs r USING (run_id)
                WHERE fi.run_id IN ({run_placeholders})
                ORDER BY r.machine, fi.nodeid
                LIMIT ?
            """, [*run_ids, max(0, int(max_functional_issues))]).fetchdf().to_dict(
                orient="records"
            )
            failed_series_by_run = {
                str(row["run_id"]): int(row.get("series_failed") or 0)
                for row in selected_rows
            }
            for issue in issue_rows:
                issue["failed_series"] = failed_series_by_run.get(
                    str(issue.get("run_id")), 0
                )
                last_good = last_good_by_run.get(str(issue.get("run_id")), {})
                issue["last_good_run_id"] = last_good.get("last_good_run_id")
                issue["last_good_html_report_url"] = _html_report_url(
                    html_report_base_url,
                    {
                        "machine": last_good.get("last_good_machine"),
                        "report_file": last_good.get("last_good_report_file"),
                    },
                )
            comparison_rows = con.execute(f"""
                SELECT r.machine, a.run_id, a.model, a.precision,
                       a.in_token, a.out_token, a.exec_mode, a.unit,
                       a.current_value, a.baseline_value,
                       a.improvement_pct, a.verdict, a.worsening_z
                FROM analysis_comparisons a
                JOIN runs r USING (run_id)
                WHERE a.run_id IN ({run_placeholders})
            """, run_ids).fetchdf().to_dict(orient="records")
            # Verdict totals come from analysis_results, not from counting
            # the rows above: what ingest carries across is the aggregate
            # plus the top regressions, so counting comparisons would report
            # only the regressed ones and call every machine 100% regressed.
            if "run_validations" in _tables_for_db(db_path):
                validation_rows = con.execute(f"""
                    SELECT r.machine, v.run_id, v.code, v.severity, v.detail
                    FROM run_validations v
                    JOIN runs r USING (run_id)
                    WHERE v.run_id IN ({run_placeholders})
                    ORDER BY v.severity, r.machine, v.code
                """, run_ids).fetchdf().to_dict(orient="records")
            if "analysis_results" in _tables_for_db(db_path):
                analysis_totals = con.execute(f"""
                    SELECT r.machine, ar.compared_count, ar.improved_count,
                           ar.same_count, ar.regressed_count
                    FROM analysis_results ar
                    JOIN runs r USING (run_id)
                    WHERE ar.run_id IN ({run_placeholders})
                """, run_ids).fetchdf().to_dict(orient="records")
        cutoffs = list(selected_rows)
        if selected_rows:
            latest_ts = max(row["ts"] for row in selected_rows)
            cutoffs.extend(
                {"machine": machine, "ts": latest_ts, "run_id": ""}
                for machine in machines if machine not in selected_by_machine
            )
        if "analysis_results" in _tables_for_db(db_path):
            regression_events, tracking_warnings = _regression_lifecycle(
                con, cutoffs, purpose=purpose, triggered_by=triggered_by,
                html_report_base_url=html_report_base_url,
            )
        else:
            regression_events = []
            tracking_warnings = ["Regression follow-up unavailable: no stored analysis totals."]

    selected_by_machine = {str(row["machine"]): row for row in selected_rows}
    verdict_counts: dict[str, dict[str, int]] = {}
    for row in analysis_totals:
        counts = {verdict: int(row.get(f"{verdict}_count") or 0)
                  for verdict in ("improved", "same", "regressed")}
        counts["compared"] = int(row.get("compared_count") or 0)
        verdict_counts[str(row["machine"])] = counts

    unresolved_by_machine = Counter(
        event["machine"] for event in regression_events
        if event["status"] not in _CLOSED_EVENT_STATES
    )
    confirmed_by_machine = Counter(
        event["machine"] for event in regression_events if event["confirmed"]
    )
    machine_rows = []
    duplicate_machines = []
    versions = set()
    for machine in machines:
        row = selected_by_machine.get(machine)
        if row is None:
            machine_rows.append({
                "machine": machine, "status": "missing",
                "unresolved_regressions": unresolved_by_machine[machine],
                "confirmed_regressions": confirmed_by_machine[machine],
            })
            continue
        failed = int(row.get("failed_tests") or 0)
        errors = int(row.get("error_tests") or 0)
        total = int(row.get("total_tests") or 0)
        row["status"] = "failed" if failed or errors or total == 0 else "success"
        row["performance"] = verdict_counts.get(machine, {})
        row["performance_status"] = (
            "available" if machine in verdict_counts else "unavailable"
        )
        row["unresolved_regressions"] = unresolved_by_machine[machine]
        row["confirmed_regressions"] = confirmed_by_machine[machine]
        row["validations"] = [
            {"code": v["code"], "severity": v["severity"], "detail": v["detail"]}
            for v in validation_rows if str(v["machine"]) == machine
        ]
        row["viewer_query"] = f"?run_id={row['run_id']}"
        row["html_report_url"] = _html_report_url(html_report_base_url, row)
        machine_rows.append(row)
        if row.get("ov_version"):
            versions.add(str(row["ov_version"]))
        if int(row.get("candidate_count") or 0) > 1:
            duplicate_machines.append(machine)

    regressions = [r for r in comparison_rows if r.get("verdict") == "regressed"]
    improvements = [r for r in comparison_rows if r.get("verdict") == "improved"]
    regressions.sort(key=lambda r: float(r.get("improvement_pct") or 0.0))
    improvements.sort(key=lambda r: float(r.get("improvement_pct") or 0.0), reverse=True)

    missing = [r["machine"] for r in machine_rows if r["status"] == "missing"]
    failed = [r["machine"] for r in machine_rows if r["status"] == "failed"]
    regressed_machines = {str(r["machine"]) for r in regressions}
    if missing:
        status = "incomplete"
    elif failed or confirmed_by_machine:
        status = "red"
    elif regressed_machines or unresolved_by_machine or tracking_warnings:
        status = "yellow"
    else:
        status = "green"

    warnings = list(tracking_warnings)
    if len(regression_events) > _MAX_REGRESSION_EVENT_DETAILS:
        warnings.append(
            f"Showing {_MAX_REGRESSION_EVENT_DETAILS} of {len(regression_events)} "
            "regression follow-up events. Machine counts and status include all events."
        )
    if len(versions) > 1:
        warnings.append("Machines used different OpenVINO versions.")
    if duplicate_machines:
        # A build that stays current for more than one night is simply
        # re-tested, so every machine having several candidates is the norm
        # here, not an anomaly. Name machines only when they disagree with
        # the fleet, which is the case actually worth looking at.
        if len(duplicate_machines) == len(selected_rows):
            warnings.append(
                f"Build re-tested: newest run per machine kept "
                f"({max(int(r.get('candidate_count') or 1) for r in selected_rows)} "
                f"eligible runs each)."
            )
        else:
            warnings.append("Multiple eligible runs existed for: "
                            + ", ".join(duplicate_machines))
    unavailable = [
        r["machine"] for r in machine_rows
        if r.get("status") != "missing" and r.get("performance_status") == "unavailable"
    ]
    if unavailable:
        warnings.append("Performance comparison unavailable for: " + ", ".join(unavailable))
    unknown_events = sum(event["status"] == "unknown" for event in regression_events)
    if unknown_events:
        warnings.append(
            f"{unknown_events} unresolved regressions lack a valid reference or "
            "matching latest measurement/model cache; recovery is unknown."
        )
    # Invariant violations last but never omitted: the whole point is that a
    # number which does not add up should not be able to look plausible.
    for violation in validation_rows:
        warnings.append(
            f"[{violation['severity']}] {violation['machine']}: "
            f"{violation['detail']}"
        )

    return {
        "schema_version": 1,
        "generated_at": dt.datetime.now(dt.timezone.utc),
        "selection": {
            "ov_build": ov_build,
            "ov_sha": ov_sha,
            "purpose": purpose,
            "triggered_by": triggered_by,
        },
        "summary": {
            "status": status,
            "expected_machines": len(machines),
            "completed_machines": len(selected_rows),
            "successful_machines": sum(r.get("status") == "success" for r in machine_rows),
            "failed_machines": len(failed),
            "confirmed_regression_machines": len(confirmed_by_machine),
        },
        "machines": machine_rows,
        "validations": validation_rows,
        "functional_issues": issue_rows,
        "regression_events": regression_events[:_MAX_REGRESSION_EVENT_DETAILS],
        "regression_events_total": len(regression_events),
        "top_regressions": (
            regressions if top_regressions is None or top_regressions < 0
            else regressions[:max(0, int(top_regressions))]
        ),
        "top_improvements": improvements[:max(0, int(top_improvements))],
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Trend-aware run comparison
# ---------------------------------------------------------------------------

def compare_runs_with_trend(db_path: Path, machine: str,
                            run_id_a: str, run_id_b: str, *,
                            history_runs_n: int = 10,
                            run_kinds: Sequence[str] | None = DEFAULT_RUN_KINDS,
                            models: Sequence[str] | None = None,
                            min_success_series: int = 0,
                            min_history_points: int = 3) -> pd.DataFrame:
    """Compare two runs with each run's own preceding history as context.

    A raw A-vs-B delta cannot tell a real change from ordinary run-to-run
    scatter. For each series we also compute the median of the runs preceding
    each side, so the UI can say whether A moved outside its own normal range
    or merely landed on a different point of the same distribution.
    """
    base = fetch_run_comparison(db_path, run_id_a, run_id_b)
    if base.empty:
        return base
    if models:
        base = base[base["model"].isin(models)]
        if base.empty:
            return base

    def _history(run_id: str) -> pd.DataFrame:
        with _read_only(db_path) as con:
            row = con.execute("SELECT ts FROM runs WHERE run_id = ?",
                              [run_id]).fetchone()
        if not row:
            return pd.DataFrame()
        # +1 then drop: `recent_runs` is inclusive of the anchor run itself.
        cohort = recent_runs(db_path, machine, limit=history_runs_n + 1,
                             run_kinds=run_kinds,
                             min_success_series=min_success_series,
                             before_ts=row[0])
        if cohort.empty:
            return pd.DataFrame()
        prior_ids = [r for r in cohort["run_id"].tolist() if r != run_id]
        if not prior_ids:
            return pd.DataFrame()
        return perf_for_runs(db_path, prior_ids, models=models)

    keys = ["model", "precision", "in_token", "out_token", "exec_mode"]

    def _stats(history: pd.DataFrame, suffix: str) -> pd.DataFrame:
        if history.empty:
            return pd.DataFrame(columns=[*keys, f"median_{suffix}",
                                         f"sigma_{suffix}", f"n_{suffix}"])
        grouped = history.groupby(keys, dropna=False)["value"]
        out = grouped.agg(**{
            f"median_{suffix}": "median",
            f"n_{suffix}": "size",
        }).reset_index()
        mad = grouped.agg(lambda v: float((v - v.median()).abs().median()))
        out[f"sigma_{suffix}"] = (1.4826 * mad).to_numpy()
        return out

    merged = base.merge(_stats(_history(run_id_a), "a"), on=keys, how="left")
    merged = merged.merge(_stats(_history(run_id_b), "b"), on=keys, how="left")

    sign = merged["unit"].apply(_direction_sign)
    delta_a = merged["value_a"] - merged["median_a"]
    merged["a_vs_history_pct"] = -sign * delta_a / merged["median_a"]
    merged["a_vs_history_z"] = (sign * delta_a / merged["sigma_a"]).where(
        merged["sigma_a"] > 0
    )
    merged["history_cv_a"] = (merged["sigma_a"] / 1.4826) / merged["median_a"]

    enough = merged["n_a"].fillna(0) >= min_history_points
    # A perfectly flat history has sigma 0, which makes the z-score undefined.
    # Any real deviation from such a history is meaningful, so fall back to a
    # relative check instead of silently reporting "within history".
    degenerate = merged["sigma_a"].isna() | (merged["sigma_a"] <= 0)
    outside = (merged["a_vs_history_z"].abs() >= 2.0).fillna(False)
    outside |= degenerate & (merged["a_vs_history_pct"].abs() > 1e-9).fillna(False)
    merged["trend_context"] = "unknown"
    merged.loc[enough & ~outside, "trend_context"] = "within_history"
    merged.loc[enough & outside, "trend_context"] = "outside_history"
    return merged


# Intel GPUs report a throttle reason for short stretches of almost every run,
# so a brief blip says nothing. Only a run that spent most of its time
# throttled is treated as machine-limited.
THROTTLE_SUSPECT_RATIO = 0.50
# A run whose GPU averaged below this fraction of the card's own max clock was
# not running at the speed its earlier runs did.
LOW_CLOCK_RATIO = 0.80


def classify_machine_state(health_row: pd.Series | None,
                           clock_baseline: float | None = None) -> str:
    """Label one run's machine state: stable / fluctuating / throttled / unknown."""
    if health_row is None or health_row.empty:
        return "unknown"

    # Averaged over the run's tests, not the worst single test, so a momentary
    # thermal excursion does not label the whole run.
    throttle = health_row.get("avg_throttle_ratio")
    if pd.notna(throttle) and float(throttle) >= THROTTLE_SUSPECT_RATIO:
        return "throttled"

    ratio = health_row.get("gpu_clock_ratio")
    if pd.notna(ratio) and float(ratio) < LOW_CLOCK_RATIO:
        return "throttled"

    clock = health_row.get("avg_gpu_clock_mhz")
    if (clock_baseline and pd.notna(clock)
            and clock_baseline > 0
            and float(clock) < clock_baseline * 0.95):
        return "fluctuating"

    if pd.isna(health_row.get("avg_gpu_clock_mhz")):
        return "unknown"
    return "stable"


def attribute_regression(verdict: str, machine_state: str) -> str:
    """Combine the perf verdict with machine state into a cause hint.

    Deliberately conservative: a disturbed machine never *erases* a
    regression, it only downgrades confidence that the code caused it.
    """
    if verdict != "regressed":
        return "n/a"
    if machine_state in {"throttled", "fluctuating"}:
        return "likely-machine"
    if machine_state == "stable":
        return "likely-code"
    return "inconclusive"


# Marketing names carry the model in one token: "Intel(R) Arc(TM) Pro B70
# Graphics (dGPU)" -> "B70". Anything that does not match keeps a trimmed
# form rather than an empty cell.
_DEVICE_MODEL_RE = re.compile(
    r"Arc\(TM\)\s+(?:Pro\s+)?([A-Za-z]?\d{2,4}[A-Za-z]?)\b")


def short_device_name(full_name: object) -> str:
    """Reduce a GPU marketing name to its model token."""
    if full_name is None or pd.isna(full_name):
        return ""
    text = str(full_name)
    match = _DEVICE_MODEL_RE.search(text)
    if match:
        return match.group(1)
    # No model token (e.g. "Intel(R) Arc(TM) Graphics (iGPU)"): drop the
    # bracketed suffixes and vendor boilerplate rather than show an empty cell.
    cleaned = re.sub(r"\([^)]*\)", " ", text)
    cleaned = re.sub(r"\b(?:Intel|Graphics|GPU)\b", " ", cleaned,
                     flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or text


# ---------------------------------------------------------------------------
# Fleet overview: one row per machine, newest run first
# ---------------------------------------------------------------------------

def build_points(db_path: Path,
                 machines: Sequence[str] | None = None, *,
                 run_kinds: Sequence[str] | None = DEFAULT_RUN_KINDS,
                 limit: int = 60) -> pd.DataFrame:
    """Selectable "current build" anchors for the dashboard, newest first.

    One row per (stamp, purpose): the purpose is what tells a hand-made build
    apart from the nightly one at a glance, and runs of the same purpose that
    started in the same minute across the fleet are the same build point.
    ``ts`` is the cutoff a caller passes back as ``as_of_ts``.
    """
    parts: list[str] = []
    params: list = []
    predicate, kind_args = _run_kind_predicate(
        run_kinds if _has_column(db_path, "runs", "run_kind") else None, "r")
    if predicate:
        parts.append(predicate)
        params.extend(kind_args)
    excl_predicate = _exclusion_predicate(db_path, "r")
    if excl_predicate:
        parts.append(excl_predicate)
    if machines:
        parts.append("r.machine IN ({})".format(",".join(["?"] * len(machines))))
        params.extend(machines)
    where = ("WHERE " + " AND ".join(parts)) if parts else ""

    with _read_only(db_path) as con:
        return con.execute(f"""
            WITH scoped AS (
                SELECT r.machine, r.ts, r.ov_version,
                       strftime(r.ts, '%Y%m%d_%H%M') AS stamp,
                       strftime(r.ts, '%Y-%m-%d')    AS run_date,
                       COALESCE(NULLIF(r.purpose, ''), '') AS purpose
                FROM runs r
                {where}
            )
            SELECT stamp, run_date, purpose,
                   max(ts)                     AS ts,
                   string_agg(machine, ', ')   AS machines,
                   any_value(ov_version)       AS ov_version
            FROM scoped
            GROUP BY stamp, run_date, purpose
            ORDER BY ts DESC
            LIMIT ?
        """, [*params, int(limit)]).fetchdf()


def machines_overview(db_path: Path,
                      machines: Sequence[str] | None = None, *,
                      run_kinds: Sequence[str] | None = DEFAULT_RUN_KINDS,
                      history_runs: int = 10,
                      expected_window: int = 30,
                      as_of_ts=None) -> pd.DataFrame:
    """Latest run per machine with its health counters and perf delta.

    ``latest_failed``, ``last_success_stamp`` and ``last_fail_stamp`` all come
    from one ``is_fail`` definition, so the status icon and the two stamps
    cannot disagree. Both edge runs are returned in full (purpose, OV version,
    case counts, duration), not just dated.

    The perf delta is a geomean over latency-unit series only: mixing ms with
    FPS in one geomean would make the direction meaningless. It is further
    restricted to series measured in every scoped run of that machine, so a
    run that skipped a model does not masquerade as a performance change.

    ``as_of_ts`` redefines "latest": runs newer than that instant are dropped
    before ranking, and ``age_hours`` is measured from it rather than from
    now, so a historical view does not report the whole fleet as stale.
    """
    def _filters(alias: str) -> tuple[str, list]:
        parts: list[str] = []
        args: list = []
        predicate, kind_args = _run_kind_predicate(
            run_kinds if _has_column(db_path, "runs", "run_kind") else None, alias)
        if predicate:
            parts.append(predicate)
            args.extend(kind_args)
        excl_predicate = _exclusion_predicate(db_path, alias)
        if excl_predicate:
            parts.append(excl_predicate)
        if machines:
            parts.append("{}.machine IN ({})".format(
                alias, ",".join(["?"] * len(machines))))
            args.extend(machines)
        if as_of_ts is not None:
            parts.append(f"{alias}.ts <= ?")
            args.append(as_of_ts)
        return (" AND ".join(parts), args)

    filter_sql, params = _filters("r")
    where = ("WHERE " + filter_sql) if filter_sql else ""

    tables = _tables_for_db(db_path)
    if "analysis_results" in tables:
        analysis_cols = """,
                ar.overall_status,
                ar.functional_fail_count AS functional_issue_count,
                ar.regressed_count,
                ar.compared_count"""
        analysis_join = "LEFT JOIN analysis_results ar ON ar.run_id = l.run_id"
    else:
        analysis_cols = """,
                CAST(NULL AS TEXT)    AS overall_status,
                CAST(NULL AS INTEGER) AS functional_issue_count,
                CAST(NULL AS INTEGER) AS regressed_count,
                CAST(NULL AS INTEGER) AS compared_count"""
        analysis_join = ""

    if "functional_issues" in tables:
        issue_col = """,
                (SELECT count(*) FROM functional_issues fi
                  WHERE fi.run_id = l.run_id) AS failing_tests"""
    else:
        issue_col = ", CAST(NULL AS INTEGER) AS failing_tests"

    # summary.json states how many cases each test should have produced;
    # older DBs predate the column and rely on the historical estimate alone.
    recorded_expr = ("COALESCE(k.expected_cases, 0)"
                     if _has_column(db_path, "runs", "expected_cases") else "0")

    with _read_only(db_path) as con:
        latest = con.execute(f"""
            WITH ranked AS (
                SELECT r.*,
                       ROW_NUMBER() OVER (PARTITION BY r.machine
                                          ORDER BY r.ts DESC) AS rn
                FROM runs r
                {where}
            ),
            counted AS (
                SELECT k.*,
                       -- Token family only: success_cases is weighed against
                       -- recorded_cases (expected_cases) below, and also
                       -- feeds the "what a full run looks like" expectation.
                       {success_series_scalar_sql('k.run_id')} AS success_cases,
                       {recorded_expr} AS recorded_cases
                FROM ranked k
            ),
            -- What a full run on this machine looks like: the largest case
            -- count it has either declared or actually produced recently.
            expected AS (
                SELECT machine,
                       max(GREATEST(recorded_cases,
                                    success_cases + COALESCE(skipped_cases, 0)))
                           AS machine_expected_cases
                FROM counted WHERE rn <= ? GROUP BY machine
            ),
            -- One definition of failure for the status icon and both stamps,
            -- so they can never tell different stories. A run that executed
            -- nothing (pytest aborted during collection) reports zero of
            -- everything, and a run that produced fewer cases than a full run
            -- on this machine is incomplete rather than clean.
            scored AS (
                SELECT c.*, e.machine_expected_cases,
                       (COALESCE(c.failed_tests, 0)
                          + COALESCE(c.error_tests, 0) > 0
                        OR COALESCE(c.total_tests, -1) = 0
                        OR c.success_cases + COALESCE(c.skipped_cases, 0)
                           < e.machine_expected_cases) AS is_fail
                FROM counted c JOIN expected e USING (machine)
            ),
            l AS (SELECT * FROM scored WHERE rn = 1),
            -- Newest clean and newest failed run per machine, kept whole so
            -- the overview can describe each of them, not just date them.
            edge AS (
                SELECT s.*,
                       ROW_NUMBER() OVER (PARTITION BY s.machine, s.is_fail
                                          ORDER BY s.ts DESC) AS edge_rn
                FROM scored s
            ),
            last_ok  AS (SELECT * FROM edge WHERE NOT is_fail AND edge_rn = 1),
            last_bad AS (SELECT * FROM edge WHERE     is_fail AND edge_rn = 1)
            SELECT l.machine, l.run_id, l.ts,
                   strftime(l.ts, '%Y%m%d_%H%M') AS stamp,
                   l.ww, l.ov_version, l.purpose, l.report_file,
                   l.total_tests, l.passed_tests, l.failed_tests,
                   l.error_tests, l.skipped_tests, l.skipped_cases,
                   l.success_cases,
                   l.machine_expected_cases AS expected_cases,
                   l.is_fail AS latest_failed,
                   l.duration_sec,
                   (SELECT sd.device FROM system_devices sd
                     WHERE sd.run_id = l.run_id
                     ORDER BY sd.device_index LIMIT 1) AS gpu_name,
                   strftime(ok.ts, '%Y%m%d_%H%M') AS last_success_stamp,
                   ok.build_url        AS last_success_build_url,
                   ok.purpose          AS last_success_purpose,
                   ok.ov_version       AS last_success_ov_version,
                   ok.skipped_cases    AS last_success_skipped_cases,
                   ok.success_cases    AS last_success_success_cases,
                   ok.duration_sec     AS last_success_duration_sec,
                   strftime(bad.ts, '%Y%m%d_%H%M') AS last_fail_stamp,
                   bad.build_url       AS last_fail_build_url,
                   bad.purpose         AS last_fail_purpose,
                   bad.ov_version      AS last_fail_ov_version,
                   bad.skipped_cases   AS last_fail_skipped_cases,
                   bad.success_cases   AS last_fail_success_cases,
                   bad.duration_sec    AS last_fail_duration_sec
                   {analysis_cols}
                   {issue_col}
            FROM l
            LEFT JOIN last_ok  ok  ON ok.machine  = l.machine
            LEFT JOIN last_bad bad ON bad.machine = l.machine
            {analysis_join}
            ORDER BY l.machine
        """, [*params, int(expected_window)]).fetchdf()

        geo = con.execute(f"""            WITH ranked AS (
                SELECT r.machine, r.run_id,
                       ROW_NUMBER() OVER (PARTITION BY r.machine
                                          ORDER BY r.ts DESC) AS rn
                FROM runs r
                {where}
            ),
            scoped AS (SELECT * FROM ranked WHERE rn <= ?),
            vals AS (
                SELECT s.machine, s.rn, f.model, f.precision,
                       f.in_token, f.out_token, f.exec_mode, f.value
                FROM scoped s
                JOIN perf_flat f ON f.run_id = s.run_id
                WHERE f.value > 0 AND f.unit IN ('ms', 's')
            ),
            per_run AS (
                SELECT machine, count(DISTINCT rn) AS runs FROM vals
                GROUP BY machine
            ),
            common AS (
                SELECT v.machine, v.model, v.precision, v.in_token,
                       v.out_token, v.exec_mode
                FROM vals v
                JOIN per_run p USING (machine)
                GROUP BY v.machine, v.model, v.precision, v.in_token,
                         v.out_token, v.exec_mode, p.runs
                HAVING count(DISTINCT v.rn) = any_value(p.runs)
            ),
            geo AS (
                SELECT v.machine, v.rn, exp(avg(ln(v.value))) AS geomean
                FROM vals v
                JOIN common c USING (machine, model, precision,
                                     in_token, out_token, exec_mode)
                GROUP BY v.machine, v.rn
            )
            SELECT machine,
                   any_value(geomean) FILTER (WHERE rn = 1)  AS latest_geomean,
                   median(geomean)    FILTER (WHERE rn > 1)  AS history_geomean,
                   count(*)           FILTER (WHERE rn > 1)  AS history_runs
            FROM geo
            GROUP BY machine
        """, [*params, int(history_runs) + 1]).fetchdf()

    if latest.empty:
        return latest

    out = latest.merge(geo, on="machine", how="left")
    # Latency is lower-is-better, so a rise is a worsening.
    out["perf_pct"] = ((out["latest_geomean"] - out["history_geomean"])
                       / out["history_geomean"])
    reference = (pd.Timestamp(as_of_ts) if as_of_ts is not None
                 else pd.Timestamp.now())
    out["age_hours"] = ((reference - pd.to_datetime(out["ts"]))
                        .dt.total_seconds() / 3600.0)
    return out.sort_values("machine").reset_index(drop=True)


def failing_models_overview(db_path: Path,
                            machines: Sequence[str] | None = None, *,
                            run_kinds: Sequence[str] | None = DEFAULT_RUN_KINDS,
                            history_runs: int = 10,
                            as_of_ts=None) -> pd.DataFrame:
    """Models failing in each machine's newest run, with their history.

    ``first_seen`` is the oldest run in the window where the model already
    failed, so a regression introduced by the newest build is told apart from
    one that has been failing for days. ``model_cache_changed`` compares the
    newest run's model cache with the one in use when the model last passed —
    a cache swap is the other thing that can turn a passing model red.

    ``as_of_ts`` treats the newest run at or before that instant as the
    latest one.
    """
    if "functional_issues" not in _tables_for_db(db_path):
        return pd.DataFrame()

    parts: list[str] = []
    params: list = []
    predicate, kind_args = _run_kind_predicate(
        run_kinds if _has_column(db_path, "runs", "run_kind") else None, "r")
    if predicate:
        parts.append(predicate)
        params.extend(kind_args)
    excl_predicate = _exclusion_predicate(db_path, "r")
    if excl_predicate:
        parts.append(excl_predicate)
    if machines:
        parts.append("r.machine IN ({})".format(",".join(["?"] * len(machines))))
        params.extend(machines)
    if as_of_ts is not None:
        parts.append("r.ts <= ?")
        params.append(as_of_ts)
    where = ("WHERE " + " AND ".join(parts)) if parts else ""

    cache_col = ("r.model_cache"
                 if _has_column(db_path, "runs", "model_cache")
                 else "CAST(NULL AS TEXT)")

    with _read_only(db_path) as con:
        return con.execute(f"""
            WITH ranked AS (
                SELECT r.run_id, r.machine, r.ts,
                       {cache_col} AS model_cache,
                       ROW_NUMBER() OVER (PARTITION BY r.machine
                                          ORDER BY r.ts DESC) AS rn
                FROM runs r
                {where}
            ),
            scoped AS (SELECT * FROM ranked WHERE rn <= ?),
            per_machine AS (
                SELECT machine, count(*) AS window_runs,
                       any_value(model_cache) FILTER (WHERE rn = 1)
                           AS model_cache
                FROM scoped GROUP BY machine
            ),
            -- Absence from functional_issues is not proof a model passed: a
            -- partial run simply never ran it. Perf rows are.
            passed AS (
                SELECT DISTINCT s.machine, s.rn, s.ts, s.model_cache, p.model
                FROM scoped s JOIN perf p ON p.run_id = s.run_id
            ),
            last_pass AS (
                SELECT machine, model,
                       arg_min(model_cache, rn) AS model_cache,
                       strftime(arg_min(ts, rn), '%Y%m%d_%H%M') AS stamp
                FROM passed GROUP BY machine, model
            ),
            issues AS (
                SELECT s.machine, s.rn,
                       strftime(s.ts, '%Y%m%d_%H%M') AS stamp,
                       COALESCE(fi.model, fi.nodeid) AS model,
                       fi.precision, fi.outcome
                FROM scoped s
                JOIN functional_issues fi ON fi.run_id = s.run_id
            )
            SELECT i.machine, i.model,
                   any_value(i.precision) AS precision,
                   any_value(i.outcome)   AS outcome,
                   bool_or(i.rn > 1)      AS failed_before,
                   count(DISTINCT i.rn)   AS failed_runs,
                   any_value(m.window_runs) AS window_runs,
                   min(i.stamp)           AS first_seen,
                   any_value(m.model_cache) AS model_cache,
                   any_value(lp.model_cache) AS last_pass_model_cache,
                   any_value(lp.stamp)       AS last_pass_stamp,
                   any_value(lp.model_cache IS NOT NULL
                             AND lp.model_cache IS DISTINCT FROM
                                 m.model_cache) AS model_cache_changed
            FROM issues i
            JOIN per_machine m USING (machine)
            LEFT JOIN last_pass lp USING (machine, model)
            GROUP BY i.machine, i.model
            HAVING bool_or(i.rn = 1)
            ORDER BY i.machine, i.model
        """, [*params, int(history_runs)]).fetchdf()


# ---------------------------------------------------------------------------
# Environment drift: rig details that changed between builds
# ---------------------------------------------------------------------------

# Fields that describe the rig rather than the code under test. A change here
# can explain a perf shift on its own, so the viewer surfaces the transition
# instead of the value.
ENV_FIELDS: tuple[tuple[str, str], ...] = (
    ("gpu_driver_version", "GPU driver"),
    ("gpu_shared_memory_mb", "GPU shared memory (MB)"),
    ("gpu_dedicated_memory_mb", "GPU dedicated memory (MB)"),
    ("host_memory_size_gb", "Host memory (GB)"),
    ("host_memory_speed_mhz", "Host memory speed (MHz)"),
    ("model_cache", "Model cache"),
)


def _env_text(value: object) -> str:
    if value is None or pd.isna(value):
        return "—"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def environment_changes(db_path: Path,
                        machines: Sequence[str] | None = None, *,
                        run_kinds: Sequence[str] | None = DEFAULT_RUN_KINDS,
                        history_runs: int = 10,
                        as_of_ts=None) -> pd.DataFrame:
    """Rig fields whose value changed inside each machine's recent window.

    Only transitions are returned, newest first: a machine that ran on an
    unchanged rig for the whole window contributes no rows, so the caller can
    show a note only when something actually moved. ``as_of_ts`` ends the
    window at that instant instead of at the newest run.
    """
    fields = [(column, label) for column, label in ENV_FIELDS
              if _has_column(db_path, "runs", column)]
    if not fields:
        return pd.DataFrame()

    parts: list[str] = []
    params: list = []
    predicate, kind_args = _run_kind_predicate(
        run_kinds if _has_column(db_path, "runs", "run_kind") else None, "r")
    if predicate:
        parts.append(predicate)
        params.extend(kind_args)
    excl_predicate = _exclusion_predicate(db_path, "r")
    if excl_predicate:
        parts.append(excl_predicate)
    if machines:
        parts.append("r.machine IN ({})".format(",".join(["?"] * len(machines))))
        params.extend(machines)
    if as_of_ts is not None:
        parts.append("r.ts <= ?")
        params.append(as_of_ts)
    where = ("WHERE " + " AND ".join(parts)) if parts else ""

    columns = ", ".join(f"r.{column}" for column, _ in fields)
    with _read_only(db_path) as con:
        frame = con.execute(f"""
            WITH ranked AS (
                SELECT r.machine, r.ts, r.ov_version, {columns},
                       strftime(r.ts, '%Y%m%d_%H%M') AS stamp,
                       ROW_NUMBER() OVER (PARTITION BY r.machine
                                          ORDER BY r.ts DESC) AS rn
                FROM runs r
                {where}
            )
            SELECT * FROM ranked WHERE rn <= ? ORDER BY machine, ts
        """, [*params, int(history_runs)]).fetchdf()

    if frame.empty:
        return pd.DataFrame()

    rows: list[dict] = []
    for machine, group in frame.groupby("machine", sort=False):
        group = group.sort_values("ts")
        for column, label in fields:
            values = group[column].tolist()
            for i in range(1, len(values)):
                before, after = values[i - 1], values[i]
                if _env_text(before) == _env_text(after):
                    continue
                rows.append({
                    "machine": machine,
                    "field": label,
                    "previous": _env_text(before),
                    "current": _env_text(after),
                    "stamp": group["stamp"].iloc[i],
                    "ov_version": group["ov_version"].iloc[i],
                    "ts": group["ts"].iloc[i],
                })

    if not rows:
        return pd.DataFrame()
    return (pd.DataFrame(rows)
            .sort_values(["machine", "ts"], ascending=[True, False])
            .reset_index(drop=True))
