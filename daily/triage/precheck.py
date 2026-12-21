"""Decide whether a finished daily run has a new performance/accuracy issue.

Runs on the report host right after the worker ingested the run. It reads the
central ``daily_results`` MCP server (never the DuckDB file) and the run's
``summary.json``, and writes ``triage_input.json`` for the Copilot agent.

The check is deterministic and cheap so the agent only starts when there is
something new to investigate:

- performance: the run's stored ``regressed`` verdicts, plus the official
  day-window trend (median/MAD) for slower creep, both screened with the same
  thresholds as the fleet review (worsening >= 5 % and robust Z >= 3);
- accuracy: output-quality rows with a ``warning`` status;
- functional: failed/errored tests of the run, reduced to a failure signature
  from the run's raw log (see ``failure.py``). Failures that share one
  signature across models are one issue (``functional|*|sig:<key>``); each
  functional issue carries its own last-pass/first-fail endpoints, recent
  pass/fail history and environment changes (GenAI, driver) so the agent can
  tell a deterministic OpenVINO regression from flakiness or infra.

Performance issues also carry the series' run-to-run noise (``noise``) so the
agent can refuse to bisect a step that the bisect cannot resolve, and every
issue's endpoints carry the environment changes between them (GenAI,
tokenizers, driver, model conversion, device): a nightly boundary is a bundle,
not an OpenVINO commit.

Findings are grouped per ``kind|model|precision`` and tracked in the ledger
(``ledger.py``): a new issue is ``pending`` until the finalize stage records
the agent's outcome, so an interrupted or unselected issue is offered again.

The output carries ``schema_version``; bump it on incompatible changes, because
the daily-triage agent and ``daily_bisect.py --triage-input`` read it.

Exit codes: 0 = nothing new, 10 = new issue(s) written, 2 = cannot judge.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import statistics
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.mcp_client import McpError, McpHttpClient

from triage import ledger
from triage.failure import FailureSignature, signature_for

log = logging.getLogger("triage.precheck")

DEFAULT_MCP_URL = "http://dg2fizz.ikor.intel.com:8090/mcp"
EXIT_NOTHING_NEW = 0
EXIT_CANNOT_JUDGE = 2
EXIT_NEW_ISSUES = 10
_SHA_RE = re.compile(r"-([0-9a-f]{7,40})$")
RUN_WIDE_MIN_FAILED = 5
RUN_WIDE_RATIO = 0.5
HISTORY_RUNS = 10
NOISE_RUNS = 15
SCHEMA_VERSION = 1
ENV_FIELDS = ("ov_version", "genai_version", "genai_commit", "tok_commit",
              "gpu_driver_version", "model_cache", "device")


@dataclass(frozen=True)
class Thresholds:
    min_worsening: float = 0.05
    min_z: float = 3.0


@dataclass
class Issue:
    kind: str
    model: str
    precision: str
    evidence: list[dict[str, Any]] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.kind}|{self.model}|{self.precision}"

    def as_dict(self) -> dict[str, Any]:
        return {"key": self.key, "kind": self.kind, "model": self.model,
                "precision": self.precision, **self.details, "evidence": self.evidence}


def _q(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def sha_of(run: dict | None) -> str | None:
    """OpenVINO commit of a run: ``ov_sha``, else the version's trailing hash."""
    if not run:
        return None
    if run.get("ov_sha"):
        return str(run["ov_sha"])
    match = _SHA_RE.search(str(run.get("ov_version") or ""))
    return match.group(1) if match else None


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def perf_issues_from_verdicts(rows: list[dict], th: Thresholds) -> list[Issue]:
    """Stored ``regressed`` rows of this run that pass the screening thresholds."""
    grouped: dict[tuple[str, str], Issue] = {}
    for row in rows:
        if row.get("verdict") != "regressed":
            continue
        improvement = _finite(row.get("improvement_pct"))
        z = _finite(row.get("worsening_z"))
        if improvement is None or -improvement < th.min_worsening:
            continue
        if z is not None and z < th.min_z:
            continue
        key = (row["model"], row["precision"])
        issue = grouped.setdefault(key, Issue("performance", *key))
        issue.evidence.append({
            "source": "run_verdict",
            "in_token": row.get("in_token"), "out_token": row.get("out_token"),
            "exec_mode": row.get("exec_mode"), "unit": row.get("unit"),
            "current_value": row.get("current_value"),
            "baseline_value": row.get("baseline_value"),
            "baseline_run_id": row.get("baseline_run_id"),
            "worsening_pct": round(-improvement * 100, 2), "worsening_z": z,
        })
    return list(grouped.values())


def perf_issues_from_trend(rows: list[dict], th: Thresholds) -> list[Issue]:
    """Official day-window trend rows with sufficient history that pass the thresholds."""
    grouped: dict[tuple[str, str], Issue] = {}
    for row in rows:
        if row.get("status") != "ok":
            continue
        worsening = _finite(row.get("worsening_pct"))
        z = _finite(row.get("worsening_z"))
        if worsening is None or worsening < th.min_worsening or z is None or z < th.min_z:
            continue
        key = (row["model"], row["precision"])
        issue = grouped.setdefault(key, Issue("performance", *key))
        issue.evidence.append({
            "source": "trend",
            "in_token": row.get("in_token"), "out_token": row.get("out_token"),
            "exec_mode": row.get("exec_mode"), "unit": row.get("unit"),
            "recent_median": row.get("recent_median"),
            "baseline_median": row.get("baseline_median"),
            "recent_n": row.get("recent_n"), "baseline_n": row.get("baseline_n"),
            "worsening_pct": round(worsening * 100, 2), "worsening_z": z,
        })
    return list(grouped.values())


def accuracy_issues(summary: dict | None) -> list[Issue]:
    """Output-quality warnings stored in the run's ``summary.json``."""
    quality = ((summary or {}).get("analysis") or {}).get("output_quality") or {}
    grouped: dict[tuple[str, str], Issue] = {}
    for row in quality.get("rows") or []:
        if row.get("status") != "warning":
            continue
        key = (row.get("model", ""), row.get("precision", ""))
        issue = grouped.setdefault(key, Issue("accuracy", *key))
        issue.evidence.append({
            "source": "output_quality",
            "prompt": row.get("prompt"), "reasons": row.get("reasons"),
            "baseline_score": row.get("baseline_score"),
            "release_score": row.get("release_score"),
            "baseline_comparison": row.get("baseline_comparison"),
            "current_url": row.get("current_url"), "baseline_url": row.get("baseline_url"),
        })
    return list(grouped.values())


def is_run_wide(failed: int, total: int | None) -> bool:
    """Most of the run failed: build, driver or machine problem before any single model."""
    return failed >= RUN_WIDE_MIN_FAILED and failed >= RUN_WIDE_RATIO * max(total or 0, 1)


def functional_issues(rows: list[dict], raw_log: str | None = None,
                      total_tests: int | None = None) -> list[Issue]:
    """One issue per failure signature; a signature hit by several models is one issue."""
    by_sig: dict[str, tuple[FailureSignature, list[dict]]] = {}
    for row in rows:
        sig = signature_for(row.get("nodeid") or "", row.get("message") or "", raw_log)
        by_sig.setdefault(sig.key, (sig, []))[1].append(row)
    run_wide = is_run_wide(len(rows), total_tests)
    issues = []
    for sig, group in by_sig.values():
        series = sorted({(r.get("model") or "", r.get("precision") or "") for r in group})
        model, precision = series[0] if len(series) == 1 else ("*", f"sig:{sig.key}")
        issue = Issue("functional", model, precision, details={
            "signature": sig.as_dict(), "scope": "run_wide" if run_wide else (
                "multi_model" if len(series) > 1 else "single"),
            "affected": [{"model": m, "precision": p} for m, p in series]})
        for row in group:
            issue.evidence.append({
                "source": "functional_issues", "nodeid": row.get("nodeid"),
                "model": row.get("model"), "precision": row.get("precision"),
                "outcome": row.get("outcome"), "message": (row.get("message") or "")[:300],
            })
        issues.append(issue)
    return issues


def history_marks(rows: list[dict]) -> str:
    """Oldest-to-newest P/F string of the runs where the test ran (newest last)."""
    return "".join("F" if r.get("failed") else "P" for r in reversed(rows) if r.get("ran"))


def merge_issues(*groups: list[Issue]) -> list[Issue]:
    merged: dict[str, Issue] = {}
    for group in groups:
        for issue in group:
            if issue.key in merged:
                merged[issue.key].evidence.extend(issue.evidence)
            else:
                merged[issue.key] = issue
    return list(merged.values())


_RUN_COLUMNS = ("run_id, machine, ts, ov_version, ov_build, ov_sha, source_path, build_url, "
                "triggered_by, run_kind, is_partial, total_tests, failed_tests, error_tests, "
                "rawlog_path, genai_version, genai_commit, tok_commit, gpu_driver_version, "
                "model_cache, device, test_filter")


def fetch_run(client: McpHttpClient, machine: str, build_url: str | None,
              run_id: str | None) -> dict | None:
    if run_id:
        where = f"run_id = {_q(run_id)}"
    elif build_url:
        where = f"rtrim(build_url, '/') = {_q(build_url.rstrip('/'))}"
    else:
        where = f"machine = {_q(machine)} AND triggered_by = 'timer' AND run_kind = 'daily'"
    rows = client.run_sql(f"SELECT {_RUN_COLUMNS} FROM runs_with_flags WHERE {where} "
                          "ORDER BY ts DESC LIMIT 1")
    return rows[0] if rows else None


def fetch_run_by_id(client: McpHttpClient, run_id: str | None) -> dict | None:
    if not run_id:
        return None
    rows = client.run_sql(f"SELECT {_RUN_COLUMNS} FROM runs_with_flags WHERE run_id = {_q(run_id)}")
    return rows[0] if rows else None


def load_summary(path: str | None) -> tuple[dict | None, str | None]:
    if not path:
        return None, "run has no source_path"
    try:
        return json.loads(Path(path).read_text(encoding="utf-8")), None
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"summary unreadable: {exc}"


def read_raw_log(path: str | None) -> str | None:
    if not path:
        return None
    try:
        return Path(path).read_text(encoding="utf-8", errors="ignore")
    except OSError as exc:
        log.warning("raw log unreadable (%s); signatures use the stored message", exc)
        return None


def _ran_and_failed(nodeid: str, model: str, precision: str) -> str:
    return (f"EXISTS (SELECT 1 FROM perf p WHERE p.run_id = r.run_id AND p.model = {_q(model)} "
            f"AND p.precision = {_q(precision)}) AS has_perf, "
            f"EXISTS (SELECT 1 FROM functional_issues f WHERE f.run_id = r.run_id "
            f"AND f.nodeid = {_q(nodeid)}) AS failed")


def functional_context(client: McpHttpClient, run: dict, issue: Issue) -> dict[str, Any]:
    """Last-pass/first-fail endpoints, recent history and env changes for one test."""
    first = issue.evidence[0]
    nodeid, model, precision = first["nodeid"], first["model"] or "", first["precision"] or ""
    rows = client.run_sql(
        f"SELECT r.run_id, r.ts, r.ov_sha, {', '.join('r.' + f for f in ENV_FIELDS)}, "
        f"{_ran_and_failed(nodeid, model, precision)} FROM runs_with_flags r "
        f"WHERE r.machine = {_q(run['machine'])} AND r.triggered_by = 'timer' "
        "AND r.run_kind = 'daily' AND NOT r.excluded "
        f"AND r.ts <= {_q(run['ts'])} ORDER BY r.ts DESC LIMIT 60")
    for row in rows:
        row["ran"] = bool(row.get("has_perf") or row.get("failed"))
    last_pass = next((r for r in rows if r.get("has_perf") and not r.get("failed")), None)
    newer = rows[:rows.index(last_pass)] if last_pass else rows
    first_fail = next((r for r in reversed(newer) if r.get("failed")), None)
    env_changes = env_diff(last_pass, first_fail)
    others = client.run_sql(
        "SELECT DISTINCT r.machine FROM functional_issues f JOIN runs r USING (run_id) "
        f"WHERE f.nodeid = {_q(nodeid)} AND r.ov_version = {_q(run.get('ov_version'))} "
        f"AND r.machine <> {_q(run['machine'])}")
    return {
        "representative_nodeid": nodeid,
        "history": history_marks(rows[:HISTORY_RUNS]),
        "last_pass": _endpoint(last_pass), "first_fail": _endpoint(first_fail),
        "env_changes": env_changes,
        "other_machines_failing_same_build": sorted(r["machine"] for r in others),
    }


def env_diff(good: dict | None, bad: dict | None) -> dict[str, list[Any]]:
    """Fields of ``ENV_FIELDS`` that differ between two runs, as ``[good, bad]``."""
    if not good or not bad:
        return {}
    return {f: [good.get(f), bad.get(f)] for f in ENV_FIELDS if good.get(f) != bad.get(f)}


def robust_cv(values: list[float]) -> float | None:
    """1.4826 * MAD / median: run-to-run noise that ignores a few outliers."""
    clean = [v for v in values if v is not None and math.isfinite(v)]
    if len(clean) < 5:
        return None
    med = statistics.median(clean)
    if med == 0:
        return None
    mad = statistics.median(abs(v - med) for v in clean)
    return round(1.4826 * mad / abs(med), 4)


def perf_noise(client: McpHttpClient, run: dict, issue: Issue,
               before_ts: str | None = None) -> dict[str, Any] | None:
    """Noise of the issue's worst series over earlier timer runs on this machine."""
    worst = max(issue.evidence, key=lambda e: e.get("worsening_pct") or 0, default=None)
    if not worst or not worst.get("exec_mode"):
        return None
    conds = [f"p.model = {_q(issue.model)}", f"p.precision = {_q(issue.precision)}",
             f"p.exec_mode = {_q(worst['exec_mode'])}"]
    for col in ("in_token", "out_token"):
        if worst.get(col) is not None:
            conds.append(f"p.{col} = {int(worst[col])}")
    rows = client.run_sql(
        "SELECT r.run_id, median(p.value) AS value FROM perf p JOIN runs_with_flags r USING (run_id) "
        f"WHERE r.machine = {_q(run['machine'])} AND r.triggered_by = 'timer' "
        "AND r.run_kind = 'daily' AND NOT r.excluded "
        f"AND r.ts < {_q(before_ts or run['ts'])} AND {' AND '.join(conds)} "
        f"GROUP BY r.run_id, r.ts ORDER BY r.ts DESC LIMIT {NOISE_RUNS}")
    values = [_finite(r.get("value")) for r in rows]
    return {"series": {k: worst.get(k) for k in ("exec_mode", "in_token", "out_token", "unit")},
            "worsening_pct": worst.get("worsening_pct"), "runs": len(rows),
            "cv": robust_cv([v for v in values if v is not None])}


def _endpoint(row: dict | None) -> dict | None:
    if not row:
        return None
    return {"run_id": row["run_id"], "ts": row.get("ts"), "commit": sha_of(row),
            "ov_version": row.get("ov_version")}


def collect(client: McpHttpClient, args: argparse.Namespace, th: Thresholds) -> dict:
    run = fetch_run(client, args.machine, args.build_url, args.run_id)
    if not run:
        raise LookupError("run not found in daily_results (ingest not finished?)")
    rid = _q(run["run_id"])
    analysis = client.run_sql(
        "SELECT overall_status, baseline_run_id, last_known_good_run_id, compared_count, "
        f"regressed_count, functional_fail_count FROM analysis_results WHERE run_id = {rid}")
    analysis_row = analysis[0] if analysis else {}
    comparisons = client.run_sql(
        "SELECT model, precision, in_token, out_token, exec_mode, unit, current_value, "
        "baseline_value, baseline_run_id, improvement_pct, verdict, worsening_z "
        f"FROM analysis_comparisons WHERE run_id = {rid} AND verdict = 'regressed'")
    failures = client.run_sql(
        f"SELECT nodeid, outcome, message, model, precision FROM functional_issues WHERE run_id = {rid}")
    trend = client.call_json_tool("daily_results_trend_regressions",
                                  {"machine": run["machine"], "recent_days": args.recent_days,
                                   "baseline_days": args.baseline_days})
    summary, summary_error = load_summary(run.get("source_path"))

    good_id = analysis_row.get("last_known_good_run_id") or analysis_row.get("baseline_run_id")
    good = fetch_run_by_id(client, good_id)
    previous = client.run_sql(
        f"SELECT {_RUN_COLUMNS} FROM runs_with_flags WHERE machine = {_q(run['machine'])} "
        f"AND triggered_by = 'timer' AND run_kind = 'daily' AND ts < {_q(run['ts'])} "
        "ORDER BY ts DESC LIMIT 1")
    # Trend findings compare against the baseline window, so their good endpoint
    # is the last timer run before the recent window started.
    trend_good = client.run_sql(
        f"SELECT {_RUN_COLUMNS} FROM runs_with_flags WHERE machine = {_q(run['machine'])} "
        f"AND triggered_by = 'timer' AND run_kind = 'daily' AND NOT excluded "
        f"AND ts < CAST({_q(run['ts'])} AS TIMESTAMP) - INTERVAL {int(args.recent_days)} DAY "
        "ORDER BY ts DESC LIMIT 1")

    func = functional_issues(failures, read_raw_log(run.get("rawlog_path")),
                             run.get("total_tests"))
    for issue in func:
        issue.details.update(functional_context(client, run, issue))
    issues = merge_issues(
        func,
        accuracy_issues(summary),
        perf_issues_from_verdicts(comparisons, th),
        perf_issues_from_trend(trend if isinstance(trend, list) else [], th),
    )
    trend_good_row = trend_good[0] if trend_good else None
    for issue in issues:
        if issue.kind == "performance":
            issue.details["noise"] = perf_noise(
                client, run, issue, (trend_good_row or good or {}).get("ts"))
    return {
        "run": run,
        "analysis": analysis_row,
        "endpoints": {
            "bad_commit": sha_of(run), "bad_run_id": run["run_id"],
            "bad_ov_version": run.get("ov_version"),
            "good_commit": sha_of(good), "good_run_id": good_id,
            "good_ov_version": (good or {}).get("ov_version"),
            "previous_commit": sha_of(previous[0] if previous else None),
            "previous_run_id": previous[0]["run_id"] if previous else None,
            "trend_good_commit": sha_of(trend_good[0] if trend_good else None),
            "trend_good_run_id": trend_good[0]["run_id"] if trend_good else None,
            "trend_good_ov_version": trend_good[0].get("ov_version") if trend_good else None,
            "env_changes": env_diff(good, run),
            "trend_env_changes": env_diff(trend_good_row, run),
        },
        "summary_error": summary_error,
        "issues": issues,
    }


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--machine", required=True)
    p.add_argument("--build-url", help="Jenkins worker BUILD_URL that produced the run")
    p.add_argument("--run-id", help="Explicit run_id (overrides --build-url)")
    p.add_argument("--mcp-url", default=DEFAULT_MCP_URL)
    p.add_argument("--ledger", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="triage_input.json to write")
    p.add_argument("--ledger-ttl-days", type=float, default=14.0)
    p.add_argument("--recent-days", type=int, default=7)
    p.add_argument("--baseline-days", type=int, default=21)
    p.add_argument("--min-worsening-pct", type=float, default=5.0)
    p.add_argument("--min-z", type=float, default=3.0)
    p.add_argument("--inference-precision", default="fp16",
                   help="LLM runtime precision the worker used (not stored in the DB)")
    p.add_argument("--allow-non-timer", action="store_true",
                   help="Also judge manual/PR runs (normally skipped)")
    p.add_argument("--dry-run", action="store_true", help="Do not update the ledger")
    p.add_argument("--max-new", type=int, default=0,
                   help="Offer at most this many issues (0 = all); the rest stay for later runs")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[triage] %(message)s")
    args = _parse_args(argv)
    th = Thresholds(args.min_worsening_pct / 100.0, args.min_z)
    try:
        with McpHttpClient(args.mcp_url, timeout=60.0) as client:
            data = collect(client, args, th)
    except (McpError, LookupError) as exc:
        log.error("cannot judge: %s", exc)
        return EXIT_CANNOT_JUDGE

    run = data["run"]
    if run.get("triggered_by") != "timer" and not args.allow_non_timer:
        log.info("run %s was triggered by %s; triage only follows timer runs",
                 run["run_id"], run.get("triggered_by"))
        return EXIT_NOTHING_NEW

    now = datetime.now(UTC)
    entries = ledger.load(args.ledger)
    by_key = {i.key: i for i in data["issues"]}
    state = ledger.classify(by_key, entries, now, args.ledger_ttl_days)
    offered = state["new"] + state["retry"]
    if args.max_new > 0:
        offered = offered[:args.max_new]
    recovered = [] if run.get("is_partial") else ledger.prune(
        entries, set(by_key), now, args.ledger_ttl_days)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": now.isoformat(),
        "thresholds": {"min_worsening_pct": args.min_worsening_pct, "min_z": args.min_z},
        "run": run, "analysis": data["analysis"], "endpoints": data["endpoints"],
        "workload": {"device": run.get("device"), "model_date": run.get("model_cache"),
                     "inference_precision": args.inference_precision,
                     "test_filter": run.get("test_filter")},
        "summary_error": data["summary_error"],
        "new_issues": [by_key[k].as_dict() for k in offered],
        "retried": [k for k in offered if k in state["retry"]],
        "already_triaged": state["triaged"],
        "retry_exhausted": state["exhausted"],
        "recovered": recovered,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    log.info("run %s (%s): %d offered (%d retried), %d triaged, %d exhausted, %d recovered -> %s",
             run["run_id"], run.get("ov_version"), len(offered), len(payload["retried"]),
             len(state["triaged"]), len(state["exhausted"]), len(recovered), args.out)
    for key in offered:
        log.info("  offered: %s (%d evidence row(s))", key, len(by_key[key].evidence))
    if data["summary_error"]:
        log.warning("accuracy check incomplete: %s", data["summary_error"])
    if not args.dry_run:
        ledger.mark_pending(entries, offered, run, now)
        ledger.save(args.ledger, entries)
    return EXIT_NEW_ISSUES if offered else EXIT_NOTHING_NEW

if __name__ == "__main__":
    sys.exit(main())
