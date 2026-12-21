"""Finalize one triage: record the outcome, update the ledger, and notify.

Runs on the report host as the last stage of the ``daily triage agent`` job,
outside the LLM, so the outcome is recorded and announced even when the agent
crashed or hit the deadline.

Inputs:
- ``triage_input.json`` from ``precheck.py`` (may be missing when it could not judge);
- ``triage_outcome.json`` written by the daily-triage agent, or the stub the
  Jenkins job writes when the agent left none (outcome ``incomplete``).

Effects:
- ledger: the chosen, rejected and known issue keys become ``triaged``; every
  other offered key stays ``pending`` and is offered again (see ``ledger.py``);
- appends one JSON line per triage to ``--outcomes-log`` so the precheck and
  agent precision can be measured before enabling more automation;
- posts a short Teams card when a human should look (anything except
  ``no-action`` and ``noise``). TLS is always verified.

Exit code is 0 unless the inputs are unusable; a failed notification only warns.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import ssl
import sys
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from triage import ledger

log = logging.getLogger("triage.finalize")

OUTCOME_SCHEMA_VERSION = 1
OUTCOMES = ("no-action", "noise", "known-issue", "not-reproducible", "range-found",
            "guilty-found", "fix-pr-opened", "incomplete", "cannot-judge")
QUIET_OUTCOMES = {"no-action", "noise"}


def load_json(path: Path | None) -> dict[str, Any] | None:
    if not path or not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("unreadable %s: %s", path, exc)
        return None
    return data if isinstance(data, dict) else None


def normalize_outcome(raw: dict[str, Any] | None, offered: list[str]) -> dict[str, Any]:
    """Validate the agent's outcome; anything unusable becomes ``incomplete``."""
    if not raw or raw.get("schema_version") != OUTCOME_SCHEMA_VERSION \
            or raw.get("outcome") not in OUTCOMES:
        return {"outcome": "incomplete", "summary": "agent left no valid triage_outcome.json",
                "issue_key": None, "rejected": [], "known": []}
    out = dict(raw)
    if out.get("issue_key") not in offered:
        out["issue_key"] = None
    out["rejected"] = [r for r in out.get("rejected") or []
                       if isinstance(r, dict) and r.get("key") in offered]
    out["known"] = [r for r in out.get("known") or []
                    if isinstance(r, dict) and r.get("key") in offered]
    return out


def triaged_keys(outcome: dict[str, Any]) -> dict[str, str]:
    """Issue keys the agent finished, with the outcome to store for each."""
    done: dict[str, str] = {}
    if outcome.get("issue_key") and outcome["outcome"] not in ("incomplete", "cannot-judge"):
        done[outcome["issue_key"]] = outcome["outcome"]
    for row in outcome.get("rejected", []):
        done[row["key"]] = "noise"
    for row in outcome.get("known", []):
        done[row["key"]] = "known-issue"
    return done


def outcome_row(inp: dict[str, Any] | None, outcome: dict[str, Any], args: argparse.Namespace,
                now: datetime) -> dict[str, Any]:
    run = (inp or {}).get("run") or {}
    return {
        "ts": now.isoformat(), "machine": args.machine, "run_id": run.get("run_id"),
        "ov_version": run.get("ov_version"), "mode": args.mode,
        "precheck_status": args.precheck_status,
        "offered": [i["key"] for i in (inp or {}).get("new_issues", [])],
        "outcome": outcome["outcome"], "issue_key": outcome.get("issue_key"),
        "guilty_commit": outcome.get("guilty_commit"), "pr_url": outcome.get("pr_url"),
        "rejected": [r["key"] for r in outcome.get("rejected", [])],
        "known": [r["key"] for r in outcome.get("known", [])],
        "duration_s": outcome.get("duration_s"), "build_url": args.build_url,
    }


def card(row: dict[str, Any], summary: str, report_url: str | None) -> dict[str, Any]:
    facts = [("Machine", row["machine"]), ("Run", f"{row['run_id']} ({row['ov_version']})"),
             ("Mode", row["mode"]), ("Issue", row.get("issue_key") or "-"),
             ("Guilty", row.get("guilty_commit") or "-")]
    actions = [{"type": "Action.OpenUrl", "title": "Open build", "url": row["build_url"]}] \
        if row.get("build_url") else []
    if report_url:
        actions.append({"type": "Action.OpenUrl", "title": "Triage report", "url": report_url})
    if row.get("pr_url"):
        actions.append({"type": "Action.OpenUrl", "title": "Draft PR", "url": row["pr_url"]})
    # Same body shape as scripts/send_teams.py, so the same webhook accepts it.
    return {
        "type": "AdaptiveCard", "version": "1.4",
        "$schema": "http://adaptivecards.io/schemas/adaptive-card.json",
        "body": [
            {"type": "TextBlock", "weight": "Bolder", "size": "Medium", "wrap": True,
             "text": f"LLM daily triage: {row['outcome']}"},
            {"type": "TextBlock", "wrap": True, "text": summary[:400] or "-"},
            {"type": "FactSet", "facts": [{"title": k, "value": str(v)} for k, v in facts]},
        ],
        "actions": actions,
    }


def post(webhook: str, payload: dict[str, Any]) -> bool:
    req = urllib.request.Request(webhook, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30, context=ssl.create_default_context()) as resp:
            log.info("Teams notification sent (HTTP %s)", resp.status)
            return True
    except OSError as exc:
        # The exception text can contain the webhook URL; report its type only.
        log.warning("Teams notification failed: %s", type(exc).__name__)
        return False


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--machine", required=True)
    p.add_argument("--input", type=Path, help="triage_input.json from precheck")
    p.add_argument("--outcome", type=Path, help="triage_outcome.json from the agent stage")
    p.add_argument("--precheck-status", type=int, required=True)
    p.add_argument("--mode", default="report")
    p.add_argument("--ledger", type=Path, help="Ledger to update (omit for replays)")
    p.add_argument("--ledger-ttl-days", type=float, default=14.0)
    p.add_argument("--outcomes-log", type=Path, help="JSONL file to append the outcome to")
    p.add_argument("--build-url")
    p.add_argument("--report-url")
    p.add_argument("--webhook-env", default="TRIAGE_TEAMS_WEBHOOK",
                   help="Environment variable holding the Teams webhook (unset = no notification)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[triage] %(message)s")
    args = _parse_args(argv)
    now = datetime.now(UTC)
    inp = load_json(args.input)
    offered = [i["key"] for i in (inp or {}).get("new_issues", [])]
    if args.precheck_status == 0:
        outcome = {"outcome": "no-action", "summary": "precheck found no new issue",
                   "issue_key": None, "rejected": [], "known": []}
    elif args.precheck_status != 10:
        outcome = {"outcome": "cannot-judge", "summary": f"precheck exited {args.precheck_status}",
                   "issue_key": None, "rejected": [], "known": []}
    else:
        outcome = normalize_outcome(load_json(args.outcome), offered)
    row = outcome_row(inp, outcome, args, now)
    log.info("outcome %s for %s", outcome["outcome"], row["run_id"])

    if args.ledger and inp:
        entries = ledger.load(args.ledger)
        done = triaged_keys(outcome)
        ledger.mark_triaged(entries, done, now)
        ledger.save(args.ledger, entries)
        log.info("ledger: %d triaged, %d left pending", len(done),
                 len([k for k in offered if k not in done]))
    if args.outcomes_log:
        args.outcomes_log.parent.mkdir(parents=True, exist_ok=True)
        with args.outcomes_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=str) + "\n")

    webhook = os.environ.get(args.webhook_env, "").strip()
    if outcome["outcome"] in QUIET_OUTCOMES:
        log.info("no notification for outcome %s", outcome["outcome"])
    elif not webhook:
        log.warning("%s is not set; skipping the Teams notification", args.webhook_env)
    else:
        post(webhook, card(row, str(outcome.get("summary") or ""), args.report_url))
    return 0


if __name__ == "__main__":
    sys.exit(main())
