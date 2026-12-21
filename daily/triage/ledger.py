"""Triage ledger: which issue keys were offered to the agent and what came of them.

An entry is ``pending`` from the precheck that first offered it until the
finalize stage records the agent's outcome (``triaged``). A pending issue is
offered again on the next run, at most ``MAX_ATTEMPTS`` times, so an agent
timeout, crash or an unselected second issue is retried instead of being
hidden. A ``triaged`` issue is not re-offered for ``ttl_days``. An entry whose
issue is no longer detected is dropped and reported as recovered.

File format (JSON): ``{"entries": {key: {status, attempts, first_seen,
updated_at, run_id, ov_version, outcome}}}``. Legacy entries with only
``triaged_at`` count as triaged.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

log = logging.getLogger("triage.ledger")

PENDING, TRIAGED = "pending", "triaged"
MAX_ATTEMPTS = 2


def parse_ts(text: str | None) -> datetime | None:
    if not text:
        return None
    try:
        ts = datetime.fromisoformat(text)
    except ValueError:
        return None
    return ts if ts.tzinfo else ts.replace(tzinfo=UTC)


def load(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("entries", {})
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("ignoring unreadable ledger %s: %s", path, exc)
        return {}


def save(path: Path, entries: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"entries": entries}, indent=2), encoding="utf-8")
    tmp.replace(path)


def _status(entry: dict[str, Any]) -> str:
    return entry.get("status") or (TRIAGED if entry.get("triaged_at") else PENDING)


def _updated(entry: dict[str, Any]) -> datetime | None:
    return parse_ts(entry.get("updated_at") or entry.get("triaged_at"))


def classify(keys: Iterable[str], entries: dict[str, dict[str, Any]], now: datetime,
             ttl_days: float) -> dict[str, list[str]]:
    """Split issue keys into ``new``, ``retry``, ``triaged`` and ``exhausted``."""
    out: dict[str, list[str]] = {"new": [], "retry": [], "triaged": [], "exhausted": []}
    ttl = timedelta(days=ttl_days)
    for key in keys:
        entry = entries.get(key)
        ts = _updated(entry) if entry else None
        if not entry or not ts or now - ts >= ttl:
            out["new"].append(key)
        elif _status(entry) == TRIAGED:
            out["triaged"].append(key)
        elif int(entry.get("attempts", 1)) >= MAX_ATTEMPTS:
            out["exhausted"].append(key)
        else:
            out["retry"].append(key)
    return out


def mark_pending(entries: dict[str, dict[str, Any]], keys: Iterable[str], run: dict[str, Any],
                 now: datetime) -> None:
    for key in keys:
        old = entries.get(key) or {}
        fresh = _status(old) == TRIAGED or not old
        entries[key] = {
            "status": PENDING,
            "attempts": 1 if fresh else int(old.get("attempts", 1)) + 1,
            "first_seen": (old.get("first_seen") if not fresh else None) or now.isoformat(),
            "updated_at": now.isoformat(),
            "run_id": run.get("run_id"), "ov_version": run.get("ov_version"),
        }


def mark_triaged(entries: dict[str, dict[str, Any]], outcomes: dict[str, str],
                 now: datetime) -> None:
    for key, outcome in outcomes.items():
        entry = entries.setdefault(key, {"first_seen": now.isoformat()})
        entry.update(status=TRIAGED, outcome=outcome, updated_at=now.isoformat())


def prune(entries: dict[str, dict[str, Any]], detected: set[str], now: datetime,
          ttl_days: float) -> list[str]:
    """Drop expired entries and entries no longer detected; return the recovered keys."""
    recovered = sorted(k for k in entries if k not in detected)
    ttl = timedelta(days=ttl_days)
    for key in list(entries):
        ts = _updated(entries[key])
        if key in recovered or not ts or now - ts >= ttl:
            del entries[key]
    return recovered
