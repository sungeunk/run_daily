"""Replay the precheck on historical runs and check the expected findings.

A pre-deploy smoke test for the triage gate: it runs ``precheck.collect`` on
the runs listed in ``replay_cases.json`` against the live ``daily_results``
MCP server, without touching the ledger, and compares the result with each
case's expectations. Run it after changing ``precheck.py``/``failure.py`` and
before enabling a more automated ``TRIAGE_MODE``. The full agent replay is the
Jenkins job with ``RUN_ID=<case run_id>``, ``REPLAY=true`` and
``TRIAGE_MODE=report``.

Case fields: ``run_id``, ``why``, and any of
- ``expect_kinds``: issue kinds that must be present;
- ``forbid_kinds``: issue kinds that must be absent;
- ``expect_env_changes``: env fields that must differ between a functional
  issue's last pass and first fail (for example ``genai_version``).

Exit code: 0 = all cases passed, 1 = a case failed, 2 = MCP unavailable.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.mcp_client import McpError, McpHttpClient

from triage import precheck

log = logging.getLogger("triage.replay")
DEFAULT_CASES = Path(__file__).with_name("replay_cases.json")


def check_case(case: dict[str, Any], data: dict[str, Any]) -> list[str]:
    """Return the failed expectations of one case (empty = pass)."""
    issues = data["issues"]
    kinds = {i.kind for i in issues}
    errors = [f"missing {k} issue" for k in case.get("expect_kinds", []) if k not in kinds]
    errors += [f"unexpected {k} issue" for k in case.get("forbid_kinds", []) if k in kinds]
    wanted = set(case.get("expect_env_changes", []))
    if wanted:
        seen = set()
        for issue in issues:
            if issue.kind == "functional":
                seen |= set(issue.details.get("env_changes", {}))
        errors += [f"env change {f} not reported" for f in sorted(wanted - seen)]
    return errors


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[replay] %(message)s")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    p.add_argument("--mcp-url", default=precheck.DEFAULT_MCP_URL)
    args = p.parse_args(argv)
    cases = json.loads(args.cases.read_text(encoding="utf-8"))["cases"]
    failed = 0
    try:
        with McpHttpClient(args.mcp_url, timeout=60.0) as client:
            for case in cases:
                ns = precheck._parse_args(["--machine", case.get("machine", "RAPTOR-ELLY"),
                                           "--run-id", case["run_id"], "--ledger", "unused",
                                           "--out", "unused"])
                th = precheck.Thresholds(ns.min_worsening_pct / 100.0, ns.min_z)
                data = precheck.collect(client, ns, th)
                errors = check_case(case, data)
                keys = sorted(i.key for i in data["issues"])
                log.info("%s %s (%s): %s", "PASS" if not errors else "FAIL", case["run_id"],
                         case.get("why", ""), keys)
                for err in errors:
                    log.error("  %s", err)
                failed += bool(errors)
    except (McpError, LookupError) as exc:
        log.error("cannot replay: %s", exc)
        return 2
    log.info("%d/%d case(s) passed", len(cases) - failed, len(cases))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
