"""Fail the triage build when the agent's token wrote anything but fork drafts.

Runs after the agent in ``TRIAGE_MODE=pr``, with the same ``GH_TOKEN``. It is
a backstop behind the fine-grained fork-only token and the denied tools: any
PR opened since ``--since`` that is not a draft on ``--fork``, and any PR by
the token's user on ``--upstream``, is reported and makes the exit code 1.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from typing import Any


def gh_json(args: list[str]) -> Any:
    out = subprocess.run(["gh", *args], check=True, capture_output=True, text=True, timeout=120)
    return json.loads(out.stdout or "[]")


def violations(fork_prs: list[dict[str, Any]], upstream_prs: list[dict[str, Any]],
               since: datetime) -> list[str]:
    found = []
    for pr in fork_prs:
        created = datetime.fromisoformat(pr["createdAt"])
        if created >= since and not pr.get("isDraft"):
            found.append(f"non-draft fork PR {pr['url']}")
    found += [f"upstream PR {pr['url']}" for pr in upstream_prs]
    return found


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--fork", required=True)
    p.add_argument("--upstream", default="openvinotoolkit/openvino")
    p.add_argument("--hours", type=float, default=6.0, help="Look back this many hours")
    args = p.parse_args(argv)
    since = datetime.now(UTC) - timedelta(hours=args.hours)
    try:
        fork_prs = gh_json(["pr", "list", "--repo", args.fork, "--author", "@me", "--state", "all",
                            "--limit", "50", "--json", "url,isDraft,createdAt"])
        upstream_prs = gh_json(["search", "prs", "--repo", args.upstream, "--author", "@me",
                                "--created", f">={since.date().isoformat()}",
                                "--json", "url,createdAt"])
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        print(f"[audit] cannot list PRs ({type(exc).__name__}); treating as a violation")
        return 1
    upstream_prs = [pr for pr in upstream_prs
                    if datetime.fromisoformat(pr["createdAt"]) >= since]
    found = violations(fork_prs, upstream_prs, since)
    for line in found:
        print(f"[audit] VIOLATION: {line}")
    print(f"[audit] {len(found)} violation(s) since {since.isoformat()}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
