# Daily triage agent

After the timer LLM daily on RAPTOR-ELLY is ingested, a Copilot CLI agent checks
the run against history for performance, accuracy and functional issues.
Depending on `TRIAGE_MODE` it reports them, bisects one to the bad OpenVINO
build, or also opens a draft fix PR on the personal fork.

RAPTOR-ELLY is used because it has the lowest day-to-day noise and no skipped
runs in the 30-day fleet review. Findings are about that machine's dGPU
(`GPU.1`) workload only; other platforms are not triaged.

## Flow

```text
daily (LLM) - pipeline worker (RAPTOR-ELLY, TRIGGERED_BY=timer)
  └─ Update daily DB (dg2fizz)
  └─ Queue triage agent ──(wait: false)──> daily triage agent
       1. Precheck (dg2fizz): precheck.py
            exit 0 = nothing new, 10 = issue(s) offered, 2 = cannot judge
            offered keys become "pending" in the ledger
       2. Agent (RAPTOR-ELLY, only on exit 10, capped by TIME_CAP_MINUTES)
            copilot --agent daily-triage   (cwd = openvino-gpu-plugin-skills)
            ├─ reject noise / model-conversion / bundle changes   daily-triage-criteria.md
            ├─ known-work check (Jira, upstream and fork PRs)     query-jira, gh (read)
            ├─ local bisect (TRIAGE_MODE=bisect|pr)               bisect-openvino daily_bisect.py
            └─ draft PR on GH_FORK (TRIAGE_MODE=pr, all gates)    otherwise fix.patch
            writes triage_report.md + triage_outcome.json; the job writes a stub when missing
       3. Finalize (dg2fizz, always): finalize.py
            ledger: chosen/rejected/known keys -> "triaged"; others stay "pending"
            appends outcomes.<MACHINE>.jsonl; Teams card unless no-action/noise
```

The agent, its procedure, and the bisect adapter live in
[openvino-gpu-plugin-skills](https://github.com/intel-sandbox/openvino-gpu-plugin-skills):
`.github/agents/daily-triage.agent.md` and
`.github/skills/bisect-openvino/scripts/daily_bisect.py`. This repository keeps
the deterministic gate, the bookkeeping and the Jenkins wiring.

| File | Role |
| --- | --- |
| [precheck.py](precheck.py) | Deterministic gate. Reads the run, stored verdicts, the 7/21-day trend, functional failures and the output-quality warnings in `summary.json`, then screens perf with worsening ≥ 5 % and robust Z ≥ 3. Adds per-issue noise (`details.noise.cv`, robust CV over the last 15 timer runs), env changes between the endpoints (OV, GenAI, tokenizers, driver, model cache, device) and the workload the bisect must replay (`workload`). |
| [failure.py](failure.py) | Functional failure signatures. The stored failure message is truncated and ends in telemetry, so the test's section of the run's raw log is reduced to a category (`openvino`, `crash`, `python`, `infra`, `timeout`, `unknown`), a summary and a regex. Failures that share a signature across models become one `functional\|*\|sig:<key>` issue with its own last-pass/first-fail endpoints, pass/fail history and env changes. |
| [ledger.py](ledger.py) | Per-machine issue ledger, see below. |
| [finalize.py](finalize.py) | Validates `triage_outcome.json` (schema 1), updates the ledger, appends the outcomes log and posts the Teams card. Runs outside the LLM. |
| [audit_prs.py](audit_prs.py) | `TRIAGE_MODE=pr` only: fails the build if the token opened a non-draft fork PR or any upstream PR. |
| [replay.py](replay.py), [replay_cases.json](replay_cases.json) | Re-runs the precheck on known historical runs and checks the expected findings. |
| [../../jenkins/daily-triage-agent.Jenkinsfile](../../jenkins/daily-triage-agent.Jenkinsfile) | The `daily triage agent` job. |
| [../../jenkins/daily-llm-pipeline-worker.Jenkinsfile](../../jenkins/daily-llm-pipeline-worker.Jenkinsfile) | The worker script plus the `Queue triage agent` stage. |

Bisect runs use the description `triage bisect <sha>` (run kind `manual`) and
`DAILY_TRIGGERED_BY=triage`, and skip `--mail`/`--backup`, so they never reach
the daily DB, the timer baselines, or the triage trigger.

## Modes

| `TRIAGE_MODE` | Agent may | GitHub token |
| --- | --- | --- |
| `report` (default) | analyze, check known work, write the report | read-only |
| `bisect` | + run `daily_bisect.py` on the node | read-only |
| `pr` | + push one `triage/*` branch and open one **draft** PR on `GH_FORK` | fork-only |

Start with `report`, move to `bisect` once the outcomes log shows the
precheck is precise enough, and to `pr` only after bisect results have been
checked by hand. In every mode the job denies merge/ready/comment/review,
`gh api`, `gh issue`, `gh repo`, global git config and pushes to `origin`;
outside `pr` it also denies `git push` and `gh pr create`.

## Ledger

`$TRIAGE_HOME/ledger.<MACHINE>.json` holds one entry per issue key
(`kind|model|precision` or `functional|*|sig:<key>`):

- `pending`: offered by a precheck, not yet resolved. It is offered again on
  the next run, at most 2 times (`retry_exhausted` after that), so an agent
  timeout or an unselected second issue is not lost.
- `triaged`: finalize recorded an outcome (the chosen issue, or a key the
  agent rejected as noise or matched to known work). Not offered again for
  14 days.
- A key no longer detected is dropped and listed as `recovered`.

Replays (`REPLAY=true`) use `$TRIAGE_HOME/replay/` and send no Teams card.

## One-time Jenkins setup

1. Create a pipeline job named `daily triage agent` from
   `jenkins/daily-triage-agent.Jenkinsfile`. Run it once with
   `PRECHECK_ONLY=true` so Jenkins registers the parameters.
2. Replace the inline script of `daily (LLM) - pipeline worker` with
   `jenkins/daily-llm-pipeline-worker.Jenkinsfile`.
3. Create the secret-text credentials (separate tokens, least privilege):
   - `COPILOT_TOKEN_CREDENTIAL_ID`: a token with the Copilot Requests permission only.
   - `GH_READ_TOKEN_CREDENTIAL_ID`: read-only (public repositories) for PR
     lookups in `report`/`bisect`.
   - `GH_FORK_TOKEN_CREDENTIAL_ID`: fine-grained, `GH_FORK` only, Contents and
     Pull requests: write. Used only in `pr` mode.
   - `TEAMS_WEBHOOK_CREDENTIAL_ID`: Teams workflow webhook (optional).
4. On RAPTOR-ELLY, for the Jenkins user:
   - Install `copilot`, `gh` and `git` on `PATH`; set `COPILOT_CLI_VERSION` to
     the tested version.
   - Keep `SKILLS_DIR` on a revision with the `daily-triage` agent; set
     `SKILLS_REF` to pin it. The job records both in `versions.txt`.
   - `OPENVINO_DIR` (default `C:\dev\triage\openvino`) is a triage-only clone,
     created on the first run with its upstream push URL disabled. Do not
     point it at a developer checkout: the job deletes its `triage/*`
     branches and the `TRIAGE_FIX_DIR` worktree before every triage.
   - For Jira lookups, set up the query-jira skill's credentials for the
     Jenkins user; without them the agent reports Jira as unchecked.

## Limits

- One bisect step is one download plus one filtered daily run on RAPTOR-ELLY.
  The agent holds the node's single executor for the whole triage, so the
  next daily waits until it ends. A 2-hour cap allows roughly 8–10 steps
  including the endpoint and boundary confirmations. Larger ranges end as
  `range-found`.
- Bisect builds are installed in the work directory, not in `openvino_nightly`.
- Accuracy warnings are reported with a suspect range but not bisected.
- A nightly bundles OpenVINO, GenAI and tokenizers. When the last good and
  first bad build differ in GenAI or tokenizers, the result is `range-found`
  with the bundle change, not a guilty OpenVINO commit.

## Local checks

```bash
cd daily
python -m pytest tests/test_triage.py -q
python triage/replay.py                      # live MCP, no ledger writes
python triage/precheck.py --machine RAPTOR-ELLY --ledger /tmp/ledger.json \
    --out /tmp/triage_input.json --dry-run
```

To replay the whole job, run `daily triage agent` with `RUN_ID=<run_id from
replay_cases.json>`, `REPLAY=true` and `TRIAGE_MODE=report`.
