// "daily triage agent": post-run triage of a timer LLM daily run.
//
// Queued (wait: false) by "daily (LLM) - pipeline worker" after its "Update daily DB"
// stage, only for timer builds of the machines in its triageMachines().
//   1. Precheck (dg2fizz): daily/triage/precheck.py decides from the daily_results MCP
//      data whether the run has a new performance/accuracy/functional issue (exit 10)
//      and marks the offered issues pending in the ledger.
//   2. Agent (MACHINE itself, Windows): only on exit 10, the Copilot CLI runs the
//      `daily-triage` agent of openvino-gpu-plugin-skills. TRIAGE_MODE limits what it
//      may do: report (analysis only, read-only GitHub token), bisect (+ local bisect with
//      bisect-openvino's daily_bisect.py), pr (+ one draft PR on GH_FORK with a fork-only
//      token). The node has one executor, so no daily run can start meanwhile.
//   3. Finalize (dg2fizz, always): daily/triage/finalize.py records the outcome in the
//      ledger and the outcomes log and posts a Teams card when a human should look.
// The agent stage is capped by TIME_CAP_MINUTES from the moment it gets the node.
// See daily/triage/README.md for setup.

// Tools denied in every mode; the token scope is the real boundary, this is defense in depth.
List<String> deniedTools(String mode) {
    List<String> deny = ['gh pr merge', 'gh pr ready', 'gh pr comment', 'gh pr review', 'gh pr edit',
                         'gh pr close', 'gh api', 'gh issue', 'gh repo', 'gh release', 'gh workflow',
                         'gh secret', 'gh auth', 'gh gist', 'git push origin', 'git config --global',
                         'git remote set-url']
    if (mode != 'pr') {
        deny += ['git push', 'gh pr create']
    }
    return deny
}

String denyArgs(String mode) {
    return deniedTools(mode).collect { "--deny-tool=\"shell(${it})\"" }.join(' ')
}

pipeline {
    agent none

    options {
        timestamps()
        disableConcurrentBuilds()
        buildDiscarder(logRotator(daysToKeepStr: '30', numToKeepStr: '60'))
    }

    parameters {
        string(name: 'SOURCE_BUILD_URL', defaultValue: '',
               description: 'BUILD_URL of the worker build that produced the run.')
        string(name: 'RUN_ID', defaultValue: '',
               description: 'Explicit daily_results run_id (overrides SOURCE_BUILD_URL).')
        string(name: 'MACHINE', defaultValue: 'RAPTOR-ELLY',
               description: 'Daily machine name; also the Jenkins node that runs the agent.')
        choice(name: 'TRIAGE_MODE', choices: ['report', 'bisect', 'pr'],
               description: 'report: analysis only. bisect: + local bisect. pr: + one draft PR on GH_FORK.')
        string(name: 'RUNTIME_PRECISION', defaultValue: 'fp16',
               description: 'LLM runtime precision the worker used; the bisect replays it.')
        string(name: 'TIME_CAP_MINUTES', defaultValue: '120',
               description: 'Hard cap for the agent stage, including the bisect.')
        booleanParam(name: 'ALLOW_NON_TIMER', defaultValue: false,
                     description: 'Also triage manual runs (for testing).')
        booleanParam(name: 'PRECHECK_ONLY', defaultValue: false,
                     description: 'Run the precheck without the ledger update, the agent or finalize.')
        booleanParam(name: 'REPLAY', defaultValue: false,
                     description: 'Replay a historical RUN_ID: scratch ledger and outcomes log, no Teams card.')
        string(name: 'COPILOT_TOKEN_CREDENTIAL_ID', defaultValue: 'copilot-cli-token',
               description: 'Secret text: GitHub token with the Copilot Requests permission only.')
        string(name: 'GH_READ_TOKEN_CREDENTIAL_ID', defaultValue: 'github-read-token',
               description: 'Secret text: read-only GitHub token for PR/issue lookups (report/bisect).')
        string(name: 'GH_FORK_TOKEN_CREDENTIAL_ID', defaultValue: 'github-fork-pr-token',
               description: 'Secret text: fine-grained token for GH_FORK only (Contents, Pull requests: write).')
        string(name: 'TEAMS_WEBHOOK_CREDENTIAL_ID', defaultValue: 'daily-triage-teams-webhook',
               description: 'Secret text: Teams webhook for the finalize card (missing = no card).')
        string(name: 'GH_FORK', defaultValue: 'sungeunk/openvino',
               description: 'Fork that receives the fix branch and draft PR (TRIAGE_MODE=pr).')
        string(name: 'COPILOT_MODEL', defaultValue: '', description: 'Optional Copilot CLI model.')
        string(name: 'COPILOT_CLI_VERSION', defaultValue: '',
               description: 'Expected `copilot --version` substring; a mismatch fails the stage.')
        string(name: 'SKILLS_REF', defaultValue: '',
               description: 'Expected SKILLS_DIR revision (branch, tag or SHA); a mismatch fails the stage.')
        string(name: 'PRECHECK_RUN_DAILY_ROOT', defaultValue: '/home/sungeunk/repo/run_daily',
               description: 'run_daily checkout on dg2fizz (precheck, finalize).')
        string(name: 'TRIAGE_HOME', defaultValue: '/home/sungeunk/.daily_triage',
               description: 'Persistent directory on dg2fizz for the ledger and the outcomes log.')
        string(name: 'RUN_DAILY_ROOT', defaultValue: 'C:\\dev\\jenkins\\repo\\run_daily',
               description: 'run_daily checkout on MACHINE; the bisect runs its daily/run.py.')
        string(name: 'SKILLS_DIR', defaultValue: 'C:\\dev\\jenkins\\repo\\openvino-gpu-plugin-skills',
               description: 'openvino-gpu-plugin-skills checkout on MACHINE with the daily-triage agent.')
        string(name: 'OPENVINO_DIR', defaultValue: 'C:\\dev\\triage\\openvino',
               description: 'Triage-only OpenVINO clone on MACHINE (origin = upstream, push disabled).')
        string(name: 'TRIAGE_FIX_DIR', defaultValue: 'C:\\dev\\triage\\ov-fix',
               description: 'Worktree path for the fix branch; removed before every triage.')
    }

    stages {
        stage('Precheck') {
            agent { label 'dg2fizz' }
            steps {
                script {
                    currentBuild.displayName = "#${env.BUILD_NUMBER}: ${params.MACHINE} (${params.TRIAGE_MODE})"
                    int status = sh(returnStatus: true, label: 'precheck', script: '''#!/usr/bin/env bash
set -Eeuo pipefail
rm -rf triage && mkdir -p triage
ledger="$TRIAGE_HOME/ledger.$MACHINE.json"
if [[ "$REPLAY" == "true" ]]; then
    ledger="$TRIAGE_HOME/replay/ledger.$MACHINE.json"
    rm -f "$ledger"
fi
args=(--machine "$MACHINE" --ledger "$ledger" --out triage/triage_input.json
      --inference-precision "$RUNTIME_PRECISION")
[[ -n "$RUN_ID" ]] && args+=(--run-id "$RUN_ID")
[[ -n "$SOURCE_BUILD_URL" ]] && args+=(--build-url "$SOURCE_BUILD_URL")
[[ "$ALLOW_NON_TIMER" == "true" || "$REPLAY" == "true" ]] && args+=(--allow-non-timer)
[[ "$PRECHECK_ONLY" == "true" ]] && args+=(--dry-run)
# The worker queues this job after ingest, so one retry covers a slow MCP refresh.
for attempt in 1 2; do
    rc=0
    python3 "$PRECHECK_RUN_DAILY_ROOT/daily/triage/precheck.py" "${args[@]}" || rc=$?
    [[ $rc -ne 2 ]] && exit $rc
    [[ $attempt -eq 1 ]] && sleep 120
done
exit 2
''')
                    env.TRIAGE_PRECHECK = String.valueOf(status)
                    if (status == 0) {
                        currentBuild.description = 'no new issue'
                    } else if (status == 10) {
                        currentBuild.description = 'new issue(s) found'
                    } else {
                        currentBuild.description = 'precheck could not judge'
                        unstable("precheck exit ${status}")
                    }
                }
                archiveArtifacts(allowEmptyArchive: true, artifacts: 'triage/triage_input.json')
                stash(name: 'triage-input', includes: 'triage/triage_input.json', allowEmpty: true)
            }
        }

        stage('Copilot triage agent') {
            when {
                beforeAgent true
                expression { env.TRIAGE_PRECHECK == '10' && !params.PRECHECK_ONLY }
            }
            agent { label "${params.MACHINE}" }
            steps {
                script {
                    // The clock starts here, not at precheck: the stage may wait for the executor.
                    long hardEnd = (long) (System.currentTimeMillis() / 1000L) + 60L * (params.TIME_CAP_MINUTES as long)
                    String mode = params.TRIAGE_MODE
                    bat(label: 'clean work dir', script: 'if exist triage rmdir /s /q triage')
                    unstash('triage-input')
                    bat(label: 'mkdir', script: 'mkdir triage\\logs triage\\bisect 2>nul & exit /b 0')
                    withEnv(["TRIAGE_WORK_DIR=${env.WORKSPACE}\\triage",
                             "TRIAGE_INPUT=${env.WORKSPACE}\\triage\\triage_input.json",
                             "TRIAGE_MACHINE=${params.MACHINE}",
                             // 5 min for Jenkins to archive and finalize; 15 min more for the agent's report.
                             "TRIAGE_DEADLINE=${hardEnd - 300}",
                             "BISECT_DEADLINE=${hardEnd - 1200}",
                             "COPILOT_DENY=${denyArgs(mode)}",
                             "BENCHMARK_ENV_SETUP=${params.SKILLS_DIR}\\.github\\skills\\windows-benchmark-prepare\\scripts\\benchmark_env_setup.py"]) {
                        try {
                            timeout(time: params.TIME_CAP_MINUTES as int, unit: 'MINUTES') {
                                powershell(label: 'pin tools, reset triage clone', script: '''
$ErrorActionPreference = 'Continue'
function Invoke-Git { & git @args; if ($LASTEXITCODE) { throw "git $args failed ($LASTEXITCODE)" } }
if (-not (Test-Path "$env:SKILLS_DIR\\.github\\agents\\daily-triage.agent.md")) {
    throw "daily-triage agent not found in $env:SKILLS_DIR"
}
$copilotVer = ((& copilot --version) | Out-String).Trim()
$skillsHead = ((& git -C $env:SKILLS_DIR rev-parse HEAD) | Out-String).Trim()
$skillsDirty = [bool](& git -C $env:SKILLS_DIR status --porcelain)
"copilot: $copilotVer`r`nskills: $skillsHead dirty=$skillsDirty`r`nmode: $env:TRIAGE_MODE" |
    Set-Content -Encoding utf8 "$env:TRIAGE_WORK_DIR\\versions.txt"
if ($env:COPILOT_CLI_VERSION -and -not $copilotVer.Contains($env:COPILOT_CLI_VERSION)) {
    throw "copilot CLI '$copilotVer' is not the pinned $env:COPILOT_CLI_VERSION"
}
if ($env:SKILLS_REF) {
    $want = ((& git -C $env:SKILLS_DIR rev-parse --verify "$($env:SKILLS_REF)~0") | Out-String).Trim()
    if ($want -ne $skillsHead) { throw "SKILLS_DIR is at $skillsHead, expected $env:SKILLS_REF ($want)" }
}
$ov = $env:OPENVINO_DIR
if (-not (Test-Path "$ov\\.git")) {
    Invoke-Git clone --filter=blob:none https://github.com/openvinotoolkit/openvino.git $ov
}
Invoke-Git -C $ov fetch --quiet origin
# Triage-only clone: make accidental upstream pushes fail.
Invoke-Git -C $ov remote set-url --push origin DISABLED
if (Test-Path $env:TRIAGE_FIX_DIR) {
    & git -C $ov worktree remove --force $env:TRIAGE_FIX_DIR
    if (Test-Path $env:TRIAGE_FIX_DIR) { Remove-Item -Recurse -Force -LiteralPath $env:TRIAGE_FIX_DIR }
}
Invoke-Git -C $ov worktree prune
foreach ($b in (& git -C $ov for-each-ref --format='%(refname:short)' refs/heads/triage/)) {
    if ($b) { Invoke-Git -C $ov branch -D $b }
}
''')
                                String ghToken = mode == 'pr' ? params.GH_FORK_TOKEN_CREDENTIAL_ID : params.GH_READ_TOKEN_CREDENTIAL_ID
                                withCredentials([
                                    string(credentialsId: params.COPILOT_TOKEN_CREDENTIAL_ID, variable: 'COPILOT_GITHUB_TOKEN'),
                                    string(credentialsId: ghToken, variable: 'GH_TOKEN'),
                                ]) {
                                    bat(label: 'copilot daily-triage', script: '''@call conda activate daily
if /i not "%TRIAGE_MODE%"=="report" python "%BENCHMARK_ENV_SETUP%" set
set "MODEL_ARG="
if not "%COPILOT_MODEL%"=="" set "MODEL_ARG=--model %COPILOT_MODEL%"
rem cwd = SKILLS_DIR so the CLI loads the daily-triage agent, the skills and AGENTS.md.
cd /d "%SKILLS_DIR%"
copilot --agent daily-triage -p "Triage the LLM daily run described by TRIAGE_INPUT in TRIAGE_MODE. Follow your agent definition; write TRIAGE_WORK_DIR/triage_report.md and triage_outcome.json." ^
    %MODEL_ARG% --allow-all-tools --allow-all-paths --no-ask-user %COPILOT_DENY% ^
    --add-dir "%RUN_DAILY_ROOT%" --add-dir "%OPENVINO_DIR%" --add-dir "%TRIAGE_FIX_DIR%" --add-dir "%TRIAGE_WORK_DIR%" ^
    --log-dir "%TRIAGE_WORK_DIR%\\logs" --share "%TRIAGE_WORK_DIR%\\copilot-session.md" ^
    --secret-env-vars=COPILOT_GITHUB_TOKEN,GH_TOKEN
exit /b %ERRORLEVEL%
''')
                                }
                            }
                        } finally {
                            // Outside the timeout: runs after a kill too.
                            if (mode != 'report') {
                                catchError(buildResult: null, stageResult: null) {
                                    bat(label: 'benchmark restore', script: '''@call conda activate daily
python "%BENCHMARK_ENV_SETUP%" restore''')
                                }
                            }
                            if (mode == 'pr') {
                                catchError(buildResult: 'FAILURE', stageResult: 'FAILURE') {
                                    withCredentials([string(credentialsId: params.GH_FORK_TOKEN_CREDENTIAL_ID, variable: 'GH_TOKEN')]) {
                                        bat(label: 'audit PRs', script: '''@call conda activate daily
python "%RUN_DAILY_ROOT%\\daily\\triage\\audit_prs.py" --fork "%GH_FORK%" --hours %TIME_CAP_MINUTES%''')
                                    }
                                }
                            }
                            if (!fileExists('triage/triage_outcome.json')) {
                                env.TRIAGE_INCOMPLETE = 'true'
                                String log = fileExists('triage/bisect/bisect_log.txt') ?
                                    readFile('triage/bisect/bisect_log.txt').take(4000) : '(no bisect log)'
                                writeFile(file: 'triage/triage_outcome.json', text:
                                    '{"schema_version": 1, "outcome": "incomplete", "summary": ' +
                                    '"The agent ended without triage_outcome.json (deadline, crash or CLI error)."}\n')
                                if (!fileExists('triage/triage_report.md')) {
                                    writeFile(file: 'triage/triage_report.md', text:
                                        "# Daily triage incomplete\n\nOutcome: incomplete\n\n" +
                                        "The agent stage ended without a report. Bisect log so far:\n\n```text\n${log}\n```\n")
                                }
                            }
                            archiveArtifacts(allowEmptyArchive: true, artifacts: [
                                'triage/triage_report.md', 'triage/triage_outcome.json', 'triage/versions.txt',
                                'triage/copilot-session.md', 'triage/bisect_plan.json', 'triage/fix.patch',
                                'triage/bisect/bisect_log.*', 'triage/bisect/daily_bisect.json',
                                'triage/bisect/confirm.json', 'triage/bisect/daily_results/*.json', 'triage/logs/**',
                            ].join(','))
                            stash(name: 'triage-outcome', allowEmpty: true,
                                  includes: 'triage/triage_outcome.json,triage/triage_report.md')
                            String first = readFile('triage/triage_report.md').readLines().find { it.trim() } ?: ''
                            currentBuild.description = "${currentBuild.description ?: ''} | ${first.take(120)}"
                        }
                    }
                }
            }
        }
    }

    post {
        always {
            script {
                if (params.PRECHECK_ONLY || env.TRIAGE_PRECHECK == null) {
                    return
                }
                node('dg2fizz') {
                    sh(label: 'reset', script: 'rm -rf triage && mkdir -p triage')
                    unstash('triage-input')
                    if (env.TRIAGE_PRECHECK == '10') {
                        catchError(buildResult: null, stageResult: null) { unstash('triage-outcome') }
                    }
                    String home = params.REPLAY ? "${params.TRIAGE_HOME}/replay" : params.TRIAGE_HOME
                    withEnv(["TRIAGE_LEDGER=${home}/ledger.${params.MACHINE}.json",
                             "TRIAGE_OUTCOMES=${home}/outcomes.${params.MACHINE}.jsonl",
                             "REPORT_URL=${env.BUILD_URL}artifact/triage/triage_report.md"]) {
                        String finalize = '''#!/usr/bin/env bash
set -Eeuo pipefail
python3 "$PRECHECK_RUN_DAILY_ROOT/daily/triage/finalize.py" --machine "$MACHINE" \
    --input triage/triage_input.json --outcome triage/triage_outcome.json \
    --precheck-status "$TRIAGE_PRECHECK" --mode "$TRIAGE_MODE" \
    --ledger "$TRIAGE_LEDGER" --outcomes-log "$TRIAGE_OUTCOMES" \
    --build-url "$BUILD_URL" --report-url "$REPORT_URL"
'''
                        boolean started = false
                        try {
                            if (params.REPLAY) {
                                started = true
                                sh(label: 'finalize (replay, no card)', script: finalize)
                            } else {
                                withCredentials([string(credentialsId: params.TEAMS_WEBHOOK_CREDENTIAL_ID,
                                                        variable: 'TRIAGE_TEAMS_WEBHOOK')]) {
                                    started = true
                                    sh(label: 'finalize', script: finalize)
                                }
                            }
                        } catch (err) {
                            if (started) {
                                throw err
                            }
                            echo "Teams webhook credential unavailable (${err.getClass().simpleName}); finalizing without a card"
                            sh(label: 'finalize (no card)', script: finalize)
                        }
                    }
                }
                if (env.TRIAGE_INCOMPLETE == 'true') {
                    currentBuild.result = 'FAILURE'
                }
            }
        }
    }
}
