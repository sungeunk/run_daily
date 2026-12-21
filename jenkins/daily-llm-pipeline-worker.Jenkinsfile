// Worker job for one concrete Jenkins node queued by the dispatcher.
// No lockable resource is used: every agent has a single executor, so node() itself
// serialises this job against reboot/daily_admin_config and keeps the wait visible
// in the Jenkins build queue.

// Machines whose timer daily is followed by the "daily triage agent" job.
List<String> triageMachines() {
    return ['RAPTOR-ELLY']
}

// Every bat step is a fresh cmd session, so the conda env must be activated each time.
def condaBat(String label, String script) {
    bat(label: label, script: "@call conda activate daily\n" + script)
}

// benchmark_env_setup.py lives in the skills repo, not under RUN_DAILY_ROOT.
String benchmarkEnvSetup() {
    return 'C:/dev/jenkins/repo/openvino-gpu-plugin-skills/.github/skills/windows-benchmark-prepare/scripts/benchmark_env_setup.py'
}

String downloadArg() {
    String url = (params.DOWNLOAD_URL ?: '').trim()
    if (!url) {
        return ''
    }
    // The value is pasted straight into a cmd.exe line, where '&' would split the command.
    if (url.contains('"')) {
        error('DOWNLOAD_URL must not contain a double quote')
    }
    return "--download_url \"${url}\""
}

String modelFilterArg() {
    String filter = (params.MODEL_FILTER ?: '').trim()
    filter = filter.replace(',', '|')
    return filter ? "-k \"${filter}\"" : ''
}

// Agent channel drops surface as ChannelClosedException/RequestAbortedException, or as a bat
// step killed with 0x40010004 when the connection dies mid-command. Activity timeouts are
// deliberately not retried: a genuinely stuck run must fail instead of occupying the agent again.
// Matched by text only (no instanceof on hudson.remoting.* classes) to avoid needing
// in-process script approval for scripted pipeline sandbox.
boolean isRetryableInterruption(Throwable e) {
    String text = "${e} ${e.class?.name ?: ''}"
    return text.contains('ChannelClosedException') ||
        text.contains('channel is closing down') ||
        text.contains('RequestAbortedException') ||
        text.contains('script returned exit code 1073807364') ||
        text.contains('0x40010004')
}

// node() only waits for the *initial* executor; if the channel drops mid-stage the running
// step is aborted, so re-run the whole per-node body from scratch once the node is back online.
def runOnNode(String nodeName, int maxRetries = 2) {
    int attempt = 0
    while (true) {
        try {
            runOnNodeOnce(nodeName)
            return
        } catch (Throwable e) {
            attempt++
            if (attempt > maxRetries || !isRetryableInterruption(e)) {
                throw e
            }
            echo "[${nodeName}] lost connection mid-pipeline (attempt ${attempt}/${maxRetries}): ${e}. Retrying once the node is back online..."
        }
    }
}

// A package can install yet still fail to expose a version, which only shows up once the
// benchmark starts. Verifying here lets an auto-selected build be swapped for an older one.
int downloadAndVerify(int skipLatest) {
    String skipArg = downloadArg() ? '' : "--skip_latest ${skipLatest}"
    return bat(label: "download openvino (skip_latest ${skipLatest})", returnStatus: true,
               script: """@call conda activate daily
python scripts/download_ov_nightly.py %DOWNLOAD_ARG% ${skipArg} || exit /b 1
if exist user_definitions_%COMPUTERNAME%.bat (
    call user_definitions_%COMPUTERNAME%.bat
) else (
    call user_definitions_default.bat
)
call %OV_SETUP_SCRIPT%
python scripts/check_ov_version.py""")
}

def downloadOpenvino() {
    // A caller-supplied DOWNLOAD_URL must not be silently replaced with a different build.
    int attempts = downloadArg() ? 1 : 3
    for (int skipLatest = 0; skipLatest < attempts; skipLatest++) {
        if (downloadAndVerify(skipLatest) == 0) {
            return
        }
        echo "OpenVINO version check failed (attempt ${skipLatest + 1}/${attempts})"
    }
    error("No usable OpenVINO package after ${attempts} attempt(s)")
}

def runOnNodeOnce(String nodeName) {
    String precision = (params.RUNTIME_PRECISION ?: 'fp16').toString()
    if (!(precision in ['fp16', 'fp32', 'bf16'])) {
        error('RUNTIME_PRECISION must be fp16, fp32, or bf16')
    }
    node(nodeName) {
        String root = (env.RUN_DAILY_ROOT_TEMP ?: '').trim() ?: 'C:/dev/jenkins/repo/run_daily'
        if (!root) {
            error("neither RUN_DAILY_ROOT_TEMP nor RUN_DAILY_ROOT is set on ${nodeName}")
        }
        echo "root=${root} / download_arg='${downloadArg()}'"

        withEnv(["DOWNLOAD_ARG=${downloadArg()}",
                 "MODEL_FILTER_ARG=${modelFilterArg()}",
                 "LLM_RUNTIME_PRECISION=${precision}",
                 "BENCHMARK_ENV_SETUP=${benchmarkEnvSetup()}"]) {
            dir(root) {
                try {
                    timeout(activity: true, time: 2400, unit: 'SECONDS') {
                        stage("${nodeName}: download") {
                            condaBat('send_teams start', 'python scripts/send_teams.py start')
                            downloadOpenvino()
                        }

                        stage("${nodeName}: benchmark env setup") {
                            // Another RDP/console login disconnects the jenkins account without logging
                            // it off; log off everyone else first so `set` (ensure_active_desktop/tscon)
                            // can reattach the jenkins session to the console.
                            condaBat('benchmark_env_setup set', '''python "%BENCHMARK_ENV_SETUP%" logout-others
python "%BENCHMARK_ENV_SETUP%" set
python "%BENCHMARK_ENV_SETUP%" status''')
                        }

                        stage("${nodeName}: run daily") {
                            wrap([$class: 'BuildUser']) {
                                condaBat('daily/run.py', '''if exist user_definitions_%COMPUTERNAME%.bat (
    call user_definitions_%COMPUTERNAME%.bat
) else (
    call user_definitions_default.bat
)
call %OV_SETUP_SCRIPT%

set DAILY_DEVICE=%TARGET_DEVICE%
set MAIL_TO=%MAIL_LIST%
for /f "delims=" %%m in ('powershell -NoProfile -Command "$value=$env:MAIL_TO; $value.Replace('$BUILD_USER_EMAIL', $env:BUILD_USER_EMAIL)"') do set MAIL_TO=%%m

python daily/run.py ^
    --mail "%MAIL_TO%" --description "%PURPOSE% %BUILD_USER_ID%" ^
    --inference-precision "%LLM_RUNTIME_PRECISION%" ^
    --pip-freeze --backup --verbose %MODEL_FILTER_ARG%''')
                            }
                        }
                    }
                } finally {
                    // replaces the postbuild-task publisher; outside the timeout block so it
                    // still runs when the build times out.
                    stage("${nodeName}: post") {
                        catchError(buildResult: null, stageResult: 'FAILURE') {
                            condaBat('benchmark restore / send_teams end', '''python "%BENCHMARK_ENV_SETUP%" restore
python "%BENCHMARK_ENV_SETUP%" status
python scripts/send_teams.py end''')
                        }
                    }
                }
            }
        }
    }
}

pipeline {
    agent none

    options {
        timestamps()
        buildDiscarder(logRotator(daysToKeepStr: '14', numToKeepStr: '100'))
    }

    stages {
        stage('Run') {
            steps {
                script {
                    String nodeName = (params.TARGET_MACHINE ?: env.TARGET_MACHINE ?: '').trim()
                    if (!nodeName) {
                        error('TARGET_MACHINE is empty')
                    }
                    String triggeredBy = (params.TRIGGERED_BY ?: '').trim() ?: 'timer'
                    currentBuild.displayName = "#${env.BUILD_NUMBER}: ${params.PURPOSE} on ${nodeName} by ${triggeredBy}"
                    currentBuild.description = nodeName

                    runOnNode(nodeName)
                }
            }
        }
        stage('Update daily DB') {
            agent { label 'dg2fizz' }
            options {
                timeout(time: 90, unit: 'MINUTES')
            }
            environment {
                RUN_DAILY_ROOT = '/home/sungeunk/repo/run_daily'
            }
            steps {
                sh '''#!/usr/bin/env bash
set -Eeuo pipefail
trap 'echo "Error at line $LINENO" >&2' ERR
"${RUN_DAILY_ROOT}/scripts/ingest_db.sh" --lock-timeout 600
'''
            }
        }
        // The triage only follows the scheduled daily on its most stable machine, so manual
        // runs and the triage's own bisect builds (TRIGGERED_BY=triage) never re-trigger it.
        stage('Queue triage agent') {
            when {
                expression {
                    String nodeName = (params.TARGET_MACHINE ?: env.TARGET_MACHINE ?: '').trim()
                    String triggeredBy = (params.TRIGGERED_BY ?: '').trim() ?: 'timer'
                    return nodeName in triageMachines() && triggeredBy == 'timer'
                }
            }
            steps {
                build job: 'daily triage agent',
                    parameters: [
                        string(name: 'SOURCE_BUILD_URL', value: env.BUILD_URL),
                        string(name: 'MACHINE', value: (params.TARGET_MACHINE ?: env.TARGET_MACHINE).trim()),
                        string(name: 'RUNTIME_PRECISION', value: (params.RUNTIME_PRECISION ?: 'fp16').toString()),
                    ],
                    wait: false
            }
        }
    }
}
