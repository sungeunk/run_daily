# daily — pytest 기반 일일 테스트 수트 (WIP)

기존 `scripts/run_llm_daily.py` 파이프라인의 대체 구현이며, 마이그레이션이
끝나 legacy 스택은 제거되었다. 데이터 접근은 모두 `daily/data/` 를 거친다.

## 목표

1. **pytest** (+ `pytest-json-report`) 기반 — 표준 프레임워크/선택 문법/플러그인 생태계
2. 개별 테스트 선택: `pytest -k "llama"`, `--collect-only` 로 목록 확인
3. 전체 런에 대한 단일 raw log: 모든 subprocess stdout 이 세션 스코프 파일
   (`daily.<timestamp>.raw`) 하나로 tee
4. 테스트 간 독립성: `isolate_test` autouse fixture 가 매 테스트 전/후 모델 캐시 정리
5. 한 번의 런에 통합 리포트 하나: pytest JSON 에서 생성된 text (`.report`)
   + 정규화된 JSON (`.summary.json`)
6. 기계 판독성: `.summary.json` 이 downstream 앱과의 계약

## 디렉토리 구조

```
daily/
  conftest.py             공통 fixture + CLI 옵션
  pytest.ini              pytest 설정
  run.py                  entry point (pytest + 리포트 빌더 래핑)
  common/                 config, cmd runner, fs 헬퍼, 캐시 cleaner
  parsers/                출력 파서 (llm_benchmark 등)
  tests/                  실제 테스트 파일
  report/                 리포트 빌더 (pytest JSON → text + summary JSON)
  viewer/                 DuckDB ingest + Streamlit 뷰어
```

## 머신별 설정

타겟 OpenVINO 디바이스는 장비마다 다릅니다 (`GPU`, `GPU.0`, `GPU.1` …).
쉘 rc 파일에 한 번만 설정:

```bash
echo 'export DAILY_DEVICE=GPU.1' >> ~/.bashrc
```

`run.py` 와 `pytest` 가 자동으로 읽어갑니다. 특정 실행에서만 덮어쓰려면
`--device ...` 를 CLI 로 전달.

LLM benchmark 의 runtime precision(`INFERENCE_PRECISION_HINT`)은 기본 `fp16`
이며 `--inference-precision {fp16,fp32,bf16}` (또는 `$DAILY_INFERENCE_PRECISION`)
로 바꿀 수 있습니다. `fp16` 은 GPU 기본값이라 hint 를 추가하지 않고 기존 series
(`OV_FP16-4BIT_DEFAULT`)를 그대로 씁니다. `fp32`/`bf16` 은 `--load_config` 에
hint 를 넣고, precision 라벨이 `OV_FP16-4BIT_DEFAULT-bf16` 처럼 분리되어 fp16
baseline 과 비교되지 않습니다.

```bash
python daily/run.py --inference-precision bf16 -k qwen3-8b
```

## 실행

```bash
# 전체 실행
python daily/run.py

# 일부만 실행 (llama 만). 토큰 길이/반복 횟수는 항상 고정이므로
# 결과는 full run 과 그대로 비교 가능하다 — 커버리지만 줄어든다.
# 이 경우 runs.test_filter 에 기록되어 is_partial = TRUE 로 표시된다.
python daily/run.py -k llama

# 실행될 테스트 목록만 확인
python daily/run.py -- --collect-only -q

# pytest 직접 실행 (run.py 의 파일 네이밍 + 리포트 단계 건너뜀)
cd daily && pytest tests/test_llm_benchmark.py -v
```

### 백업 & 메일 (cron 용)

```bash
export MAIL_RELAY_SERVER=dg2fizz.ikor.intel.com
python daily/run.py \
    --backup \
    --mail sungeun.kim@intel.com \
    --description "LLM nightly"
```

| 플래그 | 동작 |
|------|--------|
| `--backup` | report + summary.json + raw log + pip-freeze 를 `$MAIL_RELAY_SERVER:/mnt/hdd/daily/data/<hostname>/` 로 SFTP (기본 호스트: `dg2fizz.ikor.intel.com`) |
| `--mail <addrs>` | 텍스트 리포트 (HTML) 를 콤마 구분 수신자에게 메일 |
| `--description` | 메일 제목에 쓰일 자유 텍스트 태그 |
| `--pip-freeze` | `daily.<ts>.requirements.txt` 도 함께 작성 (`--backup`/`--mail` 사용 시 자동 활성) |

`MAIL_RELAY_SERVER` 환경변수가 없으면 기본값 `dg2fizz.ikor.intel.com`
을 사용. 다른 서버로 보내려면 환경변수로 오버라이드. Linux 에서는 메일
자체는 로컬 `mail(1)` 로 발송.

### 여러 머신 통합 HTML 메일

중앙 `daily_results` MCP 서버에서 같은 build, purpose, 실행자의
머신별 마지막 run을 조회해 메일 한 통으로 만든다. 머신별 OpenVINO 버전이
달라도 선택에서 제외하지 않는다.

example을 운영 설정으로 복사한 뒤 머신, 실행자와 수신자를 수정한다.
`daily/fleet_report.json`은 git에서 제외된다.

```bash
cp daily/fleet_report.example.json daily/fleet_report.json
```

각 머신의 scheduled job에는 같은 실행자 식별자를 설정한다.

```bash
export DAILY_TRIGGERED_BY=scheduler
```

메일 없이 HTML만 확인:

```bash
python daily/generate_fleet_report.py --dry-run
```

메일 발송:

```bash
python daily/generate_fleet_report.py
```

PR/custom run을 메일 형태로 리뷰할 때는 동일 생성기를 쓰되 purpose와 실행자,
제외할 머신, 제목을 CLI에서 덮어쓴다. `--dry-run --wait`는 메일을 보내지
않고도 누락 머신을 기다린 뒤 HTML만 생성한다.

```bash
python daily/generate_fleet_report.py \
  --purpose "PR#38312 onednn 3.14 sungeunk" \
  --triggered-by sungeunk \
  --exclude-machine PTLH-01 \
  --title "PR GPU Fleet Review" \
  --output-prefix pr-fleet \
  --ov-ver 2026.5.0-23164-749d332ac8b-PR38312 \
  --dry-run --wait
```

특정 OpenVINO 버전을 다시 생성할 때는 `--ov-ver <version>`을 사용한다. 버전
뒤에 붙은 PR/custom suffix는 무시된다. `--ov-ver`를 생략하면 기본값은
조건에 맞는 run 중 가장 최근 timestamp를 가진 build다. 이미 발송한 동일 run
조합을 재발송하려면 `--force`를 추가한다. 자세한 설계는
`daily/FLEET_REPORT_PLAN.md`를 참고한다.

지속 성능 회귀/복구 추적은 각 머신의 선택된 run 시점 기준 최근 21일만
사용한다. 경계 시점은 포함하며, 더 오래된 회귀와 변동성 표본은 추적 건수와
fleet 상태에 반영하지 않는다. 개별 run에 저장된 당일 성능 비교는 유지한다.

### 메일 포맷 빠른 검증 (전체 daily 없이)

Jenkins 전체 LLM daily 를 돌리지 않고, 메일 본문 포맷 회귀만 빠르게 확인하려면
아래 단위테스트 2개만 실행.

```bash
conda run -n daily pytest daily/tests/test_viewer_pipeline.py \
  -k "html_report_body or send_mail_pipes_preformatted_html_body"
```

- 검증 범위: HTML 본문 생성 시 줄바꿈/특수문자 보존, 메일 명령 호출 시 본문 파이프 전달
- 권장: Jenkins 에 별도 경량 stage/job 로 붙여서 수십 초 내 회귀 체크

백업은 `/mnt/hdd/daily/data/<hostname>/` 아래에 저장 — 기존
`/var/www/html/daily/` (구 스크립트) 와 분리되어 파일이 섞이지 않음.
`<hostname>` 디렉토리는 첫 백업 시 자동 생성 시도.

**서버 측 사전 설정 (한 번만):**

```bash
# 릴레이 서버에서 root 권한으로 — <ssh_user> 는 각 클라이언트가
# scp 할 때 사용하는 ssh 계정 이름 (예: sungeunk)
sudo mkdir -p /mnt/hdd/daily/data
sudo chown <ssh_user>:devel /mnt/hdd/daily/data
sudo chmod 775 /mnt/hdd/daily/data
```

- owner 를 ssh 사용자로 두면 클라이언트가 `<hostname>` 서브디렉토리를
  스스로 생성 (첫 백업 시 자동 `mkdir -p`).
- group 을 `www-data` 로 유지하면 nginx/apache 가 파일을 읽어서 HTTP 로
  서빙 가능 (백업 URL 접근용).
- 여러 ssh 사용자가 쓸 필요가 있다면 대신 `www-data` 그룹에 각 사용자를
  추가 (`sudo usermod -aG www-data <ssh_user>` 후 재로그인).

ssh 사용자에게 권한이 없으면 `<hostname>` 디렉토리 자동 생성이 실패하고,
어떤 조치가 필요한지 에러 메시지로 안내.

## 전체 cron 예시 (Linux)

야간 잡이 실제로 하는 일 전부 — OpenVINO 소싱, 머신별 디바이스 설정,
전체 수트 실행, share / mail 로 결과 전달.

```bash
#!/usr/bin/env bash
set -euo pipefail

cd /home/sungeunk/repo/run_daily

# 1. OpenVINO 환경 — download-openvino 가 기록한 최신 포인터 사용.
source "$(cat ov_pkg/latest_ov_setup_file.txt)"

# 2. 머신별 설정 (보통 ~/.bashrc 에 있지만, cron 잡이 login shell 에
#    의존하지 않도록 여기서도 선언.)
export DAILY_DEVICE=GPU.1
export MAIL_RELAY_SERVER=dg2fizz.ikor.intel.com

# 3. 수트 실행 + 결과 전송.
python daily/run.py \
    --backup \
    --mail your.email@intel.com \
    --description "LLM nightly"
```

crontab 엔트리 (매일 01:00 실행):

```cron
0 1 * * * /home/sungeunk/repo/run_daily/daily/cron.sh \
  >> /home/sungeunk/repo/run_daily/output/cron.log 2>&1
```

## Windows (PowerShell)

Linux 스크립트와 동일한 흐름 — PowerShell + `setupvars.bat` 로 변환.

```powershell
# daily\run-daily.ps1
$ErrorActionPreference = 'Stop'
Set-Location C:\dev\run_daily

# 1. OpenVINO 환경 — setupvars.bat 을 현재 PowerShell 프로세스에 흡수.
#    setupvars.bat 은 `set` 으로 env 를 내보내므로 그 출력을 파싱해
#    $env: 로 재적용 → 이후 python 호출이 상속받음.
$setupBat = Get-Content ov_pkg\latest_ov_setup_file.txt
cmd /c "`"$setupBat`" && set" | ForEach-Object {
    if ($_ -match '^(.*?)=(.*)$') { Set-Item -Path "Env:$($matches[1])" -Value $matches[2] }
}

# 2. 머신별 설정 (한 번만 [System.Environment]::SetEnvironmentVariable 로
#    영구 설정하거나, 이 스크립트를 자족적으로 쓰려면 여기서 반복 선언.)
$env:DAILY_DEVICE = 'GPU.1'
$env:MAIL_RELAY_SERVER = 'dg2fizz.ikor.intel.com'

# 3. 수트 실행 + 결과 전송.
python daily\run.py `
    --backup `
    --mail your.email@intel.com `
    --description "LLM nightly"
```

수동 실행:

```powershell
powershell -ExecutionPolicy Bypass -File C:\dev\run_daily\daily\run-daily.ps1
```

메모:

* `cmd /c "setupvars.bat && set" | ForEach-Object ...` 는 배치 파일의
  환경을 PowerShell 로 가져오는 정석 방법 — PowerShell 은 .bat 을 직접
  `source` 할 수 없음.
* 백업은 OS 무관하게 `common.delivery.scp_backup` (Paramiko SFTP) 로 수행 —
  Windows 에서도 `scp.exe`/OpenSSH 클라이언트를 별도로 쓰지 않음. 로그인에
  쓰이는 ssh 키/agent 가 릴레이에 등록되어 있으면 됨.
* Windows 메일은 릴레이를 통해 터널링 (`ssh relay "mail ..."`) 이라
  `MAIL_RELAY_SERVER` 설정과 SSH 키 (`%USERPROFILE%\.ssh\id_rsa`) 가
  릴레이에 등록되어 있어야 함.

## 공통 주의사항 (Linux / Windows)

* 스크립트는 준-멱등(idempotent-ish): 재실행 시 새 타임스탬으로 산출물이
  생성되며, 기존 결과를 덮어쓰지 않음.
* `--backup` 은 `MAIL_RELAY_SERVER` 가 설정되어 있어야 동작. 없으면 경고만
  찍고 스킵. `--mail` 은 Linux 에서 `mail(1)` PATH 에, Windows 에서는
  릴레이 SSH 접근이 필요.

## Pinned Release Baseline

Per-machine analysis reports use the fixed `RELEASE_RUN_IDS` mapping in
`analysis/remote.py`. No candidate ranking or latest-release selection runs
during report generation. The additional `--release-purpose-like` filter may
reject a pinned run but never chooses a replacement. Missing pins, unavailable
data, partial runs, or excluded runs do not fall back to another release.

The pins below were selected on 2026-12-07 through the read-only
`daily_results` MCP API, matching purpose `release 2026.5 sungeunk`.
All candidates use OpenVINO `2026.5.0-23836-f36b4c17f38-releases/2026/5`.
There were two runs per machine; every selected run has the maximum available
valid performance coverage for its machine.

Selection used the lowest geometric mean of normalized measurements on series
shared by both runs: `value / best_value` for latency (`ms`, `s`) and
`best_value / value` for throughput (`FPS`). Series match by model, precision,
input/output tokens, execution mode, and unit. Nonpositive/nonfinite values
were excluded. The `1st-infer` and `2nd-infer` diagnostics were excluded from
ranking to avoid counting the same token work twice, but remain available for
comparison. LNL-04 is an exception: its faster run failed a test and had only 77
valid series, so the successful run with 81 valid series is pinned. PTLH-01's
runs varied substantially, so its faster run is provisional pending a rerun.
Scores are observed performance rankings, not statistical claims; small
differences may be measurement noise.

| Machine | Pinned run ID | Run timestamp | Shared ranking series | Score (lower is better) |
| --- | --- | --- | ---: | ---: |
| ARLH-01 | `71edd23b11715d4c8e60` | 2026-12-04 07:16 | 81 | 1.006264 |
| BMG-02 | `021fc0783063918b118f` | 2026-12-04 07:43 | 73 | 1.002683 |
| LNL-03 | `a199306d1c4a02d29ad2` | 2026-12-04 07:35 | 81 | 1.003099 |
| LNL-04 | `203d9db8aa2526961066` | 2026-12-04 07:56 | 77 | 1.024186 |
| MTL-01 | `78e2c61deb702663374a` | 2026-12-04 08:52 | 73 | 1.004608 |
| PTLH-01 | `cce190f6aba17445b2bd` | 2026-12-04 07:24 | 85 | 1.002182 |
| PTLH-02 | `b20c82e2116f38de1428` | 2026-12-04 07:26 | 85 | 1.002370 |
| RAPTOR-ELLY | `57050609ab211c9b4c32` | 2026-12-04 07:32 | 85 | 1.002028 |
| dg2alderlake | `841309fec8d8207b8dfe` | 2026-12-04 07:33 | 81 | 1.000632 |

New daily series absent from a pinned release retain `n/a` comparisons.
To adopt another release, query and review its candidates once, then explicitly
update both `RELEASE_PURPOSE` and `RELEASE_RUN_IDS` and this selection record.
Existing HTML files are not rewritten automatically.

The HTML header shows independent `Current vs Baseline` and `Current vs Release`
statuses. The baseline status retains its existing daily-history noise gates.
The release status uses the configured percentage threshold (5% by default)
without daily-history noise adjustment: functional failures are RED, any
release-relative performance regression is YELLOW, valid comparisons without
regressions are GREEN, and no valid comparison is GRAY. Disabling the release
comparison hides its status. The existing `overall_status` remains the baseline
status; the additional analysis result field is `release_status`.

The third header status, `Baseline vs Release`, compares the baseline run's
performance directly against the pinned release, using the same percentage
threshold without daily-history noise adjustment. It uses the original baseline
and release series, independent of current-run values or functional failures.
Regressions are YELLOW, valid comparisons without regressions are GREEN, and
missing or incompatible comparisons are GRAY. Disabling release comparisons
hides this badge too. Its analysis result field is `baseline_release_status`.

Focused regression check (in an environment with the daily test dependencies):

```bash
PYTHONPATH=daily python -m pytest -q --dev-only daily/tests/test_analysis_remote.py daily/tests/test_analysis_report.py
```

## Generated Output Quality

Both `daily/run.py` and `scripts/generate_analysis_report.py` inspect generated
outputs and place **Output Quality Checks** between **Failed Tests** and
**Top Regressions**. The table lists warnings and unavailable checks, with
current/baseline/release excerpts or embedded image previews. Output Status and
its counts describe current-output checks only: missing current artifacts remain
UNAVAILABLE, but missing reference artifacts or comparison metadata do not
overwrite a successful current-output inspection. Each comparison has its own
condition label and low-similarity warning. Quality findings are advisory and do
not change performance status badges.

- Text: empty output, replacement/control characters, repeated punctuation
  (12 copies), repeated words/phrases (8 copies), and character 3-gram Jaccard
  IoU after Unicode NFKC, case, and whitespace normalization.
- Images: decode failures, nearly constant/blank or fully transparent output,
  and RGB SSIM on previews bounded to 256 pixels per side. Different original
  dimensions are not silently resized into comparable results.
- Scores compare current output separately with the selected baseline and
  pinned release. Low scores are review warnings, not proof of incorrect output.
  Legitimate stochastic output can differ.
- New benchmark runs retain generated text, iteration identity, and a fingerprint
  of prompt file contents, benchmark entry script, explicit generation options,
  and loaded configuration contents. Image matching also checks recorded image
  dimensions, steps, and batch size. Multimodal inputs without captured media
  fingerprints remain unavailable for similarity comparisons.
- Historical text is recovered from the raw log section belonging to the exact
  test command. Warm-up output stays labeled `warm-up`; it is never relabeled as
  the fastest measured iteration. Old runs lacking input/settings fingerprints
  receive standalone anomaly checks and reference-only similarity scores labeled
  `Unverified conditions`. Known unequal fingerprints are labeled
  `Different conditions`, also reference only. Neither proves a regression under
  identical inputs. Low scores still receive a separate review warning.
  Scores show `Not evaluated` with a specific reason when outputs are missing or comparison cannot be computed
  (for example, incompatible image dimensions or a missing SSIM dependency).
  Do not infer historical prompt contents from today's prompt files.
- Artifacts are loaded by machine and run timestamp from the local archive or
  the configured archive URL, with size limits. Images use the staged
  `daily.<stamp>.image.*.png` copies, not arbitrary original paths from a summary.
  The MCP API remains the source of run selection and performance data.

CLI options on both report entry points:

```text
--output-text-iou-threshold 0.3
--output-image-ssim-threshold 0.9
--output-artifact-base-url http://dg2fizz.ikor.intel.com:8081/daily
```

Thresholds are in [0, 1]. Image inspection requires Pillow and SSIM requires
scikit-image, declared in `daily/requirements-output-quality.txt` and included by
`daily/requirements.txt` so normal benchmark installations also compute SSIM.
Existing benchmark environments must reinstall the daily requirements to pick
up these dependencies; missing dependencies produce unavailable comparisons.
Output Quality Checks combines text and image findings and lists only outputs
whose status is not PASS, even when a PASS output has comparison warnings or
missing reference data. The section is hidden when all inspected outputs pass.
Web and email previews show up to 200 leading text characters or a 128px image
directly, without links or folding. Each result has a full-width preview row below
it, with Current, Baseline, and Release side by side in equal-width table cells.
On screens up to 640px wide, previews stack vertically. Email thumbnails use inline CID attachments;
image-bearing mail requires MIME-capable sendmail delivery (local on Linux or via
the Windows SSH relay). Text is not extracted into separate files. Findings are saved
under `analysis.output_quality` in the daily summary without duplicating preview
data.

## 산출물

모두 `--output-dir` 아래 생성 (기본: `<repo>/output`):

| 파일                                | 용도                                           |
| ----------------------------------- | ---------------------------------------------- |
| `daily.<ts>.raw`                    | 모든 subprocess 출력 통합 raw log              |
| `daily.<ts>.pytest.json`            | pytest-json-report 원본                        |
| `daily.<ts>.summary.json`           | downstream consumer 용 정규화 스키마           |
| `daily.<ts>.report`                 | 사람이 읽는 텍스트 리포트                      |

### `summary.json` 스키마

```json
{
  "schema_version": 1,
  "generated_at": 1713499200.0,
  "duration_sec": 1234.5,
  "meta": {
    "machine": "LNL-03",
    "stamp": "20260421_2234",
    "ov_version": "2026.2.0-21664-ad5d8e0f99b"
  },
  "totals": {"passed": 14, "failed": 0, "error": 0, "skipped": 0, "total": 14},
  "tests": [
    {
      "nodeid": "tests/test_llm_benchmark.py::test_llm_benchmark[llama-2-7b-chat-hf-OV_FP16-4BIT_DEFAULT]",
      "outcome": "passed",
      "duration_sec": 97.3,
      "failure": null,
      "metrics": {
        "test_type": "llm_benchmark",
        "model": "llama-2-7b-chat-hf",
        "precision": "OV_FP16-4BIT_DEFAULT",
        "cmd": "python ... benchmark.py ...",
        "returncode": 0,
        "duration_sec": 97.3,
        "data": [
          {"in_token": 32, "out_token": 256, "perf": [123.4, 45.6], "generated_text": "..."}
        ]
      }
    }
  ],
  "analysis": {
    "overall_status": "green",
    "baseline": {"status": "found", "run_id": "..."},
    "functional": {"total": 14, "passed": 14, "failed": 0, "error": 0, "skipped": 0, "issue_count": 0, "issues": []},
    "performance": {"compared": 40, "improved": 5, "same": 33, "regressed": 2, "unavailable": 0},
    "config_snapshot": {
      "pct_threshold": 0.05,
      "z_threshold": 3.0,
      "noisy_cv_threshold": 0.10,
      "top_regressions": 5,
      "baseline_green_only": false,
      "min_recent_points": 5,
      "min_baseline_points": 7
    }
  }
}
```

- `schema_version`: summary contract 버전. downstream parser는 이 값을 기준으로
  호환성 분기를 할 수 있음.
- `analysis.config_snapshot`: 해당 run의 분석 임계치/게이트 설정 스냅샷.
  재현성 검증(왜 improved/regressed가 나왔는지)에 사용.

## 진행 상태

모든 테스트 포팅 + 백업/메일 완료.

- [x] llm_benchmark           (15 케이스)
- [x] benchmark_app           (2 케이스)
- [x] chat_sample             (1 케이스)
- [x] stable_diffusion_genai  (5 케이스, whisper + flux 포함)
- [x] 백업 / 메일 (`--backup`, `--mail`)
- [ ] end-to-end 검증 후 `scripts/` 제거
