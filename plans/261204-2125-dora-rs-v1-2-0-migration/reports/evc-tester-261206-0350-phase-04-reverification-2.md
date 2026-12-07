# Phase 04 re-verification 2

## Scope and authority

- Operation: `run`; read-only verification of Phase 04 review-fix cycle 2. Only authorized write: this report.
- Host/runtime: Linux amd64, Docker Engine 29 rootful, `dora-cli 1.2.0`; no stack started. Environment used for Compose checks: `XDG_RUNTIME_DIR=/run/user/1000`, `HOST_RECORDING_PATH=/home/loidinh/robo-fleet-recordings`.
- Loaded `/home/loidinh/.omp/agent/skills/test/references/test-principles.md` and `code-validation.md`, plus active test skill and repo guidance. No source, test, CI, dataflow or config edits; no install/chmod/commit. No browser/native E2E repeated.
- Risk → evidence: compose compatibility/interpolation → Compose `config`; doc drift → stated greps and CLI help; malformed YAML → `dora validate`; report/acceptance completeness → current Phase 04 report, TSV artifacts and acceptance matrix. No permanent tests needed for these operational/doc checks.

## Results

**67/70 assertions passed/accepted** (met-with-deviation counted as accepted); 3 failed/not met. Check 2c exact failure and runtime acceptance gaps remain below.

### 1. Compose — 6/6 PASS

- Workstation overlay and base-only `docker compose ... config --quiet`: exit 0 each; Compose emitted only obsolete `version` attribute warning.
- `grep -nE 'keep-id|keep-groups' docker/docker-compose.workstation.yml docker/README.md CLAUDE.md`: exit 1, no matches.
- Effective overlay config: rover `group_add=null`, `privileged=true`; orchestra `userns_mode=null`; all assertions true.
- First field-extraction attempt captured stderr together with JSON; `jq: parse error: Invalid literal at line 1, column 6`. Retry piped stdout only to jq and passed; Compose config itself exited 0 both attempts.

### 2. Documentation — 13/14 PASS

- `CLAUDE.md` native prerequisite bullet states shell expansion for node-level `${VAR:-default}` and node `env:` wins over `--env`; `dora start --help` says node-level `env:` entries win on conflict and lists `--env`. Match: PASS.
- `grep -n 'Docker-compatible CLI; set its' docker/README.md`: no matches; exit 1, PASS.
- **FAIL:** `grep -n robo-rover-dora ARCHITECTURE.md` → `63:robo-rover-dora/` (exit 0); expected no match. Match is in directory-structure tree.
- `git diff HEAD -- BACKLOGS.md`: additions are DORA-009/010/011 plus replacement footer; existing entries unchanged. Footer reports 48 items / 11 Dora migration follow-ups. PASS.
- `grep -n 'deployments/' ARCHITECTURE.md`: no matches; exit 1, PASS.
- `CLAUDE.md` has Native prerequisites bullets; credential note distinguishes `true` in orchestra YAML from `false` in Docker Compose; no blanket `(false)` default claim. PASS.
- `dora start --help` includes `--env <KEY=VALUE>` and node-level precedence. PASS.
- Required `rg -n 'dora logs <dataflow-name> <node|dora-cli --version 0\.5|cargo install dora-cli --locked|rust:1\.88|1\.88\.0' CLAUDE.md ARCHITECTURE.md README.md SETUP_ENVIRONMENT.md docker/README.md docs`: no matches, exit 1; PASS.
- `grep -n 'dora list' Makefile`: no matches, exit 1; PASS.
- `grep -n nasm SETUP_ENVIRONMENT.md` → line 10 apt install list; PASS.
- `grep -n 'DORA_ZENOH_MULTICAST=off' CLAUDE.md ARCHITECTURE.md`: run commands present in both; PASS.

### 3. Makefile — 3/3 PASS

- `make status`: exit 0; two container sections, no rows (stack down).
- `make -n status`: includes `docker ps -a --filter name=robo-orchestra` and `...name=robo-rover-kiwi`.
- `make help`: exit 0; help rendered with mixed line endings.

### 4. Line endings — 10/10 PASS

For ARCHITECTURE.md, CLAUDE.md, Makefile, SETUP_ENVIRONMENT.md, docker/README.md: `git diff --numstat HEAD` equaled `git diff -w --ignore-cr-at-eol --numstat HEAD`; each current `file` EOL description matched `git show HEAD:<file> | file -`. No EOL-only churn.

### 5. Dataflows — 3/3 PASS

- `dora validate orchestra/orchestra-dataflow.yml`: exit 0; wiring/config/types OK.
- `dora validate rover-kiwi/rover-kiwi-dataflow.yml`: exit 0; wiring/config/types OK.
- `dora validate rover-kiwi/rover-kiwi-direct-dataflow.yml`: exit 0; wiring/config/types OK.

### 6. Report and acceptance matrix — 28/30 PASS or met-with-deviation

- Current `runtime-cutover-report.md` includes evidence rows 1–10, including 5b; states Zenoh 1.10.2, lockstep cutover and rollback, and W1 compression check (both bridge configs default compression off). PASS.
- `after-1-2/preflight.tsv` (461 bytes) and `video-pipeline.tsv` (1205 bytes) exist and are non-empty. PASS.
- Runtime acceptance bullets:
  1. Three dataflow validations: **met** (row 4).
  2. Only bridge PIDs on `:7447` and both bridge configs clean under Zenoh 1.10: **met-with-deviation** (row 5b; approved `DORA_ZENOH_MULTICAST=off` lever required; default run had 36 rows / 17 process identities).
  3. Native E2E plus local autonomy after Orchestra stop: **not met** (rows 5–6; video/detections/STOP reached Rover and camera/vision continued, but servo telemetry/command consumption/output was not evidenced).
  4. Zero `Ignoring output` across node logs: **not met** (row 7 partial; Rover had no matches, Orchestra logs unavailable).
  5. Informational 1.2 video benchmark executed and numbers recorded: **met-with-deviation** (row 8; existing camera-only TSV data and tracking log metrics recorded, but `v4l2-ctl` unavailable and no fresh tracked benchmark TSV).
  6. Docker stack healthy with no specified errors: **met** (row 9; prior run healthy; not repeated).
  7. Every step/evidence and lockstep cutover/rollback in report: **met** (row 10 and report disposition).
- Docs acceptance bullets:
  1. No obsolete CLI/Rust references: **met** (check 2).
  2. No `dora list`; `make status` prints container status: **met** (check 3).
  3. `nasm` in apt list: **met** (check 2).

### 7. Final sanity — 4/4 PASS

- `pgrep -a dora`: empty (exit 1); no running `robo-*` containers; `env | grep -c '^ZENOH_CONFIG='` → 0.
- `git status --short` showed only the listed Phase 04 docs/config and reports, including the prior code-review, tester, merge-risk, runtime and TSV artifacts; no unexpected paths. Glean-hub containers were not touched.

## Disposition and unresolved questions

Runtime E2E, full log absence, and complete benchmark evidence remain partial/not met as detailed in acceptance matrix; do not infer them from this re-verification. `ARCHITECTURE.md:63` remains a docs grep failure; no repair authorized.

Unresolved questions from current cutover report: Is Rover's configured `100.91.26.60:7447` endpoint intentional for the remote rig? What authorized change constrains native web-bridge `0.0.0.0:3030` exposure before another default-credential window? Did the visual-servo controller consume tracking telemetry or emit output after Orchestra stopped? Is `v4l2-ctl` available for the camera-mode preflight and a fresh tracked benchmark TSV?
