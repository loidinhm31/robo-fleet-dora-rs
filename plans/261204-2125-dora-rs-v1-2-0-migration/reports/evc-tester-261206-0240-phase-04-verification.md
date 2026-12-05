# Phase 04 scoped verification — 2026-12-06

## Request and authority

- Operation: `run`; Phase 04 checks 1–7 from the assignment. Read-only repository/runtime inspection; only this report was authorized for writing. No source/test edits, package installs, Docker/Dora starts, commits, or interaction with `glean-hub-*`.
- Environment: Linux amd64, rootful Docker Engine; `XDG_RUNTIME_DIR=/run/user/1000`, `HOST_RECORDING_PATH=/home/loidinh/robo-fleet-recordings` for Compose checks.
- Loaded policy/procedure: `/home/loidinh/.agents/skills/test/SKILL.md`, `references/test-principles.md`, `references/code-validation.md`.
- Risk map: docs/Makefile/Compose contract → stale CLI refs, invalid interpolation/override, incorrect status command, and EOL churn. Dataflow contract → strict Dora YAML validation. Existing test suites do not cover these doc/config/runtime boundaries; the requested CLI/config outputs are the oracle. No new tests justified. No stack-start or full E2E retest authorized; prior E2E evidence is audited in the cutover report.

## Results

**40/40 verification assertions PASS.** Check 6 verifies report completeness and acceptance crosswalk presence; acceptance outcomes below are not all met. No executed check failed. Expected no-match grep/rg commands returned 1 and were treated as success.

### 1. Compose — 6/6 PASS

- Workstation overlay `docker compose -f docker/docker-compose.yml -f docker/docker-compose.workstation.yml --profile mongodb --profile orchestra --profile rover-kiwi config --quiet`: exit 0.
- Base-only Compose with the same profiles: exit 0.
- `grep -nE 'keep-id|keep-groups' docker/docker-compose.workstation.yml docker/README.md CLAUDE.md`: no matches (grep exit 1).
- Rendered JSON: `rover_group_add=["29","44","992"]`; `orchestra_has_userns_mode=false`.
- With `AUDIO_GID=63`: rendered rover groups `['63','44','992']`.
- Compose emitted only the existing obsolete `version` attribute warning.

### 2. Docs acceptance — 4/4 PASS

- Requested stale-reference `rg` over docs: no matches (exit 1).
- `grep -n 'dora list' Makefile`: no matches (exit 1).
- `SETUP_ENVIRONMENT.md:10` includes `nasm`.
- `DORA_ZENOH_MULTICAST=off` appears in CLAUDE.md run commands (lines 29, 32) and ARCHITECTURE.md (278, 291).

### 3. Makefile — 4/4 PASS

- `make status`: exit 0; both Orchestra and Rover-Kiwi sections printed; no container rows.
- `make -n status`: exit 0; shows `docker ps --filter name=robo-orchestra` and `docker ps --filter name=robo-rover-kiwi` commands.
- `make help`: exit 0; Makefile parsed and help rendered.

### 4. Line endings — 10/10 PASS

For each file, `git diff --numstat HEAD -- <file>` equaled `git diff -w --ignore-cr-at-eol --numstat HEAD -- <file>`; `file` descriptions for working tree and `git show HEAD:<file> | file -` matched:

| File | Numstat / ignore-CR numstat | EOL description comparison |
|---|---|---|
| `ARCHITECTURE.md` | `4 4` / `4 4` | Same: UTF-8, mixed CRLF/LF |
| `CLAUDE.md` | `6 4` / `6 4` | Same: UTF-8, mixed CRLF/LF |
| `Makefile` | `5 5` / `5 5` | Same: UTF-8, mixed CRLF/LF |
| `SETUP_ENVIRONMENT.md` | `1 1` / `1 1` | Same: ASCII; no explicit terminator marker |
| `docker/README.md` | `16 12` / `16 12` | Same: UTF-8; no explicit terminator marker |

### 5. Dataflows — 3/3 PASS

- `dora validate orchestra/orchestra-dataflow.yml`: exit 0; wiring, descriptor config, type annotations OK.
- `dora validate rover-kiwi/rover-kiwi-dataflow.yml`: exit 0; same checks OK.
- `dora validate rover-kiwi/rover-kiwi-direct-dataflow.yml`: exit 0; same checks OK.
- Validation only; did not run `dora up` or `dora start`.

### 6. Report completeness — 9/9 PASS

- `reports/runtime-cutover-report.md` has evidence rows for steps 1–10, including 5b.
- Records `zenoh`, `zenoh-config`, and `zenoh-transport` 1.10.2; states cutover and rollback are lockstep across both machines; records W1 compression OFF and why.
- `reports/after-1-2/preflight.tsv` exists, 461 bytes; `video-pipeline.tsv` exists, 1,205 bytes.
- Both task acceptance lists cross-checked below. Some runtime criteria remain partial/not established, as distinguished from this report-completeness check passing.

#### Acceptance matrix

| Task | Acceptance bullet | Disposition and evidence |
|---|---|---|
| Runtime | Three `dora validate` commands exit 0 | **Met** — this run, check 5; cutover report row 4. |
| Runtime | Only two bridge PIDs on `:7447`; both bridge configs load cleanly under Zenoh 1.10 | **Met with deviation** — row 5b proves the two-bridge socket result with multicast off; report has no explicit expected-config-load / no-parse-warning log evidence. |
| Runtime | Native start + video, detections, command; rover continues after Orchestra stop | **Met with deviation** — row 6 records 115 video frames, 149 detections, camera/vision continued; no rover-command observation and servo output/consumption unobserved. |
| Runtime | Zero `Ignoring output` lines | **Met with deviation** — row 7 retry lists zero matches for all named Orchestra/Rover nodes; initial attempt lacked Orchestra logs and row remains PARTIAL. |
| Runtime | 1.2 benchmark executed and numbers in `after-1-2` | **Met with deviation** — row 8 records tracking metrics and existing TSV metrics; benchmark preflight lacked `v4l2-ctl`, no fresh TSV. |
| Runtime | Workstation Compose healthy; no build/address-in-use errors | **Met** — row 9 records all three services healthy and zero listed errors. |
| Runtime | Report records every step/evidence and lockstep cutover/rollback | **Met** — rows 1–10/5b and lockstep statement. |
| Docs | No stale CLI/Rust references from required `rg` | **Met** — check 2, no matches. |
| Docs | No `dora list`; `make status` prints container status | **Met** — check 2 and check 3. |
| Docs | apt package list includes `nasm` | **Met** — check 2. |

### 7. Sanity — 4/4 PASS

- `pgrep -a dora`: no processes (exit 1).
- `docker ps --format '{{.Names}}' | grep '^robo-'`: no running `robo-*` containers (grep exit 1).
- `env | grep -c '^ZENOH_CONFIG='`: count 0 (grep pipeline status 1 due to no match).
- `git status --short`: only assigned paths: `ARCHITECTURE.md`, `CLAUDE.md`, `Makefile`, `SETUP_ENVIRONMENT.md`, `docker/README.md`, `docker/docker-compose.workstation.yml`, `reports/evc-docs-manager-261206-phase-04-docs-update.md`, `reports/after-1-2/`, and `reports/runtime-cutover-report.md` under the Phase 04 plan directory.

## Disposition and remaining risk

Scoped verification commands passed. Phase 04 runtime acceptance is not fully established: report rows 6–8 are partial, and row 5b lacks explicit bridge config-load/parse-warning evidence. No live Docker/Dora E2E was repeated under this read-only scope. No test coverage percentage or performance measurement was generated by this verification run.

## Unresolved questions

1. Is Rover's configured `100.91.26.60:7447` endpoint intentional for the actual remote rig?
2. What authorized configuration constrains Orchestra's native web bridge from binding `0.0.0.0` before another default-credential test window?
3. Does `visual-servo-controller` consume tracking telemetry and produce output after Orchestra stops? Existing report only proves camera/vision worker continuation.
4. Is `v4l2-ctl` available for a complete fresh benchmark/preflight TSV?