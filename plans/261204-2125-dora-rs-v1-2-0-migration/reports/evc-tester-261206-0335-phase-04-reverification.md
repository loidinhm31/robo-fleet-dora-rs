# Phase 04 re-verification — 2026-12-06

## Request, authority, environment

- Operation: `run`; checks 1–7 from the assignment. Read-only repository/runtime inspection; only this report was authorized for writing. No source/test edits, package installs, Compose up/down, Dora up/start, commits, or `glean-hub-*` interaction.
- Environment: Linux amd64, rootful Docker Engine; `XDG_RUNTIME_DIR=/run/user/1000`, `HOST_RECORDING_PATH=/home/loidinh/robo-fleet-recordings` for Compose checks; dora-cli 1.2.0.
- Loaded policy/procedure: `/home/loidinh/.agents/skills/test/SKILL.md`, `references/test-principles.md`, `references/code-validation.md`.
- Risk map: Compose overlay behavior → rendered configuration and `config --quiet`; docs contract → required grep/CLI output; Makefile → actual status/dry-run/help; EOL churn → numstat and `file` comparison; dataflow schema → `dora validate`; runtime acceptance → current cutover report and TSV evidence. No test-suite coverage applies to docs/config/report boundaries; requested CLIs and explicit criteria are the oracle. No added tests justified. No live E2E or new benchmark execution authorized.

## Results

**46/49 assertions PASS; 3 acceptance bullets met with deviation; 0 outright command/assertion failures.** Check 6's three deviations count as non-PASS. Expected no-match grep/rg/pgrep commands returned exit 1 and were interpreted by their output/count as requested.

### 1. Compose — 6/6 PASS

- Workstation overlay `docker compose -f docker/docker-compose.yml -f docker/docker-compose.workstation.yml --profile mongodb --profile orchestra --profile rover-kiwi config --quiet`: exit 0.
- Base-only Compose with the same profiles: exit 0.
- `grep -nE 'keep-id|keep-groups' docker/docker-compose.workstation.yml docker/README.md CLAUDE.md`: no output, exit 1 (expected).
- Rendered overlay JSON assertions: rover has no `group_add` and `privileged: true` (`jq` → `true`, exit 0); orchestra has no `userns_mode` (`jq` → `true`, exit 0).
- Both Compose invocations emitted only the existing obsolete `version` attribute warning.

### 2. Docs acceptance — 7/7 PASS

- Required stale-reference `rg` over CLAUDE.md, ARCHITECTURE.md, README.md, SETUP_ENVIRONMENT.md, docker/README.md and docs: no matches, exit 1 (expected).
- `grep -n 'dora list' Makefile`: no matches, exit 1 (expected).
- `SETUP_ENVIRONMENT.md:10` includes `nasm`.
- `DORA_ZENOH_MULTICAST=off` appears in CLAUDE.md run commands at lines 29 and 32 and ARCHITECTURE.md at 278 and 291.
- CLAUDE.md `Native prerequisites` bullets at lines 35–40 include `dora down`, MongoDB/RECORDING_ROOT, `dora start --env`, single-host Zenoh endpoint, and ORT build workaround.
- CLAUDE.md line 196 now distinguishes `ALLOW_DEFAULT_CREDENTIALS=true` in orchestra dataflow from `false` in Docker Compose and says to set `false` outside local testing.
- `dora start --help | grep -n -- '--env'`: option shown at line 51; exit 0.

### 3. Makefile — 3/3 PASS

- `make status`: exit 0; Orchestra Container and Rover-Kiwi Container sections printed, no rows (stack down).
- `make -n status`: exit 0; exactly the expected `docker ps -a --filter name=robo-orchestra --format '{{.Names}}\t{{.Status}}'` and `docker ps -a --filter name=robo-rover-kiwi --format '{{.Names}}\t{{.Status}}'` lines.
- `make help`: exit 0; help rendered, Makefile parsed.

### 4. Line endings — 10/10 PASS

For each file, `git diff --numstat HEAD -- <file>` equaled `git diff -w --ignore-cr-at-eol --numstat HEAD -- <file>`; `file -b <file>` and `git show HEAD:<file> | file -b -` reported the same EOL style.

| File | Numstat / ignore-CR numstat | EOL comparison |
|---|---:|---|
| `ARCHITECTURE.md` | `8 8` / `8 8` | Both UTF-8, mixed CRLF/LF |
| `CLAUDE.md` | `14 5` / `14 5` | Both UTF-8, mixed CRLF/LF |
| `Makefile` | `6 6` / `6 6` | Both UTF-8, mixed CRLF/LF |
| `SETUP_ENVIRONMENT.md` | `1 1` / `1 1` | Both ASCII; no explicit terminator marker |
| `docker/README.md` | `24 15` / `24 15` | Both UTF-8; no explicit terminator marker |

### 5. Dataflows — 3/3 PASS

- `dora validate orchestra/orchestra-dataflow.yml`: exit 0; input/output wiring, descriptor config, type annotations OK.
- `dora validate rover-kiwi/rover-kiwi-dataflow.yml`: exit 0; same.
- `dora validate rover-kiwi/rover-kiwi-direct-dataflow.yml`: exit 0; same.
- Validation only; no Dora daemon/dataflow started.

### 6. Report completeness and acceptance crosswalk — 13/16 PASS

- Current `reports/runtime-cutover-report.md` has evidence rows for 1–10 including 5b (1/1).
- Records `zenoh`, `zenoh-config`, `zenoh-transport` 1.10.2 (1/1); lockstep cutover and rollback (1/1); W1 compression-off check and basis (1/1).
- `reports/after-1-2/preflight.tsv` exists, non-empty (461 bytes); `video-pipeline.tsv` exists, non-empty (1,205 bytes) (2/2).
- Refreshed acceptance matrix below, checked against the current report (7 met; 3 met with deviation).

| Task | Acceptance bullet | Current disposition and evidence |
|---|---|---|
| Runtime | Three `dora validate` commands exit 0 | **Met** — this run, check 5; report row 4. |
| Runtime | Only two bridge PIDs on `:7447`; both bridge configs load cleanly under Zenoh 1.10 | **Met** — row 5b now records both config paths loaded, zero parse-warning/error matches, and only two bridge PIDs with multicast off. The earlier default run had extra node sockets; approved multicast-off run is the passing result. |
| Runtime | Native start + video, detections, command; rover continues after Orchestra stop | **Met with deviation** — row 6 records video/detections and `rover_command` STOP logged twice by `rover-controller`; camera and vision worker continued after Orchestra stopped. Servo telemetry/command output or message consumption remained unobserved. |
| Runtime | Zero `Ignoring output` lines | **Met with deviation** — row 7 retry lists zero matches for all named Orchestra/Rover nodes; first attempt lacked Orchestra logs and row remains PARTIAL. |
| Runtime | 1.2 benchmark executed and numbers recorded in `after-1-2` | **Met with deviation** — row 8 and existing TSVs contain capture metrics; preflight lacked `v4l2-ctl`, no fresh TSV was produced, and the TSV's capture rows had tracking disabled. |
| Runtime | Workstation Compose healthy; no build/address-in-use errors | **Met** — row 9 records all three services healthy and zero listed errors. |
| Runtime | Report records every step/evidence and lockstep cutover/rollback | **Met** — rows 1–10/5b and lockstep/rollback statement. |
| Docs | No stale CLI/Rust references from required `rg` | **Met** — this run, check 2; no matches. |
| Docs | No `dora list`; `make status` prints container status | **Met** — this run, checks 2 and 3; no `dora list`, status sections and Docker commands observed. |
| Docs | Apt package list includes `nasm` | **Met** — this run, check 2. |

### 7. Sanity — 4/4 PASS

- `pgrep -a dora`: no output, exit 1 (expected; no Dora process).
- `docker ps --filter name=robo- --format '{{.Names}} {{.Status}}'`: no rows, exit 0 (no running `robo-*` container). No `glean-hub-*` container was queried or touched.
- `env | grep -c '^ZENOH_CONFIG='`: output `0`; grep pipeline exit 1 due to no match (expected).
- `git status --short` showed only the listed Phase 04 docs/config edits and reports/artifacts: ARCHITECTURE.md, CLAUDE.md, Makefile, SETUP_ENVIRONMENT.md, docker/README.md, docker/docker-compose.workstation.yml; docs-manager report, after-1-2 directory, runtime-cutover report, code-review report, prior tester report, and merge-risk report. No Rust source/dataflow edits. Captured before this authorized report was written.

## Disposition and remaining risk

All requested read-only commands completed. Compose config, docs, Makefile, line-ending, dataflow validation, and sanity assertions passed. Runtime acceptance is not fully established: current cutover report rows 6–8 remain partial; no live E2E, Docker stack startup, or fresh benchmark was repeated in this scope. Compose still reports the existing obsolete `version` warning. No coverage percentage or performance measurement was generated by this verification run.

## Unresolved questions

1. Is Rover's configured `100.91.26.60:7447` endpoint intentional for the remote rig?
2. What authorized change constrains Orchestra's native web bridge from binding `0.0.0.0` before another default-credential test window?
3. Does `visual-servo-controller` consume tracking telemetry and produce output after Orchestra stops?
4. Is `v4l2-ctl` available for a complete fresh benchmark/preflight TSV?
