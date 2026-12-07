# Code review cycle 2: Phase 04 runtime cutover, validation and docs (dora 1.2.0)

- Date: 2026-12-06
- Branch: feat/dora-1-2-0-migration @ 67c1411 + uncommitted changes
- Mode: read-only
- Reviewer: evc-code-reviewer
- Previous review: `evc-code-reviewer-261206-0305-phase-04-review.md` (7/10)

## Scope
- **Files reviewed (diff via `git diff HEAD -w --ignore-cr-at-eol`):**
  - `docker/docker-compose.workstation.yml`
  - `CLAUDE.md`
  - `ARCHITECTURE.md`
  - `SETUP_ENVIRONMENT.md`
  - `docker/README.md`
  - `Makefile`
  - `reports/evc-tester-261206-0335-phase-04-reverification.md`
  - `runtime-cutover-report.md` (rows 3, 5, 5b, notes)
  - `BACKLOGS.md` (DORA-00x entries)
- **Cross-checked against:**
  - `orchestra/orchestra-dataflow.yml:227,350,359` and `rover-kiwi/rover-kiwi-dataflow.yml:151,279`.
  - `docker/docker-compose.yml:58,64,122,146`.
  - dora 1.2.0 sources: `dora-cli-1.2.0/src/env_overrides.rs:1-20,156-166`, `src/command/start/mod.rs:202-287`, `dora-message-1.2.0/src/descriptor.rs:1790-1804` and `dora-core-1.2.0/src/descriptor/mod.rs:532-545`.
  - `dora start --help`.
- **Plan files:** not updated, because this assignment allows writing this report only.

## Overall
Score **8/10** (up from 7).
- All cycle-1 Medium and Low doc/config items are fixed or explicitly deferred.
- The compose config renders cleanly. The rover `group_add` is gone, and the Podman-unsupported note and UID-1000 assumption are stated.
- The Makefile `status` target and the README status row are consistent.
- The fixes introduced two new doc defects:
  1. Medium: the new CLAUDE.md prerequisite says `dora start --env` overrides repo variables. For this repo's YAML that is wrong under dora 1.2.0 semantics.
  2. Low: a garbled sentence in `docker/README.md`.
- The cycle-1 High items are still deferred and have no backlog record.

## Cycle-1 finding status
| # | Cycle-1 finding | Status | Evidence |
|---|---|---|---|
| H1 | web_bridge `0.0.0.0` + default creds | Deferred (code). The CLAUDE.md:196 doc contradiction is fixed. | CLAUDE.md now says `true` in the dataflow and `false` in base compose, with an advice line. The `WORKSTATION_ALLOW_DEFAULT_CREDENTIALS` default is still `true` (`docker-compose.workstation.yml:21,39`), and the rendered config shows ADC=true and BIND=0.0.0.0 for both services. No BACKLOGS entry, see W3. |
| H2 | Phase acceptance deviations (servo, benchmark, UI/STT, real rig) | Deferred, pending user sign-off | The re-test reports 46/49 with 3 known deviations. No servo assertion was added. |
| M3 | UID 1000 wording | Fixed | `docker-compose.workstation.yml:5-8`, `docker/README.md:49-52,177-179` |
| M4 | Podman regression undocumented | Fixed, as documented Docker-only | `docker/README.md:8-11`. Line 6 is kept as a historical Phase 10 statement, which is acceptable. |
| M5 | Stale status text | Fixed | `Makefile:52`, `docker/README.md:333`, `CLAUDE.md:52`. `make -n status` shows two `docker ps -a` lines. |
| M6 | Native prereqs missing | Fixed, but one bullet is inaccurate | `CLAUDE.md:35-40`. See W1. |
| M7 | Multicast lever scope | `dora down` part fixed. Docker check deferred, acceptable. | `CLAUDE.md:36`. The Docker `dora run` path is still covered only by the upstream `disable_multicast = !has_dynamic_nodes` default. |
| M8 | Stale tester matrix | Fixed (superseded) | The new re-verification report post-dates the cutover report. |
| L9 | Redundant rover `group_add` | Fixed (removed) | Rendered config: rover `group_add` is None and `privileged` is true. `docker/README.md:187-188` states why. |
| L10 | `make status` hides stopped containers | Fixed | `Makefile:209,212` use `docker ps -a`. |
| L11 | ARCHITECTURE `deployments/` paths | Fixed | `ARCHITECTURE.md:275-292`. The stale `cd /home/loidinh/ws/robo-rover-dora` (272, 285) is pre-existing, see S2. |
| L12 | Blank line removed before fence | Not fixed (nit) | `docker/README.md:38-39` |
| L13 | Absolute paths and PIDs in reports | Accepted | Internal reports |
| L14 | Exec bits / mode 777 | Deferred (pre-existing, out of scope) | n/a |

## Critical issues
None.

## Warnings
**W1 (Medium, new): `CLAUDE.md:38` (+ `:39`). The `dora start --env` advice is wrong for this repo's variables.**

How dora 1.2.0 handles these values:
- The CLI reads the YAML (`start/mod.rs:212` `Descriptor::blocking_read`). Each string env value goes through `shellexpand` against the **`dora start` process env** (`dora-message descriptor.rs:1790-1804`).
- `--env` is merged into the *dataflow-level* `env:` (`env_overrides.rs:156-166`). Node-level `env:` wins on conflict (`env_overrides.rs:12-15`, `dora-core mod.rs:540-543`, `dora start --help`).

What this means here:
- Every override in this repo is a node-level `${VAR:-default}` reference. Examples: `RECORDING_ROOT` (`orchestra-dataflow.yml:227`), `BRIDGE_ZENOH_CONFIG: ${ROVER_ZENOH_CONFIG:-…}` (`rover-kiwi-dataflow.yml:279`), `ROVER_ORT_DYLIB_PATH` (`:151`).
- So `--env RECORDING_ROOT=/x` is silently overridden by the node value, which was already expanded to `/home/robo-fleet-recordings`.
- `--env ROVER_ZENOH_CONFIG=…` only adds an unused variable.
- What actually works is setting the variable in the shell that runs `dora start` (`export VAR=…` or `VAR=… dora start …`).
- The cutover run (report row 5 and line 53) set `RECORDING_ROOT=…` *and* `--env`. The shell value is what made it work, so the "verified" claim does not isolate `--env`.

Proposed fix, CLAUDE.md:38:
```
- Dataflow YAML `${VAR:-default}` references expand from the `dora start` shell env (export or prefix,
  e.g. `RECORDING_ROOT=/home/$USER/robo-fleet-recordings dora start …`); `dora start --env` only sets
  vars the YAML does not already define per node (node-level `env:` wins).
```
Also say "set `ROVER_ZENOH_CONFIG` in the `dora start` shell" on line 39.

Confidence: high from source reading. Not runtime-confirmed, because `dora start` is forbidden in this review. A 1-line check during the next native run would close it: `tr '\0' '\n' </proc/<web_bridge pid>/environ | grep RECORDING_ROOT` with `--env` only.

**W2 (Low, new): `docker/README.md:61-62`. Garbled sentence.**
- The text reads "Set the Docker user runtime directory first." followed by the leftover "Docker-compatible CLI; set its user runtime directory first."
- Fix: delete the line 62 fragment up to the "Compose still" continuation.

**W3 (Medium, carried from cycle-1 action 2): no backlog record for the deferred risks.**
- `BACKLOGS.md` has no entry for web_bridge bind/default-creds hardening (H1).
- It has no entry for vision worker p50 99 ms / YOLO 72 ms against the <5 ms budget.
- The phase file Risks section (`phase-04-*.md:142`) requires a follow-up backlog item when tracking p50 ≥ 5 ms.
- Deferral is fine, but it should be recorded. The phase constraint at `phase-04-*.md:65` forbids only *editing history entries*; adding new DORA-009/010 entries is allowed.

**W4 (Low): `BACKLOGS.md:974-985` DORA-002 "Add a Docker Engine workstation overlay" is now stale.**
- The workstation overlay itself became Docker-only, and it uses no `group_add`.
- The follow-up is now the inverse: an optional Podman overlay (`userns_mode: keep-id`, `group_add: [keep-groups]`).
- Mark DORA-002 done or superseded via a new entry, and note the Podman option.

## Suggestions
- S1: `docker-compose.workstation.yml:21,39` still default `WORKSTATION_ALLOW_DEFAULT_CREDENTIALS` to `true` on host networking. This is pre-existing. Fold it into the W3 backlog item rather than changing it in Phase 04.
- S2: `ARCHITECTURE.md:272,285` use `cd /home/loidinh/ws/robo-rover-dora`, a stale personal path (pre-existing). Replace it with the repo root in a later docs pass. These blocks also lack the `dora down` note that CLAUDE.md:36 has. Optional.
- S3: `docker/README.md:38`: restore the blank line before the ```bash fence (cycle-1 L12).
- S4: Optional hint next to CLAUDE.md:36 for checking the lever took effect: `tr '\0' '\n' </proc/$(pgrep -f 'dora daemon')/environ | grep MULTICAST`.

## Positive
- Compose overlay is minimal. The rendered config confirms the intent:
  - orchestra: no `user`, no `userns_mode`, host net;
  - rover: privileged, no `group_add`.
- Podman support is dropped explicitly (`docker/README.md:8-11`) instead of silently.
- The ORT bullet (`CLAUDE.md:40`) matches cutover row 3 exactly: `ort` 1.16.3 crate, `models/.runtime/onnxruntime-linux-x64-1.16.3/lib` exists, and `libonnxruntime.so` is present.
- `make up-mongodb` exists (`Makefile:146`), and `dora down` and the multicast scope are accurate per the cutover report (row 5b) and the dora source.
- The ALLOW_DEFAULT_CREDENTIALS doc now matches the YAML and the base compose, and adds an exposure warning.
- The CRLF/LF mix is still preserved. The `-w --ignore-cr-at-eol` diff shows only intended content.

## Recommended actions
1. Fix CLAUDE.md:38-39 env-override wording (W1). Optionally confirm at runtime during the next native run.
2. Remove the garbled README:62 fragment (W2).
3. Add BACKLOGS entries for web_bridge bind/default-creds hardening and vision latency ≥5 ms, and update DORA-002 (W3, W4).
4. User sign-off on the Phase 04 acceptance deviations (H2) before marking the phase DONE.

## Validation commands
| Command | Result |
|---|---|
| `git status --short`; `git diff HEAD --stat`; `git diff HEAD -w --ignore-cr-at-eol` (6 files) | 6 modified files plus reports. Content reviewed. |
| `docker compose -f docker/docker-compose.yml -f docker/docker-compose.workstation.yml --profile mongodb --profile orchestra --profile rover-kiwi config --format json` (XDG_RUNTIME_DIR, HOST_RECORDING_PATH set) | Exit 0, with only the obsolete `version` warning. orchestra: user/userns/group_add none, host net, ADC=true, BIND=0.0.0.0. rover-kiwi: privileged=true, group_add none, host net, ADC=true, BIND=0.0.0.0. |
| `make -n status` | Two `docker ps -a --filter … --format` lines. OK. |
| `dora validate` on orchestra and rover-kiwi YAML | Both rc=0 |
| `dora start --help`, `dora up --help`, `dora down --help` (dora-cli 1.2.0) | `--env` merges into dataflow-level env, and node-level wins |
| dora 1.2.0 source read (env_overrides.rs, start/mod.rs, descriptor.rs, core mod.rs `merge_env`) | Confirms CLI-side `${}` expansion and node > `--env` > global (W1) |
| `grep` of `Cargo.lock` for ort; `ls models/.runtime` | ort 1.16.3; `onnxruntime-linux-x64-1.16.3/lib/libonnxruntime.so` present |
| `grep` of BACKLOGS.md for cred, bind, latency, p50, DORA-0 | No entries for H1 or the latency risk. DORA-002 is stale. |
| `grep -n -i podman docker/README.md CLAUDE.md` | Only the historical line 6 and the new unsupported note at 8-11 |

Not run (constraint): `dora up/start`, `docker compose up`, `cargo build`, live `make status`.

## Unresolved questions
1. Can the next native run confirm W1 empirically (`--env` only, no shell export), or should the wording just be corrected now from the source evidence?
2. Does the user sign off on closing Phase 04 with the servo, benchmark, UI/STT and real-rig deviations?
3. Who adds the BACKLOGS entries (web_bridge hardening, vision latency, DORA-002 update)? Phase 04's allowed_files may not include BACKLOGS.md.
4. Is rover `100.91.26.60:7447` the intended real-rig endpoint (still open from cycle 1)?
