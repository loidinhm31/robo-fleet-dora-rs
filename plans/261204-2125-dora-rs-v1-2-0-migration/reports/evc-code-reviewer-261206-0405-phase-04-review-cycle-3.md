# Code review cycle 3 (final): Phase 04 runtime cutover, validation and docs (dora 1.2.0)

- Date: 2026-12-06
- Branch: feat/dora-1-2-0-migration @ 67c1411 + uncommitted changes
- Mode: read-only
- Reviewer: evc-code-reviewer
- Previous reviews:
  - cycle 1: `evc-code-reviewer-261206-0305-phase-04-review.md` (7/10)
  - cycle 2: `evc-code-reviewer-261206-0340-phase-04-review-cycle-2.md` (8/10)

## Scope
- **Files reviewed (`git diff HEAD -w --ignore-cr-at-eol`):**
  - `CLAUDE.md`
  - `ARCHITECTURE.md`
  - `BACKLOGS.md`
  - `docker/README.md`
  - `docker/docker-compose.workstation.yml`
  - `Makefile`
  - `SETUP_ENVIRONMENT.md`
  - `reports/runtime-cutover-report.md`
  - `reports/evc-tester-261206-0350-phase-04-reverification-2.md`
- **Cross-checked against:**
  - `orchestra/orchestra-dataflow.yml:92,227,350,359` and `rover-kiwi/rover-kiwi-dataflow.yml:151,279`.
  - dora 1.2.0 source: `dora-message-1.2.0/src/descriptor.rs:1790-1804` (`expand_env_value` → `shellexpand` with `std::env::var` of the reading process) and `dora-cli-1.2.0/src/command/start/mod.rs:202-221` (`prepare_descriptor` → `Descriptor::blocking_read` in the CLI).
  - `dora start --help`.
  - Phase file lines 65, 105-118 and 141-142.
- **Plan files:** not updated, because this assignment allows writing this report only.

## Overall
Score **9/10** (up from 8).
- All cycle-2 warnings W1-W4 and suggestions S2 and S3 are fixed.
- No new correctness or security defects were introduced.
- There are no line-ending regressions.
- The compose config renders as intended.
- The remaining items are runtime acceptance deviations and deferred, backlogged hardening, which need user sign-off.
- Neither of those is a docs or config defect.

## Cycle-2 finding status
| # | Finding | Status | Evidence |
|---|---|---|---|
| W1 | CLAUDE.md `--env` advice wrong | **Fixed** | `CLAUDE.md:38` now says node-level `${VAR:-default}` refs are expanded by the `dora start` CLI from its shell env, and that `--env` cannot override node-level values. The source confirms this: `prepare_descriptor` runs `Descriptor::blocking_read` in the CLI, and `expand_env_value` uses `std::env::var`. `--help:52` says node-level `env:` wins. `orchestra-dataflow.yml:227` `RECORDING_ROOT` and `rover-kiwi-dataflow.yml:279` `ROVER_ZENOH_CONFIG` are node-level refs. `CLAUDE.md:39` names `ROVER_ZENOH_CONFIG` and is consistent with line 38. |
| W2 | Garbled README sentence | **Fixed** | `docker/README.md:61-62` reads cleanly. The tester grep for the leftover fragment returns no match. |
| W3 | No backlog for deferred risks | **Fixed** | `BACKLOGS.md:1041` DORA-009 (web_bridge bind / default creds, including the workstation `WORKSTATION_ALLOW_DEFAULT_CREDENTIALS:-true` default from S1) and `:1050` DORA-010 (vision p50 99.2 ms / YOLO 71.9 ms). The figures match cutover report row 8. This satisfies the phase Risks requirement at `phase-04:142`. |
| W4 | DORA-002 stale | **Fixed** (append-only) | `BACKLOGS.md:1059` DORA-011 supersedes DORA-002 and records the Podman `keep-id`/`keep-groups` option. DORA-002 (`:974`) is untouched, which complies with `phase-04:65`. The footer says 48 items and 11 Dora entries. That matches 48 `###` headings and DORA-001..011. |
| S1 | Workstation ADC default `true` | Deferred into DORA-009 | `docker-compose.workstation.yml:21,39` are unchanged, as intended. |
| S2 | ARCHITECTURE stale paths | **Fixed** | `ARCHITECTURE.md:63` tree root is `robo-fleet-dora-rs/`. `:272,285` use `cd robo-fleet-dora-rs  # repo root`. `grep robo-rover-dora\|/home/loidinh` in ARCHITECTURE/CLAUDE/docker README gives rc=1. The optional `dora down` note in the ARCHITECTURE run blocks was not added. That is acceptable because CLAUDE.md:36 carries it. |
| S3 | Blank line before fence | **Fixed** | `docker/README.md:38` is blank before the ```` ```bash ```` fence at :39. |
| S4 | Multicast verification hint | Not added (optional) | n/a |

## Critical issues
None.

## Warnings
None blocking.

## Suggestions (non-blocking, no further fix cycle)
- **S5 (Low, report consistency).** `reports/runtime-cutover-report.md` row 5 and the disposition bullet "Native retry used … `dora start --env` because the daemon does not inherit start-shell environment" attribute the working override to `--env`. CLAUDE.md:38, which is now correct, says `--env` cannot override node-level refs. The run also set `RECORDING_ROOT=` in the shell, and that is what took effect.
  - Both texts are consistent with `dora start --help:54`. That help text is about the daemon spawn env, not the CLI-side `${}` expansion, so it is misleading for this repo.
  - Optional fix: add a one-line note to the report rather than rewriting it, since historical reports should be kept.
- **S6 (Info, stale tester matrix).** `evc-tester-…-0350` acceptance bullet 4 says "not met (row 7 partial)". Cutover row 7 now reads PASS (retry), with 0 matches on all 17 nodes listed. Read bullet 4 as met from the row 7 retry evidence. No action needed beyond sign-off awareness.
- **S7 (Low).** Phase-04 Risks W1 (`phase-04:141`) asks for a `cargo audit`/`cargo deny` CI backlog item. A pre-existing item covers that (`BACKLOGS.md:870-882`), but nothing records RUSTSEC-2026-0041 (`lz4_flex` 0.10.0 via `zenoh-transport` 1.10.2) or the "keep zenoh compression OFF" constraint.
  - Consider appending a short DORA-012 later, so that enabling compression is not done blindly.
- **S8 (Info, scope).** The `BACKLOGS.md` edits fall outside the docs task's `allowed_files` (`phase-04:107-115`).
  - The edits are append-only and were user-authorized via the "fix warnings" choice.
  - Record this as a scope exception at sign-off, like the compose overlay exception.
- **S9 (nit).** The `ARCHITECTURE.md` Rover (Raspberry Pi) block runs `cargo build --release`, which builds the whole workspace, including the orchestra nodes. That is fine and consistent with CLAUDE.md. `-p` per-node builds would be lighter on a Pi. Optional.

## Remaining for user sign-off (not docs/config defects)
1. **Servo autonomy unproven** (cutover row 6, PARTIAL). Camera and vision survive Orchestra stop, but `visual-servo-controller` shows 0 telemetry/command lines. This is phase acceptance bullet 3, not met.
2. **Benchmark deviation** (row 8). There is no fresh tracked TSV, and `v4l2-ctl` is missing. Vision p50 99 ms vs the <5 ms tracking budget is tracked as DORA-010.
3. **web_bridge exposure** (`orchestra-dataflow.yml:350,359`; compose workstation ADC true). There is a `0.0.0.0:3030` bind and default credentials. Code is deferred to DORA-009 (P1). This must not run beyond local test windows until it is fixed.
4. **Rover zenoh endpoint `100.91.26.60:7447`**: is it intentional for the real rig? Only the single-host localhost override was tested.
5. **ORT 1.16.0 download 404.** The workaround is `ORT_STRATEGY=system` (documented at CLAUDE.md:40). The DORA-006 backlog covers removing `download-binaries`.
6. **Pre-existing exec bits.** `models/scripts/setup-models.sh` is mode 666, so `make check-models` fails. This is out of scope and unfixed.
7. **Real-rig / ARM / UI/STT E2E not exercised.** Only workstation amd64 was covered.
8. **Scope exceptions to accept:** the compose overlay edit and the BACKLOGS append.

## Positive
- W1 wording is now precise and source-backed. It distinguishes CLI-side `${}` expansion from daemon spawn env.
- The backlog entries are concrete: they carry file:line refs, metrics and source report links, and were appended without editing history.
- The compose overlay is minimal. The rendered config shows:
  - orchestra: no `user`, `userns_mode` or `group_add`, and host net;
  - rover: privileged and no `group_add`.
- EOL handling is clean. For all 7 modified files, `--numstat` equals `-w --ignore-cr-at-eol --numstat`, and the `file` EOL class is unchanged vs HEAD.

## Validation commands
| Command | Result |
|---|---|
| `git status --short`; `git diff HEAD --stat`; `git diff HEAD -w --ignore-cr-at-eol` (7 files) | 7 modified files plus reports. Content reviewed. |
| `docker compose -f docker/docker-compose.yml -f docker/docker-compose.workstation.yml --profile mongodb --profile orchestra --profile rover-kiwi config --format json \| jq` (with XDG_RUNTIME_DIR and HOST_RECORDING_PATH set) | rc=0. orchestra: user, ns and group_add null, net=host, ADC=true. rover: privileged=true, group_add null, net=host. |
| `dora validate` on orchestra, rover-kiwi and rover-kiwi-direct | rc=0 for all three |
| `make -n status` | Two `docker ps -a --filter name=robo-{orchestra,rover-kiwi}` lines |
| `dora start --help` | Line 52: node-level `env:` wins over `--env`. Line 54: the daemon does not inherit the CLI env. |
| Source read of `dora-message-1.2.0 descriptor.rs:1790-1804` and `dora-cli-1.2.0 start/mod.rs:202-221` | Confirms that the CLI-side shellexpand uses the CLI process env (W1 wording correct) |
| `grep -n 'robo-rover-dora\|/home/loidinh' ARCHITECTURE.md CLAUDE.md docker/README.md` | rc=1 (no matches) |
| `sed -n 36,42p docker/README.md \| cat -A` | Blank line before the fence |
| `grep -nE '^### ' BACKLOGS.md \| wc -l`; `grep '^### DORA-'` | 48; DORA-001..011. The footer is consistent. |
| Per-file `git diff --numstat` vs `-w --ignore-cr-at-eol --numstat`; `file -b` now vs HEAD | Equal for all 7 files, with the EOL class unchanged |
| `grep -n 'WORKSTATION_ALLOW_DEFAULT_CREDENTIALS' docker/docker-compose.workstation.yml` | Lines 21 and 39 `:-true` (matches DORA-009) |

Not run (constraint): `dora up/start`, `docker compose up`, `cargo build`, chmod.

## Unresolved questions
1. Does the user sign off on Phase 04 with the servo-autonomy and benchmark deviations, given that DORA-009 and DORA-010 are backlogged?
2. Is rover `100.91.26.60:7447` the intended real-rig orchestra endpoint?
3. Should a DORA-012 entry record RUSTSEC-2026-0041 and the zenoh compression-OFF constraint (S7)?
4. Should the cutover report get a one-line `--env` clarification (S5), or stay as historical evidence?
