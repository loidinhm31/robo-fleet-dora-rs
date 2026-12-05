# Code review — Phase 04 runtime cutover, validation and docs (dora 1.2.0)

Date 2026-12-06 · Branch feat/dora-1-2-0-migration @ 67c1411 + uncommitted · Read-only · Reviewer: evc-code-reviewer

## Scope
- Files: `docker/docker-compose.workstation.yml`, `CLAUDE.md`, `ARCHITECTURE.md`, `SETUP_ENVIRONMENT.md`, `docker/README.md`, `Makefile` (status target), `reports/runtime-cutover-report.md` (version mtime 03:03:03), `reports/after-1-2/{preflight,video-pipeline}.tsv`, `reports/evc-docs-manager-261206-phase-04-docs-update.md`, `reports/evc-tester-261206-0240-phase-04-verification.md`.
- Context read: `plan.md` (D1-D10), `phase-04-*.md`, base `docker/docker-compose.yml`, `docker/scripts/entrypoint-*.sh`, both bridge `zenoh_config.json5`, `orchestra/orchestra-dataflow.yml`, dora 1.2.0 sources (`dora-core-1.2.0/src/topics.rs`, `dora-daemon-1.2.0/src/lib.rs`), `dora start --help`.
- ~52 changed doc/config lines + ~130 report lines. Plan files not updated (assignment restricts writes to this report).

## Overall
Score **7/10**. The diff is small and correct for a rootful Docker Engine host. Docs match the verified 1.2 CLI forms. Line endings are preserved and `make status` works. The cutover report is honest: it marks rows 6-8 as PARTIAL and lists open items. The diff adds no critical issue. Weak spots:
- Leftover stale or contradictory text (Makefile help, docker/README Podman/status lines).
- Podman support quietly drops out.
- The native run docs leave out 1.2 prerequisites that the report shows are required.
- A pre-existing security exposure (default creds on `0.0.0.0:3030`) was observed during verification and is not tracked.

## Critical issues
None introduced by this diff.

## High
1. **Pre-existing, out of Phase 04 scope, needs a tracked follow-up.** Default credentials are exposed on every interface.
   - Where: `orchestra/orchestra-dataflow.yml:350` sets `BIND_ADDRESS: "0.0.0.0"` and `:359` sets `ALLOW_DEFAULT_CREDENTIALS: "${ALLOW_DEFAULT_CREDENTIALS:-true}"`. `docker/docker-compose.workstation.yml:19,43` default `WORKSTATION_ALLOW_DEFAULT_CREDENTIALS` to `true`, and the base compose uses `network_mode: host` (`docker/docker-compose.yml:33,121`).
   - Impact: the documented native command (CLAUDE.md:29) and the CLAUDE.md workstation compose command both bring up web_bridge on `0.0.0.0:3030` with default creds enabled, reachable from the LAN or tailnet. The rover runs root + privileged + host net, so `rover_command` reaches real motors.
   - Docs contradict this: `CLAUDE.md:189` says the `ALLOW_DEFAULT_CREDENTIALS` default is `false`.
   - Why it is not fixed by env: a node-level YAML literal beats `dora start --env` (`dora start --help`: "node-level `env:` entries still win"). Compose `BIND_ADDRESS` (`docker-compose.yml:58,140`) is therefore dead config too.
   - Verdict: not caused by Phase 04 (the plan's Security section says "no credential changes"), so not blocking. Phase 04 did run two default-credential windows, though.
   - Fix (separate plan): change the YAML to `BIND_ADDRESS: "${BIND_ADDRESS:-127.0.0.1}"` and `ALLOW_DEFAULT_CREDENTIALS: "${ALLOW_DEFAULT_CREDENTIALS:-false}"`, change the workstation overlay default to `false`, and add a BACKLOGS entry now.
2. **Phase 04 acceptance is not met as written; do not mark the phase DONE without explicit user sign-off on the deviations.**
   - Autonomy criterion "`kornia_capture` → `visual-servo-controller` still flows" is unproven: the report shows 0 servo log lines and only `pending_messages=0` (row 6).
   - Benchmark row 8: no fresh TSV. Tracking-worker p50 99.2 ms (YOLO 71.9 ms on CPU) against the <5 ms tracking budget in CLAUDE.md.
   - Row 6: the web UI (`pnpm dev:web`) was replaced by a Socket.IO probe; STT round-trip was not run.
   - Rover bridge config: row 5b validated a scratchpad localhost copy, not the repo file with endpoint `100.91.26.60`.
   - Lockstep was proven only on the single-host rig; the real rover machine is not cut over yet.
   - The phase file's Risks section requires a backlog item for tracking p50 ≥ 5 ms; I found none.

## Medium
3. `docker/docker-compose.workstation.yml:5-6`: the comment says UID 1000 maps "1:1 to the host user". That is only true when the invoking host user is UID 1000 (true here). `docker/README.md:46-48,173-174,372-373` repeat the same assumption. The `install -o $(id -u)` + mode 700 preflight (`docker/README.md:38-40`) fails for any other UID. Reword to "maps to host UID 1000; recording dir must be owned by UID 1000".
4. **Podman regression is undocumented.** Removing `userns_mode: keep-id` and `keep-groups` breaks rootless Podman: UID 1000 maps into the subuid range, so the mode-700 dir gives EACCES, and numeric `group_add` is not mapped. Yet `docker/README.md:6` still says Phase 10 was verified with Podman, `:49-52` implies Podman still works via `:Z`, and `:57` says `docker` "may be Podman's" CLI. Fix: state that the overlay is Docker Engine–only, or add a small `docker-compose.podman.yml` with the two removed keys.
5. **Stale text the `status` change left behind:**
   - `Makefile:52`: help still says "Check Dora node status in containers".
   - `docker/README.md:328`: says "Check native Dora node status outside the phase 10 container flow", which contradicts `CLAUDE.md:45`.
   - The acceptance grep (`dora list`) missed both.
6. **Native run docs omit 1.2 behaviour the report shows is required.** CLAUDE.md:29-32 reads like a full recipe, but the verified run (row 5) needed:
   - MongoDB up;
   - `RECORDING_ROOT` (default `/home/robo-fleet-recordings` is missing);
   - `dora start --env K=V`, because daemon-spawned nodes do not inherit the start shell's env in 1.2 (`dora start --help`). Shell-prefixed overrides now silently no-op, and that is a real 0.x→1.2 behaviour change worth a doc line;
   - a localhost rover zenoh config, since the repo file dials `100.91.26.60:7447`.

   Related: `cargo build --release` (CLAUDE.md:16) fails on a fresh host with the ORT 1.16.0 404 unless `ORT_STRATEGY=system ORT_LIB_LOCATION=models/.runtime/...` is set. BACKLOGS DORA-006 tracks this, but there is no doc hint. The plan constraint "reflect only commands verified" is technically met, but these are verified *prerequisites* that are missing.
7. **`DORA_ZENOH_MULTICAST=off dora up` scope.**
   - It only takes effect when the daemon starts. On the single-host rig the second `dora up` (CLAUDE.md:32) is a no-op, and if a daemon is already running without the var the lever silently does nothing. Add "run `dora down` first; check with `tr '\0' '\n' </proc/$(pgrep -f 'dora daemon')/environ | grep MULTICAST`" or use `dora daemon --zenoh-no-multicast`.
   - Docker `dora run` (`entrypoint-orchestra.sh:125`, `entrypoint-rover.sh:290`) was **not** :7447/:7448-checked in step 9. However, the dora 1.2 source shows `dora run` passes `disable_multicast = !has_dynamic_nodes` (`dora-daemon-1.2.0/src/lib.rs:1234-1244`), and no dataflow declares dynamic nodes. Docker is therefore covered by upstream default, though not evidenced empirically. Low residual risk; a one-line `ss -tnp | grep -E ':744[78]'` during the next Docker run would close it.
8. **Tester report matrix is stale against the final cutover report** (cutover mtime 03:03:03 > tester 03:02:13). It says "no rover-command observation" and "no explicit config-load evidence", but cutover rows 6 and 5b now contain both (`Processing stop command` ×2; `Loading Zenoh config from:` + 0 parse warnings). Minor, but the record disagrees with itself; re-run check 6 or annotate.

## Low
9. `group_add` on the rover (`docker-compose.workstation.yml:34-39`) is functionally redundant: the container runs as root with `privileged: true` (CAP_DAC_OVERRIDE, all devices), so it adds no security risk. Defaults 29/44/992 match this Debian host (`getent`), but render GID differs across distros. YAGNI: either drop it or keep it with "redundant while root/privileged; needed if rover drops to `dora` user".
10. `Makefile:208,211`: dropping the old `|| echo "not running"` fallback means stopped containers print nothing. Suggest `docker ps -a --filter name=robo-… --format '{{.Names}}\t{{.Status}}'` so exited or unhealthy states show. The recipe lines are CRLF (pre-existing whole-file mix); harmless, since `make status` ran.
11. `ARCHITECTURE.md:275-292`: the lever was added to commands using a non-existent `deployments/` tree and `/home/loidinh/ws/robo-rover-dora` (pre-existing stale). Fine per grep-only scope; flag for a later docs pass.
12. `docker/README.md:36`: the blank line before the ```bash fence was removed. It renders under CommonMark, but it is a needless churn line.
13. Reports and TSVs embed `/home/loidinh/...` absolute paths and PIDs. Acceptable for internal plan reports; avoid in shared docs.
14. Pre-existing:
    - `docker/scripts/entrypoint-*.sh` are mode 777 (world-writable) in the worktree; git records them as 100755.
    - `models/scripts/setup-models.sh` and `scripts/benchmark-rover-video-pipeline.sh` are 100644 in HEAD, so `make check-models` fails with Permission denied. This is the 353-file exec-bit loss, still unrestored.

## Remaining migration risks (not blockers for the diff)
- Rover `zenoh_config.json5:9` is hard-coded to `tcp/100.91.26.60:7447` (Tailscale). Native single-host runs cannot connect without an override. Is it intentional for the real rig?
- ORT 1.16.0 download 404: native builds need `ORT_STRATEGY=system` (DORA-006).
- Servo consumption/output after orchestra stop is unproven.
- Vision worker p50 99 ms vs the <5 ms tracking budget. The budget really applies to the tracker (1-3 µs, OK), but end-to-end servo latency is about 100 ms on CPU. This is not a 1.2 regression (no 0.5 baseline), but needs a backlog item per the phase Risks section.
- Capture drops 1-2/150 in `video-pipeline.tsv`; SHM heap fallback (Phase 03 risk) not measured.
- Real two-machine and ARM64 cutover not exercised.
- 0.x/1.x lockstep on the actual rover is still pending.

## Positive
- Compose change is minimal, env-overridable, and renders cleanly. `userns_mode` was removed rather than worked around with `:U` or root.
- Docs edits are grep-scoped. Acceptance rg returns nothing, `--node` form is correct, `nasm` was added, and `BRIDGE_ZENOH_CONFIG` is mentioned where the bridge config is described.
- The cutover report is evidence-dense: a per-PID :7447 map before and after the lever, explicit PARTIAL rows, deviations listed, glean-hub left untouched, cleanup recorded.
- CRLF/LF mix preserved (numstat equals `-w --ignore-cr-at-eol` numstat).

## Recommended actions (priority)
1. User decides whether Phase 04 closes with the accepted deviations (servo, benchmark TSV, web UI/STT, real-rig lockstep), or whether a servo assertion is added first, e.g. `RUST_LOG=debug` on `visual-servo-controller`, or a count of `servo_telemetry` on the rover bridge after orchestra stops.
2. Open BACKLOGS items: (a) web_bridge bind/default-creds hardening (High #1, fix CLAUDE.md:189); (b) vision worker latency ≥ 5 ms.
3. Fix the stale lines: `Makefile:52`, `docker/README.md:6,49-52,57,328`, and the comment at `docker-compose.workstation.yml:5-6`.
4. Add a short prerequisites block to CLAUDE.md "Running the System": MongoDB, `RECORDING_ROOT` via `dora start --env`, rover zenoh endpoint, `dora down` before `DORA_ZENOH_MULTICAST=off dora up`, and the `ORT_STRATEGY=system` build hint.
5. Optional: drop or annotate the redundant rover `group_add`; add `-a` to `make status`.

## Validation commands (this review)
| Command | Result |
|---|---|
| `git diff HEAD -w --ignore-cr-at-eol` (6 files) | content reviewed; 52 insertions / 30 deletions |
| `docker compose -f docker/docker-compose.yml -f docker/docker-compose.workstation.yml --profile mongodb --profile orchestra --profile rover-kiwi config --format json` (HOST_RECORDING_PATH set) | exit 0. orchestra: user from image, host net, no userns_mode, ALLOW_DEFAULT_CREDENTIALS=true, BIND_ADDRESS=0.0.0.0. rover: privileged, host net, group_add [29,44,992], ALLOW_DEFAULT_CREDENTIALS=true. No DORA_ZENOH_MULTICAST in either |
| `dora validate` ×3 YAMLs | all rc=0 |
| acceptance `rg` stale-ref pattern over docs | no matches (rc=1) |
| `make -n status` | expands to two `docker ps --filter` lines; OK |
| `grep -n status Makefile` / `docker/README.md` | stale help text at Makefile:52, README:328 |
| `getent group audio video render`; `id` | 29/44/992; host uid 1000 |
| `git ls-files -s` / `stat` on scripts | setup-models.sh and benchmark script 100644 in HEAD (worktree 666); entrypoints 100755 in git, 777 in worktree |
| dora 1.2.0 source read (`topics.rs:55-160,730-780`; `daemon lib.rs:1391-1397,1234-1244`) | env var honored by daemon and forwarded to nodes; `dora run` disables multicast when there are no dynamic nodes |
| `dora start --help` | confirms nodes don't inherit CLI env; `--env` loses to node-level env |

Not run (constraint): `dora up/start`, `docker compose up`, `cargo build`, `make status` against live containers.

## Unresolved questions
1. Is rover `100.91.26.60:7447` the intended real-rig orchestra endpoint, and should native single-host docs give a localhost override?
2. Does the user accept closing Phase 04 with servo output unproven and no fresh benchmark TSV, or should a servo assertion run first?
3. Should the workstation overlay remain Podman-compatible (a separate podman override file) or officially become Docker Engine–only?
4. Who owns web_bridge bind/default-creds hardening (the paused `260326-0157-web-bridge-auth-improvements` plan)?
5. Is the cutover report still being edited (mtime after the tester run)? The tester matrix should be refreshed against the final version.
