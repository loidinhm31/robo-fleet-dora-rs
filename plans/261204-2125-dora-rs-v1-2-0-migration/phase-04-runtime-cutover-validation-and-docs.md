# Phase 04: Runtime cutover, validation and docs
**Status:** DONE (2026-12-06 04:16 +07)

## Context
- Overview: [plan.md](plan.md). Evidence: [reports/research-dora-1-2-0-migration-evidence.md](reports/research-dora-1-2-0-migration-evidence.md).
- Depends on Phase 03, so the images and the native build are both on 1.2.0.
- Upstream guide sections: "Upgrade steps" (lockstep, `dora down` first, `--recreate-store`), the CLI changes (`dora logs --node`, `dora version` removed, `dora validate`), and the YAML strictness (`deny_unknown_fields`, id validation).

## Key insights
- **Lockstep:** a 0.x daemon left running on either machine will reject 1.x nodes. Stop everything first.
- The app's cross-machine path is its own Zenoh bridges (now zenoh ~1.10). dora's coordinator stays local per machine, so its loopback-only default bind is correct for us.
- `validate_output` warns once per undeclared output id (`Ignoring output ...`). This is the cheapest runtime signal that YAML and code disagree.
- **D9:** dora 1.2 nodes open their own zenoh data-plane session. The bridges now read `BRIDGE_ZENOH_CONFIG`, so `ZENOH_CONFIG` must not be set anywhere: shell, YAML or compose. Otherwise every node and the daemon adopt the bridge config.
- 1.2 `dora start` and `dora run` execute `build:` commands before starting. Natively this is expected and only makes the first start slower; in Docker it is stripped (D10).
- The 1.x Arrow IPC data plane may change per-message receive cost. The vision pipeline's tracking budget is <5 ms (CLAUDE.md), so measure it rather than assume.

## Requirements
- `dora validate` passes for all three dataflow YAMLs.
- Native start works in order: orchestra, then rover. Zenoh E2E works: video frames and telemetry reach the web UI, and a rover command reaches `rover_controller`.
- No `Ignoring output` warnings in either dataflow's logs.
- Record the 1.2 video-pipeline metrics for information only. Validation (2026-12-05) decided the goal is to move off 0.x, so there is no regression gate and no 0.5 comparison.
- The Docker workstation compose stack is healthy: all containers report `healthy` and the expected `/app/bin/*` processes run.
- The docs reflect the 1.x CLI.

## Task: runtime-cutover-validation
Ordered steps (per machine; on the workstation-only setup both run on one host):
1. `dora down` (0.5 CLI) on both machines. Confirm with `pgrep -a dora` that nothing is left, and `env | grep -c '^ZENOH_CONFIG='` returns 0.
2. `cargo install dora-cli --version 1.2.0 --locked`. Check that `dora --version` prints 1.2.0.
3. `cargo build --release` (workspace).
4. `dora validate orchestra/orchestra-dataflow.yml`, `dora validate rover-kiwi/rover-kiwi-dataflow.yml` and `dora validate rover-kiwi/rover-kiwi-direct-dataflow.yml`. If any fail, fix only the reported key or id. Per D7, YAML edits need an explicit finding.
5. Run `dora up`. If the coordinator complains about a stale or incompatible store, run `dora up --recreate-store`, then `dora start orchestra/orchestra-dataflow.yml --name orchestra --attach`. Then start the rover dataflow the same way.
5b. Zenoh isolation checks (C2):
   - `ss -ltnp | grep ':7447'` shows only `orchestra_zenoh_bridge` on orchestra.
   - The bridge logs `Loading Zenoh config from: <expected path>` with no config parse warnings under zenoh 1.10. This loads both `zenoh_config.json5` files (M2).
   - `ss -tnp | grep ':7447'` shows only the `orchestra_zenoh_bridge` and `rover_zenoh_bridge` PIDs. No other dora node process may hold a :7447 socket. This works on the single-host rig.
   - Expected behaviour (`dora-core-1.2.0/src/topics.rs:12-24,55-71,760-764`): the daemon injects `DORA_ZENOH_CONNECT` into every spawned node, so node sessions turn multicast scouting off. Only the daemon's own session may still scout the default group, which the bridges share.
   - If the daemon's PID shows a link to a bridge, apply the lever without asking (pre-approved at validation 2026-12-05; otherwise leave the default): restart with `dora down`, then `DORA_ZENOH_MULTICAST=off dora up` (or `dora daemon --zenoh-no-multicast`). Re-check and record both runs.
6. E2E smoke checks:
   - The web UI (`pnpm dev:web`) shows video.
   - `tracked_detections` arrive after `tracking_command` Enable.
   - A manual `rover_command` moves the sim or rover, or is logged by `rover_controller`.
   - Speech transcription round-trips if the STT models are present.
   - Autonomy: stop the orchestra dataflow. The rover dataflow keeps running and `kornia_capture` → `visual-servo-controller` still flows locally.
7. `dora logs orchestra --node web-bridge` (new `--node` form) and the same for each rover node. Grep for `Ignoring output`; the expected count is 0.
8. Video benchmark (informational), on the workstation with a USB camera: `BENCHMARK_OUTPUT_DIR=plans/261204-2125-dora-rs-v1-2-0-migration/reports/after-1-2 scripts/benchmark-rover-video-pipeline.sh`. Record the numbers and run conditions. A failed or slow result is recorded, not blocking.
9. Docker: `dora down`. Run the CLAUDE.md workstation compose `up -d --build` command, then check:
   - `docker ps` health
   - `docker top`
   - `docker logs`: grep for `Ignoring output`, `failed to build dataflow`, `Address already in use` and dora errors.

   Expected users: orchestra runs as the non-root `dora` user and rover as root, both unchanged. If a Docker or entrypoint fix is needed, do not edit it here. Send it as a follow-up to the owner of `update-docker-images-and-ci` (Phase 03), then re-run this step.
10. Write `reports/runtime-cutover-report.md`. Record:
   - each step's result
   - the zenoh version in the lock
   - the 1.2 benchmark numbers (informational)
   - any deviation

## Task: update-dora-docs
- `CLAUDE.md:97-98`: `dora logs <dataflow-name> --node <node-name>`. Add a one-line note: "dora 1.2.0; 0.x daemons are incompatible — `dora down` before upgrading".
- `ARCHITECTURE.md:250`: `cargo install dora-cli --version 1.2.0 --locked`.
- `Makefile:209,212` (`status`): `dora list` is meaningless under in-container `dora run`, which has no coordinator. Replace it with `docker ps --filter name=robo- --format '{{.Names}}\t{{.Status}}'`. Preserve the user's pending DB-name edit in the Makefile.
- Mention `BRIDGE_ZENOH_CONFIG` (D9) wherever the docs describe the bridge zenoh config.
- `SETUP_ENVIRONMENT.md`: add `nasm` to the apt install line (needed by `video_encoder`/turbojpeg).
- `README.md`, `SETUP_ENVIRONMENT.md`, `docker/README.md`: replace any dora CLI version, Rust 1.88 or positional `dora logs` references with the 1.x forms. Grep first and edit only the matches.
- `docs/` (if present): the same grep-driven edit.
- Do not edit historical plan reports or `BACKLOGS.md` history entries.

```evcrate-tasks
[
  {
    "id": "runtime-cutover-validation",
    "title": "Lockstep dora 1.2.0 cutover: validate YAMLs, native + Docker E2E, output-drop check, informational benchmark",
    "blocked_by": [
      "update-docker-images-and-ci"
    ],
    "allowed_files": [
      "plans/261204-2125-dora-rs-v1-2-0-migration/reports",
      "orchestra/orchestra-dataflow.yml",
      "rover-kiwi/rover-kiwi-dataflow.yml",
      "rover-kiwi/rover-kiwi-direct-dataflow.yml"
    ],
    "constraints": [
      "YAML edits only when `dora validate` reports a concrete failure (the D9 key rename is already done in Phase 02); record each one.",
      "Never run 0.x and 1.x daemons concurrently; `dora down` first; `ZENOH_CONFIG` must be unset.",
      "Do not edit Docker files here; route Docker fixes to the update-docker-images-and-ci owner as a follow-up.",
      "Do not delete ~/.dora state manually; use `dora up --recreate-store` only if the coordinator reports an incompatible store.",
      "Do not push images."
    ],
    "acceptance": [
      "`dora validate` exits 0 for all three YAMLs.",
      "`ss -tnp | grep ':7447'` shows only orchestra_zenoh_bridge and rover_zenoh_bridge PIDs (no other dora node holds a :7447 socket); both bridge configs load cleanly under zenoh 1.10.",
      "Native orchestra+rover start and E2E smoke checks (video, tracked_detections, rover_command) pass; rover pipeline keeps running with orchestra stopped.",
      "Zero `Ignoring output` lines in node logs.",
      "1.2 video benchmark (workstation + USB camera) executed and its numbers recorded in reports/after-1-2 (informational; no pass/fail threshold).",
      "Workstation compose stack healthy with no `failed to build dataflow` / `Address already in use` in logs.",
      "reports/runtime-cutover-report.md records every step with evidence and states that cutover and rollback are lockstep across both machines."
    ],
    "verification": [
      "Execute steps 1-10 of this phase; attach command outputs, log grep counts and benchmark TSV paths in reports/runtime-cutover-report.md."
    ]
  },
  {
    "id": "update-dora-docs",
    "title": "Update CLI/version references in project docs to dora 1.2.0 and Rust 1.100.1",
    "blocked_by": [
      "runtime-cutover-validation"
    ],
    "allowed_files": [
      "CLAUDE.md",
      "ARCHITECTURE.md",
      "README.md",
      "SETUP_ENVIRONMENT.md",
      "docker/README.md",
      "docs",
      "Makefile"
    ],
    "constraints": [
      "Grep-driven edits only; no unrelated doc rewrites.",
      "Reflect only commands verified in runtime-cutover-validation.",
      "Makefile: only the `status` target's two `dora list` lines; keep the user's pending edits."
    ],
    "acceptance": [
      "`rg -n 'dora logs <dataflow-name> <node|dora-cli --version 0\\.5|cargo install dora-cli --locked|rust:1\\.88|1\\.88\\.0' CLAUDE.md ARCHITECTURE.md README.md SETUP_ENVIRONMENT.md docker/README.md docs` returns nothing.",
      "`grep -n 'dora list' Makefile` returns nothing and `make status` prints container status.",
      "`SETUP_ENVIRONMENT.md` apt list includes `nasm`."
    ],
    "verification": [
      "Run the rg/grep commands above and `make status`; record output."
    ]
  }
]
```

- [x] <!-- evcrate-task:runtime-cutover-validation --> Runtime cutover and validation
- [x] <!-- evcrate-task:update-dora-docs --> Update dora docs

## Success criteria
- Both machines run dora 1.2.0 end-to-end with no output drops; benchmark numbers are recorded. Docker works, and the docs match.

## Completion
Approved with noted issues after 3 review cycles (7 → 8 → 9/10, 0 critical). Accepted deviations and scope exceptions are recorded in [plan.md](plan.md#phase-04-accepted-deviations).

Evidence: [runtime cutover](reports/runtime-cutover-report.md), [re-verification 2](reports/evc-tester-261206-0350-phase-04-reverification-2.md), [review cycle 3](reports/evc-code-reviewer-261206-0405-phase-04-review-cycle-3.md), [merge-risk assessment](../reports/merge-risk-261206-dora-rs-v1-2-0-migration-phase-04-3.md).

## Risks
- **Zenoh 1.6 → 1.10 behaviour change** in discovery or QoS. Covered by steps 5b and 6. No pin lever exists: dora 1.2 requires `zenoh ~1.10`. If it fails, escalate. Rollback is lockstep on both machines.
- **W1: `lz4_flex` advisory.** `zenoh-transport` 1.10.2 pins `lz4_flex` 0.10.0 (RUSTSEC-2026-0041). Verify zenoh transport compression stays OFF in both bridge `zenoh_config.json5` files and the dora daemon/node zenoh config. Add `cargo audit`/`cargo deny` in CI backlog.
- **IPC latency change.** It is not gated, but it is recorded in step 8. If the numbers look notably worse (for example, tracking ≥5 ms p50), add a follow-up backlog item. Do not tune node code in this plan.
- **In-container `dora run` state:** 1.2 writes `out/` next to the descriptor in `/tmp`, which is writable. Any failure goes back to `update-docker-images-and-ci`.
- **Coordinator redb store** from earlier experiments. Use `--recreate-store` only on an explicit error.

## Security
- The coordinator now binds loopback by default, which is better than 0.x. Do not override it to `0.0.0.0`; cross-machine traffic stays on Zenoh.
- No credential or JWT changes.

## Rollback
- See [plan.md](plan.md#rollback). Run `dora down` with the 1.2 CLI **first** and check `pgrep -a dora` is empty. Then `git checkout main`, reinstall the 0.5.0 CLI, and rebuild both machines.

## Unresolved
- None. Validation settled the rig and removed the latency gate. The rig is a workstation with a USB camera. Natively, both dataflows share one host and daemon. The two-machine link is simulated only in step 9, through the compose loopback ports.
