# Phase 02: Zenoh Control Link (`:7449`), Loopback HTTP `/health` & Service Runners

## Context Links

- Overview: [plan.md](./plan.md)
- Phase 01: [phase-01-shared-types-and-power-core.md](./phase-01-shared-types-and-power-core.md)
- Brainstorm design: `plans/reports/brainstorm-261207-2334-deep-sleep-power-mode.md` (§17.3, §18.2, §20.2)
- Simplification review: `plans/reports/agy-review-261208-2208-standby-design-simplify.md` (§3.1, §3.3–3.4, §7)
- Red-team review (Rev 1): `plans/reports/evc-code-reviewer-261209-0339-standby-power-service-plan-review.md` (F1, F2, F5, F6, F7, OQ2)
- Source evidence:
  - `docker/docker-compose.workstation.yml:22,40` (`:7448` used for workstation dataflow Zenoh bridges -> `power_service` uses `:7449`)
  - `orchestra/zenoh_bridge/zenoh_config.json5` & `rover-kiwi/zenoh_bridge/zenoh_config.json5`
  - `Cargo.toml:51-52` (`zenoh = "1.0"`, `zenoh-config = "1.0"`)

## Overview

- **Priority**: P1 (Completes runnable `power_service` binary for both Orchestra and Rover roles)
- **Status**: Done (2026-12-10)
- **Effort**: 6h (`power-service-zenoh-and-http`)
- **Goal**: Wire the Zenoh `:7449` session (`power/{entity}/cmd` queryable + `power/{entity}/state` pub/sub + Orchestra heartbeat), loopback-only `axum` HTTP server (`127.0.0.1:3031` Orchestra health + internal `web_bridge` API/SSE; `127.0.0.1:3032` Rover health), Orchestra standby cycle timer (emitting SSE `CycleClip` only AFTER Rover accepts `StartCycleClip`), Orchestra startup `--env POWER_BOOT_MODE=standby` restore, inbound `RoverStateReported(Active)` partition reconciliation, Rover 30-min partition auto-wake, SIGTERM/SIGINT graceful shutdown, and end-to-end mock-`DoraCtl` integration tests.

## Key Insights

- **F6 (SSE `CycleClip` ordering)**: Orchestra MUST NOT emit SSE `CycleClip` before Rover accepts `StartCycleClip`. Emitting SSE `CycleClip` only after Rover's `StartCycleClip` query returns `accepted: true` prevents `web_bridge` from burning `RECORDING_STARTUP_TIMEOUT_SECONDS=10` while Rover hasn't even started `dora start`. If `StartCycleClip` fails or times out, Orchestra stays in `Standby`, records `last_error`, re-arms `next_cycle_at_ms`, and emits the updated snapshot.
- **F1 (Cycle end & wake-mid-clip stop safety)**: At cycle end (`POST /v1/power/cycle-done` or 60 s hard guard), Orchestra stops Rover ONLY after `web_bridge` confirms the clip reached terminal status (or after the bounded 60 s guard if `web_bridge` never reports). On UI `Wake` mid-cycle, Orchestra notifies `web_bridge` (via SSE `Waking` transition) and waits up to 18 s for `cycle-done` (or `web_bridge` stops active clip first before calling `/v1/power/cmd` `Wake`) before stopping and restarting Rover in `awake` mode so `media_recorder` is never wedged.
- **F5 (Partition auto-wake reconciliation)**: Orchestra's subscriber on `power/*/state` feeds inbound rover state snapshots into `OrchestraPowerCoordinator::on_rover_state_reported(snapshot)`. When a rover in `{Standby | LightSleep | Unreachable | Error}` reports `Active`, Orchestra reconciles immediately: cancels cycle timer, runs `dora param set -d orchestra central-speech-recognizer power_mode '"active"'`, persists `Active`, and broadcasts SSE `power_state`.
- **OQ2 (Zero-churn Standby restart on Orchestra)**: On Orchestra startup, load persisted rover states BEFORE starting the `orchestra` dataflow. If all managed rovers persisted `Standby`, call `dora.start(..., &[("POWER_BOOT_MODE", "standby")])` (passed via `--env POWER_BOOT_MODE=standby`, F2) so `central-speech-recognizer` boots directly into `SttState::Standby` without loading/dropping ~200 MiB Sherpa-ONNX.
- **Loopback HTTP+SSE (`127.0.0.1:3031`)**: Strictly loopback-bound (`127.0.0.1`, never `0.0.0.0`), zero browser exposure, single UI endpoint `:3030`.

## Requirements

### Functional
1. **`zenoh_link.rs`**:
   - Programmatic `zenoh::Config`: `mode = "peer"`, `scouting.multicast.enabled = false` (optional `POWER_ZENOH_CONFIG` override).
   - Orchestra listens on `POWER_ZENOH_LISTEN` (default `tcp/0.0.0.0:7449`; `tcp/127.0.0.1:7449` in workstation override).
   - Rover dials `POWER_ZENOH_CONNECT` (default `tcp/127.0.0.1:7449`), zero listen endpoints.
   - Rover declares queryable `power/{entity_id}/cmd` and publishes `PowerStateSnapshot` on `power/{entity_id}/state` on every transition + every 30 s heartbeat.
   - Orchestra queries `power/{entity_id}/cmd` (45 s timeout for start/stop, 15 s for `param set`/`GetState`), publishes `power/orchestra/heartbeat` every 30 s, and subscribes to `power/*/state` forwarding snapshots to `OrchestraPowerCoordinator` (F5).
2. **`http_server.rs`** (`axum 0.7`, strictly bound to `127.0.0.1:<POWER_HTTP_PORT>`):
   - Both roles: `GET /health` -> `200 OK` or `503 Service Unavailable` `{ ok, role, entity_id, mode, dataflow_running, detail }` backed by a 5 s cached `dora.list()` probe checking PascalCase `"Running"` (F7). Healthy in BOTH `Active`/`LightSleep` and `Standby`/`CycleClip` when live status matches desired state.
   - Orchestra routes (loopback-only for `web_bridge`):
     - `GET /v1/power/state` -> JSON list of per-rover `PowerStateSnapshot`.
     - `POST /v1/power/cmd` -> validated `PowerCommandRequest` -> serialized `OrchestraPowerCoordinator` -> `PowerCommandReply`.
     - `POST /v1/power/cycle-done` -> validated `CycleClipDoneRequest` (indicating clip terminal status reached or aborted) -> triggers Rover `StopToStandby` (or unblocks waiting `Wake` mid-cycle) and advances `next_cycle_at_ms`.
     - `GET /v1/power/events` -> `axum::response::Sse` emitting initial snapshot(s) + every `PowerStateSnapshot` change (`event: power_state`) + 30 s keepalive.
3. **`orchestra_runner.rs`**:
   - Startup: if `POWER_MANAGE_DAEMON=true`, call `dora.up()`; load persisted rover states; determine boot mode (`PowerBootMode::Standby` if all managed rovers persisted `Standby`, else `PowerBootMode::Awake`, per OQ2); if `orchestra` not `"Running"` in `dora.list()`, prune `out/` (keep 10) + `dora.start(..., &[("POWER_BOOT_MODE", boot_mode.as_env_str())])`; if `orchestra` was already `"Running"` and all rovers persisted `Standby`, push `dora param set -d orchestra central-speech-recognizer power_mode '"standby"'` (with F7 retry); arm cycle timers from persisted `next_cycle_at_ms` (5 s grace if already overdue).
   - Cycle timer loop (F1, F6):
     - On cycle tick for a `Standby` rover: send Zenoh `StartCycleClip { cycle_id, clip_seconds }` to Rover FIRST.
     - Only if Rover returns `accepted: true`: transition Orchestra state to `CycleClip`, persist, arm 60 s hard cycle guard, and **then** emit SSE `CycleClip` to `web_bridge` (F6).
     - If Rover rejects or times out: keep `Standby`, record `last_error`, advance `next_cycle_at_ms`, persist, emit SSE snapshot.
     - When `POST /v1/power/cycle-done` arrives (clip reached terminal status or frame-wait failed): command Rover `StopToStandby`, return to `Standby`, advance `next_cycle_at_ms` (recording `last_error` if `succeeded == false`), persist, emit SSE `Standby`.
     - If 60 s hard guard fires before `/cycle-done`: log `warn!`, command Rover `StopToStandby`, return to `Standby`, record timeout `last_error`, re-arm cycle timer.
   - `Wake` during `CycleClip`: transition to `Waking`, broadcast SSE `Waking` (so `web_bridge` stops any in-flight clip and calls `/cycle-done`), wait up to 18 s for clip terminal signal (`cycle-done`) before calling Rover `StopToStandby` -> Rover `Wake` (`--env POWER_BOOT_MODE=awake`) -> Orchestra STT `param_set(..., "\"active\"")` -> `Active`.
   - Inbound `power/*/state` reconciliation (F5): call `coordinator.on_rover_state_reported(snapshot)`; if transitioned to `Active`, cancel cycle timer, set STT `power_mode='"active"'`, persist, broadcast SSE `Active`.
   - SIGTERM/SIGINT: close Zenoh & HTTP cleanly; if `POWER_STOP_ON_EXIT=true`, `dora stop --name orchestra --grace-duration 20s`; preserve `power-state.json`.
4. **`rover_runner.rs`**:
   - Startup: if `POWER_MANAGE_DAEMON=true`, call `dora.up()`; load `power-state.json`; reconcile:
     - Persisted `Standby`: do NOT start `rover-kiwi` (stop if stale `"Running"`); `/health` stays `200 OK`.
     - Persisted `Active` (or first boot): prune `out/` (keep 10) + `dora start` with `--env POWER_BOOT_MODE=awake` (F2).
     - Persisted `LightSleep`: ensure running, apply `dora param set` `power_mode='"light"'` (with F7 retry) on the 4 heavy nodes.
   - Partition watchdog: resets `last_orchestra_contact` on any `power/{entity}/cmd` query or `power/orchestra/heartbeat`. While in `Standby` or `LightSleep`, if elapsed `>= POWER_PARTITION_WAKE_SECS` (default `1800 s`), locally transition to `Active` (`PartitionAutoWake`), start/resume rover (`--env POWER_BOOT_MODE=awake`), persist `Active`, and publish `Active` on `power/{entity}/state` (which Orchestra reconciles on reconnect via F5!).
   - SIGTERM/SIGINT: if `POWER_STOP_ON_EXIT=true` and dataflow `"Running"`, `dora stop --name rover-kiwi --grace-duration 20s`; preserve `power-state.json`.
5. **`main.rs`**: tracing init, `PowerConfig::from_env()`, `DoraCliCtl` + `ScriptOutPruner`, role dispatch.
6. **Integration test (`common/power_service/tests/service_integration.rs`)**:
   - Spawns Orchestra + Rover runners in-process with `MockDoraCtl` over real loopback Zenoh + ephemeral loopback HTTP ports, proving:
     1. `/health` `200 OK` in `Active` and `Standby`.
     2. `SetLightSleep` -> `Wake` -> `SetStandby` drives expected mock `param_set` / `stop` calls and SSE updates.
     3. Cycle clip: SSE `CycleClip` emits ONLY AFTER Rover accepts `StartCycleClip` (verified with delayed mock start, F6); `MockDoraCtl::start` receives `("POWER_BOOT_MODE", "cycle_clip")` (F2); `/cycle-done` stops Rover back to `Standby`; failed cycle re-arms timer and surfaces `last_error`.
     4. Wake mid-cycle waits for `/cycle-done` (bounded) before stopping and restarting Rover with `("POWER_BOOT_MODE", "awake")` (F1).
     5. Partition auto-wake (short 2 s timeout): stop Orchestra -> Rover wakes locally to `Active` -> restart Orchestra (still holding persisted `Standby`) -> Orchestra receives Rover's `Active` heartbeat, cancels cycle timer, reloads STT `"active"`, persists `Active`, and broadcasts SSE `Active` (F5!).
     6. Restarting Orchestra with persisted `Standby` passes `("POWER_BOOT_MODE", "standby")` to `dora start` (OQ2); restarting Rover with persisted `Standby` does NOT call `dora start`.

### Non-Functional
- Strictly loopback bind (`127.0.0.1`) for HTTP server; bounded channels (`capacity = 64`).

## Architecture & Non-Goals

```
  web_bridge (:3030 UI)
       │  HTTP POST /v1/power/{cmd,cycle-done}
       │  HTTP GET  /v1/power/{state,events (SSE)}   [127.0.0.1:3031 loopback only]
       ▼
  power_service (orchestra) ◄── Zenoh :7449 (no multicast) ──► power_service (rover)
       │  power/{entity}/cmd (queryable)                              │
       │  power/{entity}/state (reconciles F5!) + heartbeat           │
       ▼                                                              ▼
  DoraCtl (orchestra, --env POWER_BOOT_MODE=standby|awake)       DoraCtl (rover-kiwi, --env POWER_BOOT_MODE=awake|cycle_clip)
  HTTP 127.0.0.1:3031/health                                     HTTP 127.0.0.1:3032/health
```

- **Non-goals**: Modifying `web_bridge` (Phase 04), modifying Dora node binaries (Phase 03), modifying Dockerfiles/compose (Phase 05).

## Related Code Files

- **Modify**:
  - `common/power_service/Cargo.toml`
  - `common/power_service/src/lib.rs`
- **Create**:
  - `common/power_service/src/zenoh_link.rs`
  - `common/power_service/src/http_server.rs`
  - `common/power_service/src/orchestra_runner.rs`
  - `common/power_service/src/rover_runner.rs`
  - `common/power_service/src/main.rs`
  - `common/power_service/tests/service_integration.rs`

## Implementation Steps

### `power-service-zenoh-and-http`

1. Implement `common/power_service/src/zenoh_link.rs` (`scouting.multicast.enabled = false`, `:7449` Orchestra listen / Rover outbound dial, `power/{entity}/cmd` queryable, `power/{entity}/state` pub/sub, 30 s `power/orchestra/heartbeat`).
2. Implement `common/power_service/src/http_server.rs` (strict `127.0.0.1` bind, 5 s cached `/health` using PascalCase `"Running"`, Orchestra `/v1/power/{state,cmd,cycle-done,events}` SSE).
3. Implement `common/power_service/src/orchestra_runner.rs` (OQ2 `--env POWER_BOOT_MODE=standby` restore, F6 SSE-after-rover-accept cycle sequencing, F1 bounded terminal-clip wait before Rover stop, F5 `RoverStateReported(Active)` reconciliation, SIGTERM shutdown).
4. Implement `common/power_service/src/rover_runner.rs` (startup reconciliation, F2 `--env POWER_BOOT_MODE=awake|cycle_clip`, 30-min partition auto-wake publishing `Active` on `power/{entity}/state`, SIGTERM shutdown preserving `power-state.json`).
5. Implement `common/power_service/src/main.rs`.
6. Write `common/power_service/tests/service_integration.rs` covering all 6 scenarios above (including F1, F2, F5, F6, OQ2 proofs).

## Todo List

```evcrate-tasks
[
  {
    "id": "power-service-zenoh-and-http",
    "title": "Implement power_service Zenoh :7449 link, loopback HTTP/SSE server, orchestra/rover runners, and integration tests",
    "blocked_by": [
      "power-service-core-fsm"
    ],
    "allowed_files": [
      "common/power_service/Cargo.toml",
      "common/power_service/src/lib.rs",
      "common/power_service/src/zenoh_link.rs",
      "common/power_service/src/http_server.rs",
      "common/power_service/src/orchestra_runner.rs",
      "common/power_service/src/rover_runner.rs",
      "common/power_service/src/main.rs",
      "common/power_service/tests/service_integration.rs"
    ],
    "constraints": [
      "Bind HTTP server strictly to 127.0.0.1 (never 0.0.0.0); no browser-facing endpoints or wake-ticket JWT logic.",
      "Disable Zenoh multicast scouting (scouting.multicast.enabled=false) and use port :7449 by default (separate from :7447/:7448).",
      "Emit SSE CycleClip ONLY AFTER Rover's StartCycleClip query returns accepted:true (F6); at cycle end or mid-cycle Wake, wait boundedly for /cycle-done terminal clip signal before stopping Rover (F1).",
      "On Orchestra startup with persisted all-rovers-Standby, pass --env POWER_BOOT_MODE=standby to dora start (OQ2).",
      "Subscribe to power/*/state in Orchestra and reconcile inbound RoverStateReported(Active) (F5: cancel cycle timer, set STT active, persist Active, broadcast SSE).",
      "Healthcheck /health must return 200 OK in Active/LightSleep and Standby/CycleClip when cached dora list (PascalCase Running) matches desired state, and 503 on fault/mismatch.",
      "Graceful SIGTERM shutdown must preserve power-state.json.",
      "Approval-gated verification: do not run cargo commands without explicit user approval."
    ],
    "acceptance": [
      "power_service binary starts cleanly in POWER_ROLE=orchestra and POWER_ROLE=rover modes.",
      "Integration test proves Zenoh :7449 cmd/state/heartbeat, loopback HTTP+SSE, /health 200 in Active & Standby, SSE CycleClip ordered after rover accept (F6), --env POWER_BOOT_MODE=cycle_clip/awake/standby (F2/OQ2), bounded clip-done wait before rover stop (F1), partition auto-wake + Orchestra split-brain reconciliation on reconnect (F5), and restart preserving Standby."
    ],
    "verification": [
      "Approval-gated: cargo test -p power_service",
      "Approval-gated: cargo clippy -p power_service --all-targets -- -D warnings",
      "Approval-gated: cargo fmt --all -- --check"
    ]
  }
]
```

- [x] <!-- evcrate-task:power-service-zenoh-and-http --> Implement power_service Zenoh :7449 link, loopback HTTP/SSE server, orchestra/rover runners, and integration tests

## Completion Record (2026-12-10)

- Approved 2026-12-10 (“Approve with noted issues”) after review cycle 3: 8.8/10, 0 critical, 2 warnings, 2 suggestions ([review](../reports/evc-code-reviewer-261210-1206-standby-phase02-03-cycle3.md)).
- Reported checks: 268 passed, 0 failed, 3 ignored; formatting, clippy, and locked workspace check passed. Power-service retest also passed 30 unloaded and 30 loaded runs ([retest](../reports/evc-tester-261210-1201-standby-load-retest.md)).
- No live Dora or hardware execution claimed. Release-mode compilation with zero warnings was not reported; Phase 06 runtime acceptance remains pending. Review warnings W1/W2 are tracked in Phase 06.


## Success Criteria

- Full `cargo test -p power_service` (unit + live Zenoh/HTTP integration tests) passes cleanly once approved.
- `power_service` binary compiles in release mode with zero warnings.

## Risk Assessment

- **Split-brain after 30-min partition (F5)**: Eliminated by `RoverStateReported(Active)` reconciliation on Orchestra's `power/*/state` subscriber.
- **Premature cycle clip timeout (F6)**: Eliminated by emitting SSE `CycleClip` strictly after Rover accepts `StartCycleClip` and handling failed starts by re-arming timer + surfacing `last_error`.
- **Healthcheck storming `dora list`**: Mitigated by 5 s background probe cache using PascalCase `"Running"`.
- **Rollback**: Revert Phase 02 commit; no existing crate is modified.

## Security Considerations

- HTTP server binds `127.0.0.1` only; trust boundary matches local MongoDB `:27017` and Dora `:6013`/`:6014` (OQ3 tracked in `plan.md`).
- Zenoh `:7449` runs on the same trusted LAN/Tailscale boundary as dataflow Zenoh `:7447`; no secrets logged or transmitted.

## Next Steps

- Unblocks Phase 04 (`web-bridge-power-client-and-gating`) and Phase 05 (`docker-power-service-integration`).
