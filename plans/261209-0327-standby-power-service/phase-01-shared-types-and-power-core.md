# Phase 01: Shared Power Types & `power_service` Core FSM

## Context Links

- Overview: [plan.md](./plan.md)
- Brainstorm design: `plans/reports/brainstorm-261207-2334-deep-sleep-power-mode.md` (§18.1–18.2, §20.1–20.2)
- Simplification review: `plans/reports/agy-review-261208-2208-standby-design-simplify.md` (§2, §3.1–3.2, §3.4)
- Red-team review (Rev 1): `plans/reports/evc-code-reviewer-261209-0339-standby-power-service-plan-review.md` (F2, F5, F7, F9, OQ1, OQ2)
- Blocker plan (Step 0): `plans/261209-0239-standby-prereq-fixes/phase-04-dora-out-log-pruning.md` (`scripts/prune-dora-out.sh`)
- Source evidence:
  - `Cargo.toml` (workspace members and `[workspace.dependencies]`)
  - `robo_rover_lib/src/types/mod.rs` (shared type exports)
  - `robo_rover_lib/src/types/speech_types.rs` (`SttState` lines 20–26) & `robo_rover_lib/src/types/speech_types_tests.rs`
  - `dora-cli-1.2.0/src/env_overrides.rs:4-16` & `start/mod.rs:79-93,287` (`dora start --env KEY=VALUE` propagates to daemon-spawned nodes; child-process env does NOT; `--env` rejects `$` and parses numeric strings as numbers)
  - `dora-cli-1.2.0/src/command/list.rs:218-222` & `dora-message-1.2.0/src/coordinator_to_cli.rs:259-264` (`dora list --format json` emits NDJSON with PascalCase `status`: `"Running" | "Finished" | "Failed"` and includes finished rows unless filtered)
  - `dora-cli-1.2.0/src/command/param/set.rs:28-83` & `dora-daemon-1.2.0/src/coordinator_events.rs:65-88` (`param set` can transiently fail `"node <id> not connected"` right after `dora start --detach`)
  - `dora-cli-1.2.0/src/command/stop.rs:28-45,140,158` & `common.rs:58-74` (`dora stop` can exit non-zero if a node needed SIGTERM even though the dataflow stopped)
  - `dora-cli-1.2.0/src/command/up.rs:93-184` (`DORA_COORDINATOR_PORT` env propagation)

## Overview

- **Priority**: P1 (Foundation for all downstream phases)
- **Status**: Done (2026-12-10)
- **Effort**: 7.5h (`power-shared-types`: 1.5h, `power-service-core-fsm`: 6h)
- **Goal**: Define validated shared power wire contracts in `robo_rover_lib` (including `SttState::Standby`, `PowerBootMode::Standby`, `PowerReasonCode::NotSelectedRover`), scaffold `common/power_service`, implement the `DoraCtl` trait + hardened CLI adapter (`--env KEY=VALUE`, `param_set` `"not connected"` retry, `stop` non-zero fallback `list()` check, NDJSON PascalCase `"Running"` filtering), single-owner actor FSM (including `SetCycleInterval` in `Active`/`LightSleep` and `RoverStateReported(Active)` partition reconciliation), atomic `power-state.json` persistence, and `prune-dora-out.sh` helper — proved with deterministic mock-`DoraCtl` unit tests.

## Key Insights

- **F2 (`dora start --env KEY=VALUE`)**: Verified in `dora-cli-1.2.0/src/env_overrides.rs:4-16` and `start/mod.rs:79-93` — daemon-spawned nodes inherit the *daemon's* env, NOT `dora start`'s child-process env. `DoraCliCtl::start` MUST pass `extra_env` as repeated `--env KEY=VALUE` flags (merging into dataflow-level `env:` with zero YAML edits). Values MUST NOT contain `$` and MUST NOT look purely numeric (use string values like `"awake"`, `"cycle_clip"`, `"standby"`).
- **F7 (Dora CLI edge cases)**:
  - `dora list --format json` emits **NDJSON** (one JSON object per line, NOT an array) including `Finished`/`Failed` rows, with PascalCase `"Running" | "Finished" | "Failed"` (`coordinator_to_cli.rs:259-264`). `DoraCliCtl::list()` parses line-by-line (or passes `--status running` / filters `status == "Running"`), ignoring `Finished` and `Failed` rows when determining running dataflows.
  - `dora param set` right after `dora start --detach` can transiently return `"not connected"` (`coordinator_events.rs:65-88`). `DoraCliCtl::param_set()` retries on `"not connected"` with `250 ms` backoff up to `5 s`.
  - `dora stop` can exit non-zero if any node required `SIGTERM` even after the dataflow stopped (`stop.rs:140,158`). `DoraCliCtl::stop()` checks `list()` on non-zero exit: if the named dataflow is no longer `"Running"`, log `warn!` and treat `stop()` as `Ok(())` instead of entering `Error`.
- **F5 (Partition auto-wake reconciliation)**: When Rover self-wakes locally after a 30-min partition and later heartbeats `Active`, Orchestra must reconcile via `{Standby | LightSleep | Unreachable | Error} + RoverStateReported(Active)` -> cancel cycle timer, reload STT (`"active"`), persist `Active`, and broadcast SSE `power_state`.
- **OQ2 (`POWER_BOOT_MODE=standby`)**: On Orchestra startup restoring a persisted all-rovers-Standby state, Orchestra passes `--env POWER_BOOT_MODE=standby` to `dora start` so `central-speech-recognizer` skips loading ~200 MiB Sherpa-ONNX until `power_mode="active"`.
- **Crate path**: `common/power_service` matches `common/web_bridge` and automatically rides `COPY common common/` in both Dockerfiles.

## Requirements

### Functional
1. **`robo_rover_lib/src/types/power_types.rs`**:
   - Constants: `POWER_PROTOCOL_VERSION: u8 = 1`, `DEFAULT_STANDBY_CYCLE_INTERVAL_SECS: u64 = 900` (15 min), `MIN_STANDBY_CYCLE_INTERVAL_SECS: u64 = 300` (5 min), `MAX_STANDBY_CYCLE_INTERVAL_SECS: u64 = 86_400` (24 h), `DEFAULT_CYCLE_CLIP_SECONDS: u64 = 10`, `DEFAULT_PARTITION_WAKE_SECS: u64 = 1_800` (30 min).
   - Enums (`#[serde(rename_all = "snake_case")]`):
     - `PowerRole`: `Orchestra | Rover`
     - `PowerMode`: `Active | LightSleep | Standby | CycleClip | Waking | Unreachable | Error`
     - `PowerBootMode`: `Awake | CycleClip | Standby` (`as_env_str()` -> `"awake" | "cycle_clip" | "standby"` — non-numeric, `$`-free strings per F2 & OQ2)
     - `PowerReason`: `Manual | StandbyCycle | PartitionAutoWake | StartupRestore | ErrorRecovery`
     - `PowerReasonCode`: `InvalidRequest | InvalidEntity | InvalidInterval | BusyTransition | AlreadyInState | NotSelectedRover | RoverUnreachable | DoraCliError | Timeout | RoverInStandby | RoverInLightSleep`
     - `PowerAction` (`#[serde(tag = "action", rename_all = "snake_case")]`): `SetLightSleep`, `SetStandby { cycle_interval_s: Option<u64> }`, `Wake`, `SetCycleInterval { cycle_interval_s: u64 }`, `StartCycleClip { cycle_id: String, clip_seconds: u64 }`, `StopToStandby`, `GetState`.
   - Structs: `PowerCommandRequest`, `PowerStateSnapshot`, `PowerCommandReply`, `CycleClipDoneRequest` with `validate()` helpers (checking protocol version, UUID `request_id`, entity ID, interval `300..=86400`, non-empty `cycle_id`, `clip_seconds` `1..=60`).
   - Update `robo_rover_lib/src/types/speech_types.rs` + `speech_types_tests.rs` (F9): add `SttState::Standby` (`"standby"`) and round-trip test.
2. **`common/power_service` core**:
   - `PowerConfig::from_env()`: reads `POWER_ROLE`, `ENTITY_ID` / `POWER_MANAGED_ROVERS`, `POWER_DATAFLOW_NAME`, `POWER_DATAFLOW_YAML`, `POWER_STATE_FILE`, `POWER_HTTP_PORT`, `POWER_ZENOH_LISTEN`, `POWER_ZENOH_CONNECT`, `POWER_MANAGE_DAEMON`, `POWER_PRUNE_SCRIPT`, `POWER_DORA_OUT_DIR`, `POWER_PRUNE_KEEP`, `POWER_CYCLE_CLIP_SECONDS`, `POWER_PARTITION_WAKE_SECS`, `DORA_BIN`, `DORA_COORDINATOR_PORT`. Fail-fast on invalid values; never log secrets.
   - `DoraCtl` async trait (mockable):
     - `up(&self) -> Result<()>` (timeout 15 s; sets `DORA_ZENOH_MULTICAST=off` on `dora up` subprocess)
     - `start(&self, yaml: &Path, name: &str, extra_env: &[(&str, &str)]) -> Result<()>` (`dora start <yaml> --name <name> --detach` + repeated `--env KEY=VALUE` flags per F2; validates keys non-empty and values contain no `$` and are not purely numeric; NO child-process env propagation for `extra_env`; timeout 30 s)
     - `stop(&self, name: &str, grace: Duration) -> Result<()>` (`dora stop --name <name> --grace-duration <N>s`, default 20 s, timeout `grace + 25 s`; on non-zero exit, verifies via `list()` whether `name` is still `"Running"` — if already stopped, logs `warn!` and returns `Ok(())` per F7)
     - `list(&self) -> Result<Vec<DataflowEntry>>` (`dora list --format json`, timeout 10 s; parses NDJSON line-by-line, provides `is_running(&entry)` matching PascalCase `"Running"` and ignoring `"Finished"`/`"Failed"` per F7)
     - `param_set(&self, dataflow: &str, node: &str, key: &str, json_value: &str) -> Result<()>` (`dora param set <node> <key> <json_value> -d <dataflow>`, timeout 10 s; retries on stderr containing `"not connected"` with 250 ms backoff up to 5 s per F7)
     - `clean(&self) -> Result<()>` (best-effort `dora clean`, timeout 10 s)
     - `Command::kill_on_drop(true)` on every subprocess.
   - `PowerStateStore` (`persistence.rs`): atomic save (`<path>.tmp.<pid>` + `sync_all()` + `fs::rename`), corrupt-file quarantine to `.corrupt` + fallback `Active`.
   - `OutPruner` (`pruner.rs`): trait + `ScriptOutPruner` invoking `scripts/prune-dora-out.sh --keep <N> <out_dir>` (15 s timeout, non-fatal warning on error so wake is never blocked).
   - `PowerFsm` (`state_machine.rs`): single-owner serialized transitions, explicit transition table including `SetCycleInterval` in `Active`/`LightSleep` (F9) and `RoverStateReported(Active)` reconciliation on Orchestra (F5), idempotent duplicates, race handling, startup reconciliation (using `--env POWER_BOOT_MODE=standby` for Orchestra when all rovers persisted `Standby`, per OQ2).

### Non-Functional
- Zero coordinator WS client code; zero `dora-coordinator` / `dora-daemon` crate dependencies.
- Pure unit tests run completely offline without `dora`, Zenoh, Docker, or hardware.

## Architecture & Non-Goals

```
                  ┌──────────────────────────────────────┐
                  │  PowerActor (single owner mailbox)   │
  Commands ──────►│  - PowerFsm (explicit table)         │
  Cycle ticks ───►│  - Serialized transitions            │
  Rover state ───►│  - PowerStateStore (atomic JSON)     │
  Partition ─────►│  - OutPruner (prune keep 10)         │
                  │  - Arc<dyn DoraCtl> (CLI / Mock)     │
                  └──────────────────┬───────────────────┘
                                     ▼
                       watch::Sender<PowerStateSnapshot>
```

### Explicit State Transition Table (Per Managed Rover)

| Current Mode | Event / Action | Next Mode | Side Effects |
|---|---|---|---|
| `Active` | `SetLightSleep` | `LightSleep` | Rover `param set` `power_mode='"light"'` on 4 heavy nodes; persist |
| `Active` \| `LightSleep` | `SetCycleInterval{s}` | *(unchanged)* | **(F9)** Validate `300..=86400`, store `cycle_interval_s` for next Standby, persist |
| `Active` \| `LightSleep` | `SetStandby{interval?}` | `Standby` | Rover `dora stop --name rover-kiwi --grace-duration 20s` + `clean`; Orchestra `param set` STT `'"standby"'` (if all rovers standby); arm cycle timer; persist |
| `Active` | `Wake` | `Active` | Idempotent (`AlreadyInState`), no-op |
| `LightSleep` | `SetLightSleep` | `LightSleep` | Idempotent (`AlreadyInState`), no-op |
| `LightSleep` | `Wake` | `Active` | Rover `param set` `power_mode='"active"'` on 4 heavy nodes; persist |
| `Standby` | `SetStandby{interval?}` | `Standby` | Idempotent (`AlreadyInState`); update interval & reschedule if supplied; persist |
| `Standby` | `SetCycleInterval{s}` | `Standby` | Validate `300..=86400`, update `next_cycle_at_ms`, persist |
| `Standby` | `CycleTick` / `StartCycleClip` | `CycleClip` | Prune `out/` (keep 10) → Rover `dora start --env POWER_BOOT_MODE=cycle_clip`; arm 60 s cycle guard |
| `Standby` | `Wake` \| `PartitionAutoWake` | `Waking` → `Active` | Prune `out/` (keep 10) → Rover `dora start --env POWER_BOOT_MODE=awake`; Orchestra STT `'"active"'`; persist |
| `Standby` \| `LightSleep` \| `Unreachable` \| `Error` | `RoverStateReported(Active)` *(Orchestra, F5)* | `Active` | Cancel cycle timer, Orchestra `param set` STT `'"active"'`, clear `last_error`, persist `Active`, broadcast SSE `power_state` |
| `CycleClip` | `CycleDone` \| `CycleTimeout` | `Standby` | Wait clip terminal (bounded, handled before Rover stop) → Rover `dora stop --grace-duration 20s` + `clean`; advance `next_cycle_at_ms`; persist |
| `CycleClip` | `Wake` | `Waking` → `Active` | Cancel standby return → stop clip & Rover `dora stop --grace-duration 20s` → prune `out/` → Rover `dora start --env POWER_BOOT_MODE=awake`; Orchestra STT `'"active"'`; persist |
| `CycleClip` \| `Waking` | `SetLightSleep` \| `SetStandby` | *(unchanged)* | Reject `BusyTransition` |
| `Error` \| `Unreachable` | `Wake` | `Waking` → `Active` | Recovery: ensure `dora up`, prune, `dora start --env POWER_BOOT_MODE=awake`, STT `'"active"'` |
| `Error` \| `Unreachable` | `SetStandby` | `Standby` | Recovery: `dora stop` (verify via `list()`), persist `Standby` |
| *Any* | CLI error / timeout | `Error` | Record `last_error`, persist, return `accepted: false` (`DoraCliError` / `Timeout`) |

- **Non-goals**: Zenoh networking, HTTP `/health`, `main.rs` daemon loop (Phase 02); Dora node `ParamUpdate` handlers (Phase 03); `web_bridge`/UI (Phase 04); Docker files (Phase 05).

## Related Code Files

- **Create (`power-shared-types`)**:
  - `robo_rover_lib/src/types/power_types.rs`
- **Modify (`power-shared-types`)**:
  - `robo_rover_lib/src/types/mod.rs`
  - `robo_rover_lib/src/types/speech_types.rs`
  - `robo_rover_lib/src/types/speech_types_tests.rs` *(added per F9)*
- **Modify (`power-service-core-fsm`)**:
  - `Cargo.toml`
- **Create (`power-service-core-fsm`)**:
  - `common/power_service/Cargo.toml`
  - `common/power_service/src/lib.rs`
  - `common/power_service/src/config.rs`
  - `common/power_service/src/dora_ctl.rs`
  - `common/power_service/src/persistence.rs`
  - `common/power_service/src/pruner.rs`
  - `common/power_service/src/state_machine.rs`

## Implementation Steps

### `power-shared-types`

1. Create `robo_rover_lib/src/types/power_types.rs` with protocol constants, enums (`PowerRole`, `PowerMode`, `PowerBootMode::{Awake, CycleClip, Standby}`, `PowerReason`, `PowerReasonCode` including `NotSelectedRover`, `PowerAction`), structs (`PowerCommandRequest`, `PowerStateSnapshot`, `PowerCommandReply`, `CycleClipDoneRequest`), Zenoh topic helpers (`power_cmd_key`, `power_state_key`), and `validate()` methods.
2. Add `#[cfg(test)] mod tests` in `power_types.rs` verifying JSON round-trips (including `PowerBootMode::Standby` -> `"standby"` and `PowerReasonCode::NotSelectedRover` -> `"not_selected_rover"`), interval validation (`299` rejected, `300` accepted, `86401` rejected), invalid UUID/entity rejection, and Zenoh topic keys.
3. Export `pub mod power_types; pub use power_types::*;` in `robo_rover_lib/src/types/mod.rs`.
4. Add `Standby` variant to `SttState` in `robo_rover_lib/src/types/speech_types.rs` and add round-trip unit test for `SttState::Standby` <-> `"standby"` in `robo_rover_lib/src/types/speech_types_tests.rs`.

### `power-service-core-fsm`

1. Add `"common/power_service"` under `# Common` in root `Cargo.toml`.
2. Create `common/power_service/Cargo.toml` (`name = "power_service"`, lib + bin `power_service`) using locked workspace dependencies (`tokio`, `axum = "0.7"`, `async-trait`, `serde`, `serde_json`, `eyre`, `tracing`, `tracing-subscriber`, `uuid`, `zenoh`, `zenoh-config`, dev `tempfile = "3"`).
3. Create `common/power_service/src/config.rs` implementing `PowerConfig::from_env()` with strict validation and zero secret logging.
4. Create `common/power_service/src/dora_ctl.rs`:
   - `DataflowEntry { uuid, name, status }` + `is_running(&self) -> bool { self.status == "Running" }`.
   - `#[async_trait] pub trait DoraCtl: Send + Sync` (`up`, `start`, `stop`, `list`, `param_set`, `clean`).
   - `DoraCliCtl`:
     - `start()` builds repeated `--env KEY=VALUE` args (F2), validates values have no `$` and do not parse as numbers (`f64`/`i64`), and does NOT pass `extra_env` via `.env(...)`.
     - `list()` parses NDJSON line-by-line, ignoring `"Finished"` / `"Failed"` when checking running status (F7).
     - `param_set()` retries when stderr contains `"not connected"` (250 ms backoff, max 5 s total, F7).
     - `stop()` on non-zero exit calls `list()`: if target dataflow is not `"Running"`, logs `warn!` and returns `Ok(())`; else returns `Err` (F7).
     - Every command uses `kill_on_drop(true)` and bounded `tokio::time::timeout`.
   - Unit tests in `dora_ctl.rs`: fixture NDJSON with PascalCase `"Running"`, `"Finished"`, `"Failed"` rows; `--env` arg builder rejecting `$` and numeric values while accepting `"cycle_clip"`/`"standby"`/`"awake"`; `param_set` `"not connected"` retry sequence; `stop()` non-zero exit verified stopped via `list()`.
   - `pub mod mock` (`MockDoraCtl`) recording every call (including `--env` pairs) with injectable failures/delays.
5. Create `common/power_service/src/persistence.rs` (atomic `tmp` + `sync_all` + `rename`, corrupt quarantine) + `tempfile` tests.
6. Create `common/power_service/src/pruner.rs` (`OutPruner` trait + `ScriptOutPruner` + `RecordingOutPruner`).
7. Create `common/power_service/src/state_machine.rs`:
   - Implement `RoverPowerController` and `OrchestraPowerCoordinator` with explicit transition table including:
     - `SetCycleInterval` accepted in `Active`, `LightSleep`, and `Standby` (F9).
     - `RoverStateReported(Active)` reconciliation from `{Standby | LightSleep | Unreachable | Error}` cancelling cycle timer, calling Orchestra STT `param_set(..., "\"active\"")`, persisting `Active`, and emitting state update (F5).
     - Startup reconciliation passing `--env POWER_BOOT_MODE=standby` to Orchestra `dora start` when all managed rovers persisted `Standby` (OQ2).
   - Comprehensive `#[tokio::test]` suite in `state_machine.rs` covering all transitions, `SetCycleInterval` in `Active`/`LightSleep` carried into next `Standby`, `RoverStateReported(Active)` partition reconciliation (F5), `POWER_BOOT_MODE=standby` startup restore (OQ2), idempotent duplicates, `CycleTick` vs `Wake` vs `PartitionAutoWake` races, CLI failure/timeout recovery, pre-start log pruning order, and restart preserving `Standby`.
8. Wire exports in `common/power_service/src/lib.rs`.

## Todo List

```evcrate-tasks
[
  {
    "id": "power-shared-types",
    "title": "Add shared power protocol types (incl. PowerBootMode::Standby, NotSelectedRover) and SttState::Standby in robo_rover_lib",
    "blocked_by": [],
    "allowed_files": [
      "robo_rover_lib/src/types/power_types.rs",
      "robo_rover_lib/src/types/mod.rs",
      "robo_rover_lib/src/types/speech_types.rs",
      "robo_rover_lib/src/types/speech_types_tests.rs"
    ],
    "constraints": [
      "Keep all existing robo_rover_lib wire types and JSON layouts strictly backward compatible.",
      "Enforce cycle_interval_s minimum 300s (5 min) and default 900s (15 min) in validation helpers.",
      "PowerBootMode env strings must be non-numeric and contain no '$' (awake, cycle_clip, standby) for dora start --env compatibility.",
      "Do not modify recording_types.rs or tts_types.rs.",
      "Approval-gated verification: do not run cargo commands without explicit user approval."
    ],
    "acceptance": [
      "robo_rover_lib exports PowerRole, PowerMode, PowerBootMode (Awake/CycleClip/Standby), PowerAction, PowerReason, PowerReasonCode (including NotSelectedRover), PowerCommandRequest, PowerCommandReply, PowerStateSnapshot, CycleClipDoneRequest, and Zenoh key helpers.",
      "SttState includes Standby variant serializing as \"standby\", covered in speech_types_tests.rs.",
      "Unit tests validate JSON round-trips, interval bounds (>=300s), UUID/entity validation, and topic key formatting."
    ],
    "verification": [
      "Approval-gated: cargo test -p robo_rover_lib",
      "Approval-gated: cargo clippy -p robo_rover_lib --all-targets -- -D warnings",
      "Approval-gated: cargo fmt --all -- --check"
    ]
  },
  {
    "id": "power-service-core-fsm",
    "title": "Create common/power_service crate with hardened DoraCtl (--env, retries, NDJSON), atomic store, pruner, and FSM unit tests",
    "blocked_by": [
      "power-shared-types"
    ],
    "allowed_files": [
      "Cargo.toml",
      "common/power_service/Cargo.toml",
      "common/power_service/src/lib.rs",
      "common/power_service/src/config.rs",
      "common/power_service/src/dora_ctl.rs",
      "common/power_service/src/persistence.rs",
      "common/power_service/src/pruner.rs",
      "common/power_service/src/state_machine.rs"
    ],
    "constraints": [
      "Drive Dora solely via CLI subprocesses behind DoraCtl trait (no coordinator WS client, no dora-coordinator/dora-daemon crate deps).",
      "Pass extra_env on DoraCliCtl::start via repeated --env KEY=VALUE flags (NOT child-process env); reject '$' and numeric-looking values.",
      "Parse dora list --format json as NDJSON matching PascalCase \"Running\" and ignoring \"Finished\"/\"Failed\"; retry param_set on \"not connected\" (250ms backoff up to 5s); on non-zero stop() exit verify via list() before declaring Error.",
      "Set kill_on_drop(true) and explicit tokio::time::timeout on every subprocess call; atomic tmp+sync+rename for power-state.json; invoke OutPruner before every dora start.",
      "Never read or log .env secrets.",
      "Approval-gated verification: do not run cargo commands without explicit user approval."
    ],
    "acceptance": [
      "common/power_service builds as workspace member and exposes mockable DoraCtl and OutPruner traits.",
      "dora_ctl unit tests pass on fixture NDJSON (Running/Finished/Failed), --env validation/formatting, param_set not-connected retry, and stop() non-zero fallback list() check.",
      "FSM implements all transitions including SetCycleInterval in Active/LightSleep, Orchestra RoverStateReported(Active) partition reconciliation (cancels cycle timer, sets STT active, persists Active), and Orchestra --env POWER_BOOT_MODE=standby startup restore.",
      "Unit tests with MockDoraCtl pass for transitions, idempotency, cycle/wake/partition races, CLI failure/timeout recovery, pre-start pruning order, and restart state restoration keeping Standby."
    ],
    "verification": [
      "Approval-gated: cargo test -p power_service --lib",
      "Approval-gated: cargo clippy -p power_service --all-targets -- -D warnings",
      "Approval-gated: cargo fmt --all -- --check"
    ]
  }
]
```

- [x] <!-- evcrate-task:power-shared-types --> Add shared power protocol types (incl. PowerBootMode::Standby, NotSelectedRover) and SttState::Standby in robo_rover_lib
- [x] <!-- evcrate-task:power-service-core-fsm --> Create common/power_service crate with hardened DoraCtl (--env, retries, NDJSON), atomic store, pruner, and FSM unit tests

## Success Criteria

- `cargo test -p robo_rover_lib` and `cargo test -p power_service --lib` pass with zero warnings under `clippy -D warnings` once approved.
- All CLI edge cases (F2, F7), partition reconciliation (F5), active-state interval storage (F9), and `--env POWER_BOOT_MODE=standby` restore (OQ2) are proved deterministically via unit tests.

## Risk Assessment

- **Dora CLI `--env` parsing quirks (F2)**: Guarded by rejecting `$` and numeric-looking values in `DoraCliCtl::start` and restricting boot modes to string enums (`awake`, `cycle_clip`, `standby`).
- **Transient `"not connected"` / SIGTERM exit codes (F7)**: Guarded by bounded 250 ms/5 s retry on `param_set` and post-`stop()` `list()` status check.
- **Corrupt state file on crash**: Atomic write (`tmp` + `sync_all` + `rename`) + `.corrupt` quarantine fallback.
- **Rollback**: Remove `common/power_service/` and revert `Cargo.toml` + `robo_rover_lib` commits.

## Security Considerations

- Strictly validate `entity_id`, UUID `request_id`, `cycle_interval_s` (`300..=86400`), and `--env` keys/values before passing into CLI args or Zenoh keys.
- Pass all `dora` arguments via `Command::arg(...)` arrays — never shell interpolation.

## Next Steps

- `power-shared-types` unblocks Phase 03 (all 5 parallel node `ParamUpdate` tasks) and `power-service-core-fsm`.
- `power-service-core-fsm` unblocks Phase 02 (`power-service-zenoh-and-http`).

## Completion Notes

- **Delivered (`power-shared-types`)**: `robo_rover_lib/src/types/power_types.rs` (+ `mod.rs` export); `SttState::Standby` in `speech_types.rs` & round-trip test in `speech_types_tests.rs`.
- **Delivered (`power-service-core-fsm`)**: root `Cargo.toml` workspace member + `common/power_service` crate modules (`config`, `dora_ctl`, `persistence`, `pruner`, `state_machine` + actor/drain/orchestra/rover submodules).
- **Deviation**: `zenoh`, `axum`, `tracing-subscriber`, and `[[bin]]` target deferred from `common/power_service/Cargo.toml` to Phase 02 per YAGNI.
- **Review & tests**: User-approved; review cycle 2 (`plans/reports/evc-code-reviewer-261210-0436-standby-phase01-core-review-cycle2.md`) 9.3/10, 0 critical, 17/17 transitions & 7/7 acceptance met; `robo_rover_lib` 59+1 tests, `power_service` 52 tests, clippy+fmt clean.
- **Runtime evidence**: Mock-`DoraCtl` unit tests only; no real `dora` / Zenoh runtime evidence yet (Phase 06).
- **Phase 02 carry-over (drain)**: `PowerActor::spawn` leaves `NoopCycleDrainWaiter` unless `.with_notify_cycle_drain` chained (or auto-attach) — wire `NotifyCycleDrainWaiter` into `OrchestraPowerCoordinator`.
- **Phase 02 carry-over (SSE)**: SSE loop must handle broadcast `RecvError::Lagged` by resyncing from `latest_snapshots()`.
- **Phase 02 carry-over (`/v1/power/cycle-done`)**: Must call `actor.cycle_done()` / `notify_cycle_done()`, not `PowerAction::StopToStandby`.
- **Phase 02 carry-over (polish)**: Fix empty `cycle_id` guard asymmetry on Orchestra `CycleDone`; clear drain entry on drain timeout; replace `dora_ctl.rs:515` real-time sleeps (`tokio` `test-util` not enabled).
