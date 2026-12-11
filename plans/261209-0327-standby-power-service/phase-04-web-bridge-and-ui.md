# Phase 04: `web_bridge` Integration & UI Power Controls

## Context Links

- Overview: [plan.md](./plan.md)
- Phase 01: [phase-01-shared-types-and-power-core.md](./phase-01-shared-types-and-power-core.md) (`power_types.rs`, `NotSelectedRover`)
- Phase 02: [phase-02-zenoh-link-and-health.md](./phase-02-zenoh-link-and-health.md) (loopback HTTP+SSE on `127.0.0.1:3031`)
- Blocker plan (Step 0): `plans/261209-0239-standby-prereq-fixes/phase-01-rover-command-safety.md` (D1b 500 ms stale servo timeout; NO Emergency mapping) & `phase-05-web-bridge-event-driven-loops.md` (`Notify` queues + `events.recv_async()`)
- Red-team review (Rev 1): `plans/reports/evc-code-reviewer-261209-0339-standby-power-service-plan-review.md` (F1, F3, F6, F8, F10, OQ1, OQ4)
- Related plans (serialize!): `plans/260326-0157-web-bridge-auth-improvements`, `plans/260916-1358-recording-duration-limit-deadlock-fix`
- Source evidence:
  - `CLAUDE.md:147-153` ("When adding new commands/telemetry" 5-step checklist)
  - `common/web_bridge/Cargo.toml` (`axum 0.7`, `tokio`, `socketioxide`, `reqwest 0.12` locked in `Cargo.lock`)
  - `common/web_bridge/src/main.rs`: Socket.IO handlers (`1638–2300`), direct `tts_config_command` send via `node_handle` (`1880–1902`, NO queue in `SharedState`), `voice_command_audio` (`2132`), `video_sequences` (`3238,3543`), `recording_session_command_result` & `recording_session_status` (`4033–4152`), `scheduled_recording_intent` (`4153–4175`), `main.rs:5874` durable manual-stop retry (LEAVE UNTOUCHED)
  - `orchestra/media_recorder/src/session-manager.rs:219,360-387,454-457,653-656` (`duration_ms` stays `0` until finalization; no frame-stall timeout once FFmpeg starts; holds `sessions[entity_id]` until explicit Stop)
  - `common/web_bridge/src/scheduled-recording-coordinator.rs:78-94,827-849` (`CoordinatorEffect::Feedback(RecordingCoordinatorFeedback)`)
  - `common/web_bridge/src/media-demand-registry.rs`, `voice_runtime.rs`, `recording-socket.rs`
  - `orchestra/zenoh_bridge/src/main.rs:601-603,1023-1031` (routes `rover_command_web`/`arm_command_web`/`tracking_command_web` to `selected_entity` only -> motivates OQ1 single-selected-rover limit)
  - External UI checkout: `/home/loidinh/WS/glean-hub/embed-app/robo-control-app/` (`AGENTS.md`, `src/shared/types/`, `src/hooks/use-power-state.ts`, `src/components/pages/RoboRoverControl.tsx`)

## Overview

- **Priority**: P1 (Connects UI `:3030` to Orchestra `power_service`, enforces 5-step pre-stop safety + active-recording drain, gates standby commands, drives 10 s cycle clips with first-frame wait and local clip timer, performs `voice_status`-driven wake resync, and specifies UI controls)
- **Status**: Done (2026-12-10)
- **Effort**: 8h (`web-bridge-power-client-and-gating`: 3.5h, `web-bridge-cycle-clip-and-wake-resync`: 3h, `ui-power-controls-and-contract`: 1.5h)
- **Goal**: Integrate `web_bridge` with local Orchestra `power_service` over loopback HTTP+SSE (`127.0.0.1:3031`), enforce single-selected-rover power scope (`not_selected_rover`), implement the hardened 5-step pre-stop sequence (`pre_stopping` gate + active recording stop & wait + `DisableDetection`/Stop + 600 ms settle + **re-send** Stop + 100 ms flush), gate all rover-bound commands (including `voice_command_audio`), implement `CycleClipManager` (bounded ~20 s first-frame wait + local `clip_seconds` timer armed on first `Recording` status + terminal status before `/cycle-done`), implement `voice_status`-driven TTS config replay + `video_sequences`/`MediaDemandRegistry` wake resync + explicit non-retryable scheduler feedback in Standby, and publish the external UI contract.

## Key Insights

- **F1 (Why `duration_ms >= 10000` fails & recorder wedge prevention)**: Verified in `orchestra/media_recorder/src/session-manager.rs:219,653` — `status.duration_ms` remains `0` throughout `Recording` and is populated only on finalization, AND once FFmpeg starts it has no frame-stall timeout (stopping Rover while recording leaves `sessions[entity_id]` wedged forever with `AlreadyRecording`!). Therefore:
  1. `CycleClipManager` arms a local `tokio::time::sleep(Duration::from_secs(clip_seconds))` upon receiving the FIRST `RecordingSessionState::Recording` status, sends `RecordingSessionAction::Stop { recording_id }` when it fires, and cancels the timer on Wake or any terminal status.
  2. Pre-stop before `SetStandby` MUST also stop any active manual or scheduled recording for `entity_id` and await its terminal status (`Completed`/`Failed`, bounded `<= 18 s`, exceeding `RECORDING_FINALIZATION_TIMEOUT_SECONDS=15`) before forwarding `SetStandby`.
  3. At cycle end (and mid-clip Wake), `web_bridge` sends `POST /v1/power/cycle-done` ONLY after the clip reaches terminal status so Rover stops cleanly without wedging `media_recorder`.
- **F3 (Why `RoverCommand::Stop` MUST be re-sent AFTER the 600 ms settle)**: Verified in `rover-kiwi/rover-kiwi-dataflow.yml:215-225` — `rover_controller` has NO timer input; Step 0 D1b checks 500 ms `servo_command` staleness ONLY when a new event arrives! Sending `Stop` at `T=0` loses to a fresh `High` servo command; sleeping 600 ms without re-sending never wakes `rover_controller`. Re-sending `RoverCommand::Stop` + `ArmCommand::Stop` AFTER the 600 ms settle (while a local `pre_stopping` gate blocks concurrent UI drive/tracking/arm commands) triggers D1b expiry and emits live `Stop` before `dora stop`.
- **F6 (First-frame wait before `RecordingSessionAction::Start`)**: `RECORDING_STARTUP_TIMEOUT_SECONDS=10` (`docker-compose.yml:81`) is shorter than cold rover boot + GStreamer warmup. `CycleClipManager` waits for the first `video_frame` from `entity_id` (bounded `~20 s`, replaying `TargetedMediaControl` every `~1 s`) BEFORE sending `RecordingSessionAction::Start`. On timeout/failure: release demand, POST `/v1/power/cycle-done { succeeded: false, detail }`, so Orchestra stops Rover, re-arms cycle timer, and surfaces `last_error`.
- **F8 (`voice_status`-driven TTS config replay via `node_handle`)**: `SharedState` has NO `tts_config_command` queue — `main.rs:1885-1902` sends `TtsConfigCommand` directly via `node_handle.lock().send_output(tts_config_command_output, ...)`. One-shot replay on SSE `Active` races Rover boot and gets dropped by Zenoh. Instead, `VoiceRuntimeState::reset_rover_for_wake` marks `pending_config_replay` for `entity_id`, and the `voice_status` handler replays `TtsConfigCommand` via `node_handle` whenever `voice_status` reports `applied_revision < desired_revision`!
- **F10 (Scheduler feedback & `voice_command_audio` gating)**: Suppressing `scheduled_recording_intent` silently causes scheduler hot-retries; instead emit non-retryable `CoordinatorEffect::Feedback(RecordingCoordinatorFeedback { accepted: false, applied: false, retryable: false, reason_code: Some(RecordingScheduleReasonCode::Unavailable), detail: Some("rover_in_standby") })`. Also include `voice_command_audio` (`main.rs:2132`) in the gated Socket.IO events.
- **OQ1 (Single-selected-rover limit)**: `orchestra/zenoh_bridge/src/main.rs:1023-1031` routes `rover_command_web`/`arm_command_web`/`tracking_command_web` strictly to `selected_entity`. Therefore `web_bridge` rejects `SetStandby`, `Wake`, or `SetLightSleep` when `req.entity_id != selected_entity` with `PowerReasonCode::NotSelectedRover` (`"not_selected_rover"`), documented as a known limit.
- **CLAUDE.md 5-step checklist**: (1) `robo_rover_lib/src/types/power_types.rs` (Phase 01); (2) dataflow Zenoh bridges untouched (power uses `:7449`); (3) Socket.IO `power_command`/`power_state`/`power_command_result` in `web_bridge`; (4) external UI `/home/loidinh/WS/glean-hub/embed-app/robo-control-app/`; (5) `POWER_SERVICE_URL` & `POWER_PRE_STOP_SETTLE_MS` in `orchestra/orchestra-dataflow.yml`.

## Requirements

### Task 1 (`web-bridge-power-client-and-gating`)
1. Add `reqwest = { version = "0.12", default-features = false, features = ["json", "stream", "http1"] }` to `common/web_bridge/Cargo.toml`.
2. Create `common/web_bridge/src/power_client.rs`:
   - `PowerClient` holding `reqwest::Client`, `base_url` (`POWER_SERVICE_URL`, default `http://127.0.0.1:3031`), `Arc<RwLock<HashMap<String, PowerStateSnapshot>>>` cache, and `Arc<RwLock<HashSet<String>>>` `pre_stopping_entities` gate (F3).
   - `fetch_states()` (`GET /v1/power/state`, 5 s), `send_command()` (`POST /v1/power/cmd`, ≥180 s; open review follow-up, worst-case mid-cycle Wake ~168 s), `notify_cycle_done()` (`POST /v1/power/cycle-done`, 10 s), and `spawn_power_event_listener(...)` (SSE `GET /v1/power/events` with 1 s -> 10 s reconnect backoff, broadcasting `power_state` to authenticated Socket.IO clients and pushing transitions to an internal channel).
   - `set_pre_stopping(entity_id, active: bool)` / `is_pre_stopping(entity_id)`.
   - `is_rover_command_blocked(mode: PowerMode, pre_stopping: bool) -> Option<PowerReasonCode>`:
     - If `pre_stopping` -> `Some(PowerReasonCode::BusyTransition)` (or `RoverInStandby` so concurrent drive/tracking/arm commands are rejected immediately during the 600 ms settle!).
     - `Standby | CycleClip | Waking | Unreachable` -> `Some(PowerReasonCode::RoverInStandby)`.
     - `LightSleep` -> `Some(PowerReasonCode::RoverInLightSleep)`.
     - `Active | Error` -> `None`.
3. Wire into `common/web_bridge/src/main.rs` (post-Step-0 `Notify` queues):
   - Add `power_client: Arc<PowerClient>` to `SharedState`; spawn SSE listener and abort on shutdown.
   - Emit cached `power_state` snapshot(s) on authenticated Socket.IO connect.
   - Add authenticated + rate-limited `socket.on("power_command", ...)`:
     - Validate `PowerCommandRequest` (protocol, UUID, entity in roster, interval `300..=86400`).
     - **OQ1 guard**: For `SetStandby`, `Wake`, or `SetLightSleep`, verify `req.entity_id == current_selected_entity`; otherwise immediately emit `power_command_result { accepted: false, reason_code: Some(PowerReasonCode::NotSelectedRover), detail: Some("Only the currently selected rover is supported") }` without calling `power_service`.
     - **F1 + F3 5-step pre-stop sequence for `SetStandby`** (spawned async task; zero `std::sync::MutexGuard` held across any `.await`):
       1. Set `power_client.set_pre_stopping(&entity_id, true)` (with RAII/drop guard to always clear on finish/error) so concurrent drive, tracking, arm, media, and voice commands are rejected immediately.
       2. Stop any active manual or scheduled recording for `entity_id` (via `RecordingState` / `RecordingSessionAction::Stop`) and await its terminal status (`Completed` or `Failed`, bounded `<= 18 s`, F1), AND enqueue `TrackingCommand::DisableDetection`, `ArmCommand::Stop`, and initial normal `RoverCommand::Stop`.
       3. Await `tokio::time::sleep(Duration::from_millis(pre_stop_settle_ms))` (`POWER_PRE_STOP_SETTLE_MS`, default `600 ms`, `> 500 ms` Step 0 D1b stale-servo timeout).
       4. **Re-enqueue** normal `RoverCommand::Stop` and `ArmCommand::Stop` (triggering D1b expiry in `rover_controller` so live `Stop` is emitted!), then await `tokio::time::sleep(Duration::from_millis(100))` flush.
       5. Forward `PowerCommandRequest` to `power_client.send_command(&req).await`, emit `power_command_result` to caller, broadcast updated `power_state`, and clear `pre_stopping`.
     - For `SetLightSleep`, `Wake`, `SetCycleInterval`: forward to `power_client.send_command(&req).await` and emit `power_command_result`.
   - Gate ALL rover-bound Socket.IO handlers (`rover_command`, `arm_command`, `tracking_command`, `tts_command`, `audio_stream`, `voice_command_control`, **`voice_command_audio`** [F10], `camera_control`, `audio_control`, `stream_control`, manual `recording_session_command` Start) via `power_client.check_command_allowed(&entity_id)` -> reject without enqueueing, returning structured reason (`rover_in_standby` / `rover_in_light_sleep` / `busy_transition`).
   - Add `MediaDemandRegistry::snapshot_entity_controls(&self, entity_id: &str)` in `media-demand-registry.rs`.
   - Add `VoiceRuntimeState::reset_rover_for_wake(&mut self, entity_id: &str)` and `VoiceRuntimeState::pending_replay_command(&self, entity_id: &str, applied_revision: u64) -> Option<TtsConfigCommand>` in `voice_runtime.rs` (F8).
   - Add `POWER_SERVICE_URL` and `POWER_PRE_STOP_SETTLE_MS` to `web-bridge` env in `orchestra/orchestra-dataflow.yml`.

### Task 2 (`web-bridge-cycle-clip-and-wake-resync`)
1. Create `common/web_bridge/src/cycle_clip.rs`:
   - `CycleClipManager` state per `entity_id`: `{ cycle_id, consumer_id: format!("cycle-clip:{cycle_id}"), phase: WaitingFirstFrame | Starting | Recording { recording_id, stop_timer_abort } | Stopping { recording_id }, request_id: Option<String>, clip_seconds, started_at: Instant }`.
   - **F6 (First-frame wait before `RecordingSessionAction::Start`)**:
     - When SSE emits `PowerMode::CycleClip { active_cycle_id: Some(cycle_id) }` (which Orchestra emits only after Rover accepts `StartCycleClip`):
       1. Acquire `MediaDemandRegistry` (`Camera`, `Jpeg`, `Microphone`) under `consumer_id = "cycle-clip:{cycle_id}"`.
       2. Start bounded `~20 s` first-frame wait task replaying `TargetedMediaControl` every `~1 s` until `on_video_frame(entity_id)` arrives.
       3. On first `video_frame` for `entity_id`: cancel replay loop, transition `WaitingFirstFrame -> Starting`, and enqueue `RecordingSessionCommand { protocol_version: 1, request_id, action: RecordingSessionAction::Start { entity_id, relative_directory: "standby-cycles" } }`.
       4. On `20 s` frame-wait timeout (no frame arrived): release `cycle-clip:{cycle_id}` demand, clear active cycle, and POST `/v1/power/cycle-done { succeeded: false, detail: Some("first_frame_timeout") }` so Orchestra stops Rover, re-arms cycle timer, and surfaces `last_error`.
   - **F1 (Local `clip_seconds` timer & terminal-status-gated `/cycle-done`)**:
     - On `recording_session_command_result` for cycle `request_id`: if `!accepted`, release demand, clear cycle, POST `/v1/power/cycle-done { succeeded: false, detail }`.
     - On FIRST `RecordingSessionState::Recording` status for active cycle: store `recording_id`, arm a local `tokio::spawn` timer `tokio::time::sleep(Duration::from_secs(clip_seconds))` (NOT `duration_ms >= 10000`!) that enqueues `RecordingSessionAction::Stop { recording_id }` when it fires.
     - On terminal status (`Completed` or `Failed`): abort/cancel local clip timer, release `cycle-clip:{cycle_id}` media demand, clear active cycle, and POST `/v1/power/cycle-done { recording_id, succeeded: state == Completed, detail }`.
     - On SSE transition out of `CycleClip` (e.g. `Waking` during mid-clip UI Wake): cancel local clip timer; if `Starting`/`Recording`, enqueue `RecordingSessionAction::Stop { recording_id }` (once `recording_id` is known) and wait for terminal status before posting `/v1/power/cycle-done` and releasing demand; if still `WaitingFirstFrame`, abort immediately, release demand, and POST `/v1/power/cycle-done { succeeded: false, detail: Some("woken_before_recording") }`.
2. **F10 (Scheduler standby rejection)**:
   - Add `ScheduledRecordingCoordinator::reject_for_standby(&mut self, intent: &ScheduledRecordingIntent) -> Vec<CoordinatorEffect>` in `common/web_bridge/src/scheduled-recording-coordinator.rs` emitting non-retryable `CoordinatorEffect::Feedback(RecordingCoordinatorFeedback { accepted: false, applied: false, retryable: false, reason_code: Some(RecordingScheduleReasonCode::Unavailable), detail: Some("rover_in_standby") })` (recording `intent_id` in `handled_intents` so duplicates get consistent feedback and scheduler never hot-retries!).
   - In `main.rs:4153` (`"scheduled_recording_intent"`): if `intent.action == Acquire` and `entity_id` is in `Standby | CycleClip | Waking` (or `pre_stopping`), call `coordinator.reject_for_standby(&intent)` and pass effects to `apply_scheduled_effects`.
3. **F8 & Wake Resync in `common/web_bridge/src/main.rs`**:
   - On SSE transition into `PowerMode::Active` from `Standby | Waking | CycleClip`:
     1. Clear `video_sequences.remove(&entity_id)` (SE10).
     2. Call `voice_runtime.reset_rover_for_wake(&entity_id)` (marks `pending_config_replay = true` when `desired_revision > 0`; clears cached `rover_statuses` entry for `entity_id`).
     3. Replay `media_demand_registry.snapshot_entity_controls(&entity_id)` onto `targeted_media_control` queue (SE8).
   - In the `"voice_status"` Dora input handler (`main.rs:3956`): whenever `voice_runtime` sees `status.applied_revision < desired_revision` (and `status.state != VoiceState::Unavailable`) after wake, serialize `TtsConfigCommand { revision: desired_revision, config: desired_config }` and send it via the existing `node_handle` direct `send_output(tts_config_command_output, ...)` path (`main.rs:1885-1902`, with bounded per-revision rate limit so it doesn't spam while `edge-voice` applies) — NO nonexistent `tts_config_command` queue!
   - Wire `video_frame` handler (`main.rs:3543`) to call `cycle_clip.on_video_frame(entity_id)`.
   - Leave `main.rs:5874` `std::thread::sleep(10ms)` durable manual-stop retry untouched.
4. Add unit tests covering: F1 local clip timer + pre-stop active recording stop & wait, F3 `pre_stopping` + post-settle Stop re-send ordering, F6 first-frame wait + timeout abort, F8 `voice_status`-driven TTS replay, F10 non-retryable scheduler standby feedback, and OQ1 `not_selected_rover` rejection.

### Task 3 (`ui-power-controls-and-contract`)
1. Create `docs/contracts/power-ui-contract.md` inside this repository documenting:
   - Exact Socket.IO JSON schemas & golden payloads for `power_command`, `power_state`, `power_command_result` (including `not_selected_rover`), `SttState::Standby`, and `command_rejected` (`rover_in_standby` / `rover_in_light_sleep` / `busy_transition`).
   - Exact Atomic Design spec for external `/home/loidinh/WS/glean-hub/embed-app/robo-control-app/`:
     - Replace legacy files (`src/shared/types/{power.ts,power-v1.json,power-fixtures.ts}`, `src/hooks/use-power-state.{ts,test.tsx}`): rewrite them to this contract; no parallel power model (OQ4 validated 261209: replace).
     - `src/shared/types/voice.ts` (add `"standby"` to `SttState`), `src/shared/types/socket.ts`, hook `use-standby-power.ts`, feature `src/components/features/power-control-panel.tsx` (Light Sleep, Standby, Wake, Cycle Interval min 5m / default 15m, countdown, single-selected-rover badge), `StatusBadge` integration, and `RoboRoverControl.tsx` control disabling when `mode !== "active"`.
   - Approval-gated external verification commands (`pnpm type-check && pnpm lint && pnpm test:run && pnpm build`).

## Architecture & Non-Goals

```
  Browser UI (robo-control-app)
       │  Socket.IO :3030 (existing JWT auth, single endpoint)
       │  emit: power_command   │  on: power_state, power_command_result
       ▼
  common/web_bridge
       ├── OQ1 Guard: entity_id == selected_entity (else not_selected_rover)
       ├── Pre-stop (F1+F3): pre_stopping gate -> stop active recording (<=18s)
       │     + DisableDetection + Arm/Rover Stop -> sleep 600ms
       │     -> RE-SEND Rover/Arm Stop + 100ms flush -> POST /v1/power/cmd
       ├── Standby Gate (F10): reject rover/arm/tracking/tts/audio/voice_command_audio/media;
       │     scheduled_recording_intent -> non-retryable RecordingCoordinatorFeedback
       ├── CycleClipManager (F1+F6): wait first video_frame (<=20s, 1s media replay)
       │     -> RecordingSessionAction::Start -> local clip_seconds timer on Recording
       │     -> RecordingSessionAction::Stop -> await terminal -> POST /cycle-done
       ├── Wake Resync (F8): reset video_sequences + replay MediaDemandRegistry
       │     + replay TtsConfigCommand via node_handle when voice_status rev < desired
       └── PowerClient (HTTP+SSE 127.0.0.1:3031) <──► power_service (orchestra)
```

- **Non-goals**: No public `:3031` browser endpoint, no wake ticket JWT, no Emergency priority mapping on rover Stop, no edits to `media_recorder`, no multi-rover non-selected power transitions (OQ1 limit), no direct writes outside `robo-fleet-dora-rs` during backend task execution.

## Related Code Files

- **Modify (`web-bridge-power-client-and-gating`)**:
  - `common/web_bridge/Cargo.toml`
  - `common/web_bridge/src/main.rs`
  - `common/web_bridge/src/media-demand-registry.rs`
  - `common/web_bridge/src/voice_runtime.rs`
  - `orchestra/orchestra-dataflow.yml`
- **Create (`web-bridge-power-client-and-gating`)**:
  - `common/web_bridge/src/power_client.rs`
- **Create (`web-bridge-cycle-clip-and-wake-resync`)**:
  - `common/web_bridge/src/cycle_clip.rs`
- **Modify (`web-bridge-cycle-clip-and-wake-resync`)**:
  - `common/web_bridge/src/main.rs`
  - `common/web_bridge/src/recording-socket.rs`
  - `common/web_bridge/src/scheduled-recording-coordinator.rs` *(added per F10)*
- **Create (`ui-power-controls-and-contract`)**:
  - `docs/contracts/power-ui-contract.md` *(plus coordinated external checkout edits in `/home/loidinh/WS/glean-hub/embed-app/robo-control-app/`)*

## Implementation Steps

### `web-bridge-power-client-and-gating`
1. Add `reqwest = { version = "0.12", default-features = false, features = ["json", "stream", "http1"] }` to `common/web_bridge/Cargo.toml`.
2. Create `common/web_bridge/src/power_client.rs` implementing `PowerClient`, `pre_stopping` entity set, HTTP helpers, SSE listener, `is_rover_command_blocked(mode, pre_stopping)`, and unit tests against a mock `axum` server.
3. Add `MediaDemandRegistry::snapshot_entity_controls` in `common/web_bridge/src/media-demand-registry.rs` + unit test.
4. Add `VoiceRuntimeState::reset_rover_for_wake` and `pending_replay_command(entity_id, applied_revision)` in `common/web_bridge/src/voice_runtime.rs` + unit test (F8).
5. Update `common/web_bridge/src/main.rs`:
   - Wire `PowerClient` into `SharedState`, spawn SSE listener, emit cached `power_state` on auth.
   - Add authenticated + rate-limited `power_command` handler with OQ1 `not_selected_rover` guard and F1+F3 5-step pre-stop (`pre_stopping` gate -> stop active recording & await terminal `<= 18 s` + `DisableDetection`/`Arm Stop`/`Rover Stop` -> `sleep(600 ms)` -> **re-send** `Rover Stop` & `Arm Stop` + `100 ms` flush -> `POST /v1/power/cmd`, zero `MutexGuard` held across `.await`).
   - Gate all rover-bound Socket.IO handlers INCLUDING `voice_command_audio` (F10) using `power_client.check_command_allowed`.
   - Add a unit test proving the pre-stop sequence emits `Stop` AFTER the 600 ms settle (and triggers D1b expiry when paired with `rover_controller` arbitration logic, F3).
6. Add `POWER_SERVICE_URL` and `POWER_PRE_STOP_SETTLE_MS` to `web-bridge` env in `orchestra/orchestra-dataflow.yml`.

### `web-bridge-cycle-clip-and-wake-resync`
1. Create `common/web_bridge/src/cycle_clip.rs` implementing `CycleClipManager` with F6 bounded `~20 s` first-frame wait (`TargetedMediaControl` 1 s replay), F1 local `tokio::time::sleep(clip_seconds)` timer armed at FIRST `RecordingSessionState::Recording` (NO `duration_ms >= 10000` check!), cancel on Wake/terminal status, and `/v1/power/cycle-done` fired only after terminal status (or frame-wait abort), plus unit tests.
2. Add internal non-socket command admission + active-recording stop-waiter helper in `common/web_bridge/src/recording-socket.rs` (used by both F1 pre-stop recording drain and cycle clip).
3. Add `ScheduledRecordingCoordinator::reject_for_standby` in `common/web_bridge/src/scheduled-recording-coordinator.rs` returning non-retryable `RecordingCoordinatorFeedback` (`Unavailable`, `"rover_in_standby"`) + unit test (F10).
4. Wire into `common/web_bridge/src/main.rs`:
   - Connect `video_frame` receipt (`main.rs:3543`) to `cycle_clip.on_video_frame(entity_id)`.
   - Connect `recording_session_command_result` (`4033`) and `recording_session_status` (`4082`) to `cycle_clip` and pre-stop active-recording terminal notifications.
   - Connect `scheduled_recording_intent` (`4153`) to `reject_for_standby` when target entity is in `Standby | CycleClip | Waking | pre_stopping` (F10).
   - Connect SSE `-> Active` transition to reset `video_sequences`, call `voice_runtime.reset_rover_for_wake`, and replay `MediaDemandRegistry`.
   - Connect `voice_status` handler (`main.rs:3956`) to check `voice_runtime.pending_replay_command` and send `TtsConfigCommand` via the existing `node_handle.lock().send_output(tts_config_command_output, ...)` path (`main.rs:1885-1902`, F8).
   - Leave `main.rs:5874` `std::thread::sleep(10ms)` untouched.

### `ui-power-controls-and-contract`
1. Write `docs/contracts/power-ui-contract.md` with versioned JSON schemas, golden fixtures, `not_selected_rover` handling, `SttState::Standby`, and external UI integration checklist (OQ4 validated: rewrite legacy `power.ts` / `power-v1.json` / `power-fixtures.ts` / `use-power-state.*` to the new contract).
2. Apply coordinated external UI changes in `/home/loidinh/WS/glean-hub/embed-app/robo-control-app/` once user approves (OQ4 resolved: replace legacy power files).

## Todo List

```evcrate-tasks
[
  {
    "id": "web-bridge-power-client-and-gating",
    "title": "Add web_bridge loopback PowerClient, OQ1 selected-rover guard, F1+F3 5-step pre-stop, and standby gating (incl. voice_command_audio)",
    "blocked_by": [
      "power-service-zenoh-and-http"
    ],
    "allowed_files": [
      "common/web_bridge/Cargo.toml",
      "common/web_bridge/src/power_client.rs",
      "common/web_bridge/src/main.rs",
      "common/web_bridge/src/media-demand-registry.rs",
      "common/web_bridge/src/voice_runtime.rs",
      "orchestra/orchestra-dataflow.yml"
    ],
    "constraints": [
      "Requires Step 0 Phase 01 (D1b 500ms stale servo timeout) and Phase 05 (web_bridge Notify loops) completed first; serialize with 260326-0157-web-bridge-auth-improvements.",
      "Do NOT map Rover Stop to Emergency priority; enforce 5-step pre-stop (F1+F3): (1) set pre_stopping gate, (2) stop active manual/scheduled recording and await terminal <=18s + send DisableDetection, ArmCommand::Stop, RoverCommand::Stop, (3) sleep 600ms, (4) RE-SEND RoverCommand::Stop + ArmCommand::Stop + ~100ms flush, (5) forward SetStandby. Zero MutexGuards held across .await.",
      "Reject SetStandby/Wake/SetLightSleep when entity_id != selected_entity with PowerReasonCode::NotSelectedRover (OQ1).",
      "Gate voice_command_audio alongside rover/arm/tracking/tts/audio_stream/voice_command_control/media/manual-recording (F10).",
      "Keep single Socket.IO :3030 UI endpoint; PowerClient talks strictly to loopback POWER_SERVICE_URL (default http://127.0.0.1:3031).",
      "Leave common/web_bridge/src/main.rs:5874 durable manual-stop retry untouched.",
      "Approval-gated verification: do not run cargo commands without explicit user approval."
    ],
    "acceptance": [
      "Authenticated Socket.IO clients receive power_state broadcasts and can emit power_command; non-selected entity requests are rejected with not_selected_rover.",
      "SetStandby sets pre_stopping gate, stops any active recording (awaiting terminal <=18s), sends DisableDetection+Stops, sleeps 600ms, re-sends Rover/Arm Stop + 100ms flush, then forwards to power_service; unit test proves post-settle Stop emission.",
      "All rover-bound commands including voice_command_audio are rejected during pre_stopping/Standby/LightSleep with explicit reason codes while clip browsing/playback stays usable.",
      "Unit tests validate PowerClient HTTP+SSE, pre-stop ordering, standby gating, MediaDemandRegistry snapshot, and VoiceRuntimeState wake replay tracking."
    ],
    "verification": [
      "Approval-gated: cargo test -p web_bridge",
      "Approval-gated: cargo clippy -p web_bridge --all-targets -- -D warnings",
      "Approval-gated: cargo fmt --all -- --check"
    ]
  },
  {
    "id": "web-bridge-cycle-clip-and-wake-resync",
    "title": "Implement CycleClipManager (first-frame wait + local clip timer), voice_status TTS replay, and Standby scheduler feedback in web_bridge",
    "blocked_by": [
      "web-bridge-power-client-and-gating"
    ],
    "allowed_files": [
      "common/web_bridge/src/cycle_clip.rs",
      "common/web_bridge/src/main.rs",
      "common/web_bridge/src/recording-socket.rs",
      "common/web_bridge/src/scheduled-recording-coordinator.rs"
    ],
    "constraints": [
      "Strict serial chain on common/web_bridge/src/main.rs after web-bridge-power-client-and-gating; serialize with 260916-1358-recording-duration-limit-deadlock-fix.",
      "Do NOT inspect RecordingSessionStatus.duration_ms to stop clips (F1: stays 0 until finalize); arm a local clip_seconds timer on first RecordingSessionState::Recording, cancel on Wake/terminal status, and POST /cycle-done only after terminal status.",
      "Wait for first video_frame from entity_id (bounded ~20s with 1s TargetedMediaControl replay) before sending RecordingSessionAction::Start; on timeout/failure abort cycle, release demand, and POST /cycle-done succeeded:false (F6).",
      "Replay TtsConfigCommand via existing node_handle send_output path (main.rs:1885-1902) when voice_status reports applied_revision < desired_revision after wake — do NOT reference a nonexistent tts_config_command queue (F8).",
      "Reject scheduled_recording_intent Acquire during Standby via non-retryable RecordingCoordinatorFeedback so scheduler does not hot-retry (F10).",
      "Leave common/web_bridge/src/main.rs:5874 durable manual-stop retry untouched.",
      "Approval-gated verification: do not run cargo commands without explicit user approval."
    ],
    "acceptance": [
      "CycleClipManager waits for first video_frame (<=20s), starts RecordingSessionAction::Start, arms local clip_seconds timer at first Recording status, sends Stop on expiry, awaits terminal status (no media_recorder AlreadyRecording wedge), releases demand, and POSTs /v1/power/cycle-done.",
      "First-frame timeout or mid-clip Wake cleanly cancels timer, stops active recording if started, releases demand, and notifies /cycle-done.",
      "Wake resync clears video_sequences, replays MediaDemandRegistry, and replays TtsConfigCommand via node_handle when voice_status reports applied_revision < desired_revision.",
      "scheduled_recording_intent during Standby returns non-retryable RecordingCoordinatorFeedback (Unavailable / rover_in_standby).",
      "Unit tests validate CycleClipManager (happy path, first-frame timeout, wake cancel), voice_status TTS replay, and Standby scheduler feedback."
    ],
    "verification": [
      "Approval-gated: cargo test -p web_bridge",
      "Approval-gated: cargo clippy -p web_bridge --all-targets -- -D warnings",
      "Approval-gated: cargo fmt --all -- --check"
    ]
  },
  {
    "id": "ui-power-controls-and-contract",
    "title": "Publish power UI wire contract and integrate power controls in external robo-control-app checkout",
    "blocked_by": [
      "web-bridge-cycle-clip-and-wake-resync"
    ],
    "allowed_files": [
      "docs/contracts/power-ui-contract.md"
    ],
    "constraints": [
      "Keep evcrate-tasks allowed_files strictly repo-relative; external UI edits in /home/loidinh/WS/glean-hub/embed-app/robo-control-app/ must follow Atomic Design and Tailwind v4 tokens and replace legacy power.ts/power-v1.json/power-fixtures.ts/use-power-state.* with the new contract (OQ4 validated).",
      "Single Socket.IO :3030 connection only (no :3031 client, no wake ticket).",
      "Approval-gated verification: do not run pnpm commands without explicit user approval."
    ],
    "acceptance": [
      "docs/contracts/power-ui-contract.md defines exact Socket.IO power_command/power_state/power_command_result schemas (including not_selected_rover), SttState standby value, golden payloads, and external UI component spec.",
      "External robo-control-app exposes state badge, Light Sleep / Standby / Wake buttons, cycle interval picker (default 15m, min 5m), next-cycle countdown, and disabled control feedback when rover is in Standby/LightSleep, passing type-check, lint, unit tests, and build."
    ],
    "verification": [
      "Approval-gated (external UI repo /home/loidinh/WS/glean-hub/embed-app/robo-control-app): pnpm type-check && pnpm lint && pnpm test:run && pnpm build"
    ]
  }
]
```

- [x] <!-- evcrate-task:web-bridge-power-client-and-gating --> Add web_bridge loopback PowerClient, OQ1 selected-rover guard, F1+F3 5-step pre-stop, and standby gating (incl. voice_command_audio)
- [x] <!-- evcrate-task:web-bridge-cycle-clip-and-wake-resync --> Implement CycleClipManager (first-frame wait + local clip timer), voice_status TTS replay, and Standby scheduler feedback in web_bridge
- [x] <!-- evcrate-task:ui-power-controls-and-contract --> Publish power UI wire contract and integrate power controls in external robo-control-app checkout

## Completion & Verification (2026-12-10)

- Backend + contract commits: `5a8a6ca`, `a4f9924`, `d16612c`, `36df14b`; external `robo-control-app` commits: `e54fdda`, `7d7940a`.
- `evc-tester` verified 154 backend + 241 UI tests (395/395); Review Cycle 2 scored 9/10 with 0 critical findings and 0 warnings. The `/v1/power/cmd` client timeout floor is closed at 185 s (`>= 180 s`).
- Six non-blocking follow-ups (Cycle 2 Suggestions 1–2 and deferred S1, S2, S3, S5) are tracked in `plan.md` and Phase 06 for Phase 06 / post-Phase-04 cleanup.

## Success Criteria

- `cargo test -p web_bridge`, clippy, and fmt pass with zero warnings once approved.
- `docs/contracts/power-ui-contract.md` is complete and external `robo-control-app` passes `pnpm type-check`, `pnpm lint`, `pnpm test:run`, and `pnpm build` once approved.

## Risk Assessment

- **Recorder wedge on Standby / cycle end (F1)**: Eliminated by local `clip_seconds` timer + pre-stop active-recording drain (`<= 18 s`) + waiting for terminal status before stopping Rover.
- **Live-graph pre-stop safety with active visual servo (F3)**: Eliminated by `pre_stopping` gate + post-600ms-settle `RoverCommand::Stop` re-send + 100 ms flush.
- **Single-selected-rover limitation (OQ1)**: Explicitly rejected with `not_selected_rover` until `orchestra/zenoh_bridge` adds per-command entity routing.
- **MutexGuard across `.await`**: Zero `std::sync::MutexGuard` held across pre-stop sleeps, recording terminal wait, or HTTP calls.
- **Rollback**: Revert commits in reverse order (`ui-power-controls-and-contract` -> `web-bridge-cycle-clip-and-wake-resync` -> `web-bridge-power-client-and-gating`).

## Security Considerations

- All `power_command` Socket.IO events enforce existing MongoDB JWT `session_registry.is_valid` and `command_rate_limiter.check_command`.
- `relative_directory` for cycle clips is server-hardcoded (`"standby-cycles"`), never user-supplied.
- Loopback HTTP traffic stays strictly on `127.0.0.1:3031` (OQ3 trust boundary tracked in `plan.md`).

## Next Steps

- `web-bridge-cycle-clip-and-wake-resync` unblocks Phase 05 (`docker-power-service-integration`).
- `ui-power-controls-and-contract` unblocks Phase 06 (`runtime-acceptance-standby-suite`).
