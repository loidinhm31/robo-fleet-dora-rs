# Phase 03: Node `Event::ParamUpdate` Handlers (Light Sleep, STT Unload & Boot Modes)

## Context Links

- Overview: [plan.md](./plan.md)
- Phase 01: [phase-01-shared-types-and-power-core.md](./phase-01-shared-types-and-power-core.md) (`SttState::Standby`, `PowerBootMode::{Awake, CycleClip, Standby}`, `--env` propagation)
- Blocker plan (Step 0): `plans/261209-0239-standby-prereq-fixes/phase-02-audio-capture-recovery.md` (F2 `stream_wanted` & `rebuild_backoff` — must land before `param-update-audio-capture`)
- Red-team review (Rev 1): `plans/reports/evc-code-reviewer-261209-0339-standby-power-service-plan-review.md` (F2, F9, F11, OQ2)
- Simplification review: `plans/reports/agy-review-261208-2208-standby-design-simplify.md` (§2, §3.1, §3.4)
- Source evidence:
  - `dora-node-api-1.2.0/src/event_stream/event.rs:91-96` (`Event::ParamUpdate { key: String, value: serde_json::Value }`)
  - `dora-coordinator-1.2.0/src/control_requests.rs:1096-1169` (`SetParam` works dynamically; NO YAML `params:` declaration needed)
  - `dora-cli-1.2.0/src/command/start/mod.rs:79-93` (`dora start --env POWER_BOOT_MODE=...` merges into dataflow env for all nodes with zero YAML edits)
  - `rover-kiwi/kornia_capture/src/main.rs:47-102,302-443` + `vision_pipeline.rs:50-79,242-279` + `vision_worker.rs:143-189`
  - `rover-kiwi/audio_capture/src/main.rs:82-148,224-293` (and Step 0 F2 `stream_wanted`, `rebuild_backoff`)
  - `rover-kiwi/audio_playback/src/runtime.rs:51-195` + `device.rs:9-70`
  - `rover-kiwi/edge_voice/src/runtime.rs:34-91,210-216` + `worker.rs:116-180`
  - `rover-kiwi/video_encoder/src/main.rs:37-148` (event-driven only; zero timers, zero devices)
  - `orchestra/central_speech_recognizer/src/runtime.rs:16-147` + `startup.rs:13-49` + `decoder.rs:64-111`
  - `orchestra/command_parser/src/main.rs` (event-driven on `central-speech-recognizer/transcription` only)

## Overview

- **Priority**: P1 (Enables Light Sleep hardware/model release on Rover, STT RAM unload/standby boot on Orchestra, and fast `POWER_BOOT_MODE=cycle_clip` startup)
- **Status**: Done (2026-12-10)
- **Effort**: 7.5h (5 parallelizable disjoint tasks: `param-update-gst-camera`: 1.5h, `param-update-audio-capture`: 1.5h, `param-update-audio-playback`: 1.5h, `param-update-edge-voice`: 1.5h, `param-update-central-stt`: 1.5h)
- **Goal**: Add `Event::ParamUpdate { key: "power_mode", value }` handlers to the 4 heavy Rover nodes (`gst-camera`, `audio-capture`, `audio-playback`, `edge-voice`) and Orchestra's `central-speech-recognizer`, plus `--env POWER_BOOT_MODE=cycle_clip` lazy startup in `audio-playback`/`edge-voice` and `--env POWER_BOOT_MODE=standby` lazy startup + single-loader guard in `central-speech-recognizer`, with pure unit tests per crate.

## Key Insights

- **No YAML edits required (F2)**: `dora start --env POWER_BOOT_MODE=cycle_clip` (Rover) and `dora start --env POWER_BOOT_MODE=standby` (Orchestra) inject `POWER_BOOT_MODE` into every spawned node's environment automatically (`dora-cli-1.2.0/src/command/start/mod.rs:79-93`); `dora param set` delivers `Event::ParamUpdate` dynamically without YAML `params:` declarations.
- **Node selection & explicit exclusions**:
  | Node (`dataflow id`) | Crate | Action | Justification |
  |---|---|---|---|
  | `gst-camera` | `kornia_capture` | **Add `ParamUpdate`** (`active\|light`) | Owns V4L2/RTSP `CameraCapture` (USB runtime PM) + `VisionWorker` (YOLO + ReID + `ort::Environment`). |
  | `audio-capture` | `audio_capture` | **Add `ParamUpdate`** (`active\|light`) | Owns CPAL ALSA capture `Stream`. Uses Step 0 F2's `stream_wanted` + `rebuild_backoff` (F9). |
  | `audio-playback` | `audio_playback` | **Add `ParamUpdate`** + `cycle_clip` boot | Owns CPAL output `PlaybackDevice` always playing silence (`device.rs:63`). Skips open on `POWER_BOOT_MODE=cycle_clip`. |
  | `edge-voice` | `edge_voice` | **Add `ParamUpdate`** + `cycle_clip` boot | Loads Supertonic ONNX TTS eagerly at boot (`worker.rs:143`); drops in light sleep & skips on `POWER_BOOT_MODE=cycle_clip`. |
  | `video-encoder` | `video_encoder` | **Excluded (no change)** | Pure `events.recv()` on `gst-camera/frame` (`main.rs:37`); zero timers, zero devices, tiny TurboJPEG handle -> 0% CPU when `gst-camera` idles. |
  | `central-speech-recognizer` | `central_speech_recognizer` | **Add `ParamUpdate`** (`active\|standby`) + `standby` boot (OQ2) | Holds ~200 MiB Sherpa-ONNX `OfflineRecognizer` + VAD sessions; single in-flight loader guard (F11). |
  | `command-parser` | `command_parser` | **Excluded (no change)** | Pure `events.recv()` on `central-speech-recognizer/transcription`; zero transcriptions while STT is unloaded; `web-bridge` gates browser voice inputs. |
- **F9 (`audio_capture` API contract)**: `CaptureGate` has no `is_user_enabled()` method; Step 0 Phase 02 F2 introduces `stream_wanted: bool` and `rebuild_backoff: RebuildBackoff` directly in `rover-kiwi/audio_capture/src/main.rs`. Phase 03 builds strictly on `stream_wanted` and `rebuild_backoff` (`cancel()` on `"light"`, immediate open + `on_stream_opened`/`on_rebuild_failure` on `"active"`).
- **F11 (Single Sherpa loader invariant)**: `central_speech_recognizer` retains the in-flight `sherpa-model-loader` `JoinHandle` + `Receiver` across `Loading <-> Standby` transitions so a rapid `standby -> active` bounce reuses or joins the existing loader and never spawns a second concurrent ~200 MiB loader thread.

## Requirements

1. **Common `power_mode` param parsing** (pure helper `parse_power_mode_param(key: &str, value: &serde_json::Value) -> Option<NodePowerMode>` per crate):
   - Ignores unknown keys cleanly; logs `warn!` on invalid JSON value without crashing; idempotent on repeated same-mode updates.
2. **`gst-camera` (`kornia_capture`)**:
   - Separate `desired_camera_open: bool` (initial `true`, updated by `camera_control` and `targeted_media_control`) from `power_light_sleep: bool` (initial `false`).
   - On `"light"`: set `power_light_sleep = true`; close `camera_opt.take()`; shut down `vision_worker` (dropping `YoloDetector`, `ReIdExtractor`, `ort::Environment`); call `vision_submission.disable()`; emit `send_disabled_tracking_telemetry(&mut node)`; skip `"tick"` capture and ignore tracking enable commands while sleeping.
   - On `"active"`: set `power_light_sleep = false`; respawn lazy `VisionWorker::start(build_pipeline_config()?)`; if `desired_camera_open && camera_opt.is_none()`, reopen camera cleanly (log warn on transient error without crashing).
3. **`audio-capture` (`audio_capture`, after Step 0 F2 — per F9)**:
   - Track `power_light_sleep: bool` (initial `false`) alongside Step 0 F2's `stream_wanted: bool` and `rebuild_backoff: RebuildBackoff` in `main.rs`.
   - On `"light"`: set `power_light_sleep = true`; call `rebuild_backoff.cancel()`; drop `stream_opt.take()` (joining CPAL worker); clear ringbuf + `audio_buffer`. Incoming `audio_control` / `targeted_media_control` still update `stream_wanted` and `capture_gate` WITHOUT opening the stream or arming `rebuild_backoff`. In `"tick"`, skip rebuild/capture while `power_light_sleep == true`.
   - On `"active"`: set `power_light_sleep = false`; if `stream_wanted && stream_opt.is_none()`, attempt immediate `try_open_input_stream(...)`: on `Ok(active)` store `stream_opt = Some(active)`, reset `preflight_probe`, and call `rebuild_backoff.on_stream_opened(now)`; on `Err(e)` log `warn!` and call `rebuild_backoff.on_rebuild_failure(now)` so F2 backoff recovers transient ALSA busyness!
4. **`audio-playback` (`audio_playback`)**:
   - Read `POWER_BOOT_MODE` env var (delivered via `dora start --env POWER_BOOT_MODE=cycle_clip`, F2): if `"cycle_clip"`, skip `plan.open(...)` at startup, start with `device = None`, `available = false`, emit `reporter.report_unavailable(...)`.
   - On `Event::ParamUpdate { key: "power_mode", value }`:
     - `"light"`: set `power_light_sleep = true`; fail active TTS via `arbiter.fail_playback()`, drop `device.take()`, `available = false`, emit `reporter.report_unavailable(...)`.
     - `"active"`: set `power_light_sleep = false`; if `device.is_none()`, reopen via `default_output_plan().and_then(|p| p.open(buffers.clone(), volume))`, update `available`, emit `SOURCE_IDLE` (or `report_unavailable` on error).
5. **`edge-voice` (`edge_voice`)**:
   - Read `POWER_BOOT_MODE` env var (`--env POWER_BOOT_MODE=cycle_clip`, F2): if `"cycle_clip"`, start with `worker = None`, `runtime.ready = false`, emit `VoiceState::Unavailable` (`VoiceReasonCode::VoiceNotReady`, `detail: Some("cycle_clip")`).
   - Change `worker` ownership in `runtime.rs` to `Option<(WorkerHandle, Receiver<WorkerEvent>)>`.
   - On `Event::ParamUpdate { key: "power_mode", value }`:
     - `"light"`: set `power_light_sleep = true`; reject queued & active TTS (`VoiceReasonCode::VoiceNotReady`, `"light_sleep"`); stop worker & drain `WorkerEvent::Stopped` (bounded 2 s) so `sherpa_onnx::OfflineTts` drops; emit `VoiceState::Unavailable`; raise `input_timeout()` to `500 ms` while `worker.is_none()`.
     - `"active"`: set `power_light_sleep = false`; if `worker.is_none()`, emit `VoiceState::Loading`, respawn `worker::spawn(deployment.clone())`.
6. **`central-speech-recognizer` (`central_speech_recognizer` — F11 & OQ2)**:
   - **OQ2 boot mode**: Read `POWER_BOOT_MODE` env var (`--env POWER_BOOT_MODE=standby`). If `"standby"`, skip initial Sherpa load completely, emit `build_status(SttState::Standby, profile, None)`, and enter `SttLifecycle::Standby` directly!
   - **F11 single in-flight loader**: Encapsulate background model loading in `InFlightLoader { handle: JoinHandle<()>, rx: Receiver<Initialization> }` stored in `Option<InFlightLoader>` at the top-level lifecycle loop in `runtime.rs` (helper in `startup.rs`):
     - When entering `Loading`: if `in_flight_loader.is_none()`, spawn the single `"sherpa-model-loader"` thread; if `in_flight_loader.is_some()` (e.g. rapid `standby -> active` bounce while previous load is still finishing!), **reuse the existing `InFlightLoader`** instead of spawning a second thread!
     - While in `Standby`, if `in_flight_loader` is `Some` and its `rx.try_recv()` finishes, drop the loaded `NativeModels`, join `handle`, and set `in_flight_loader = None` (or join before exiting on `Event::Stop`).
   - On `"standby"` (or `"light"`): if `Ready`, flush browser sessions, drop `DecodeSubmitter`, join `sherpa-offline-decode` worker (dropping `OfflineRecognizer` ~200 MiB), drop `SessionManager`; emit `SttState::Standby`; enter `run_standby` (`events.recv()` when `in_flight_loader.is_none()`, or bounded `recv_timeout(200ms)` only while draining an `in_flight_loader` so loaded models are dropped promptly!).
   - On `"active"` from `Standby`: emit `SttState::Loading`, transition to `Loading` (reusing `in_flight_loader` if still running, or spawning one if `None`), then enter `run_ready`.

## Architecture & Non-Goals

- All 5 tasks own strictly disjoint crates and execute in parallel once `power-shared-types` (and Step 0 F2 for `audio_capture`) lands.
- **Non-goals**: No changes to `video-encoder`, `command-parser`, `rover-controller`, `arm-controller`, `visual-servo-controller`, `performance-monitor`, `zenoh_bridge`, `audio_capture/src/capture_gate.rs`, or dataflow YAML files.

## Related Code Files

- **Modify (`param-update-gst-camera`)**:
  - `rover-kiwi/kornia_capture/src/main.rs`
  - `rover-kiwi/kornia_capture/src/vision_pipeline.rs`
  - `rover-kiwi/kornia_capture/src/vision_worker.rs`
- **Modify (`param-update-audio-capture`)**:
  - `rover-kiwi/audio_capture/src/main.rs`
- **Modify (`param-update-audio-playback`)**:
  - `rover-kiwi/audio_playback/src/runtime.rs`
- **Modify (`param-update-edge-voice`)**:
  - `rover-kiwi/edge_voice/src/runtime.rs`
  - `rover-kiwi/edge_voice/src/worker.rs`
- **Modify (`param-update-central-stt`)**:
  - `orchestra/central_speech_recognizer/src/runtime.rs`
  - `orchestra/central_speech_recognizer/src/startup.rs`
  - `orchestra/central_speech_recognizer/src/status.rs`

## Implementation Steps

### `param-update-gst-camera`
1. Add pure `PowerModeGate` (`desired_camera_open`, `light_sleep`, `parse_power_mode_param`, `should_hold_camera_open`) + unit tests in `rover-kiwi/kornia_capture/src/main.rs`.
2. Ensure `VisionPipelineConfig` can be rebuilt cleanly for respawn after light sleep (`shutdown_worker` drops `YoloDetector`, `ReIdExtractor`, `ort_env`).
3. Add `Event::ParamUpdate { key, value }` match arm in `main.rs` and guard `"tick"`, `"camera_control"`, `"targeted_media_control"`, and `"tracking_command"` while `light_sleep == true`.

### `param-update-audio-capture`
1. *(Prerequisite: Step 0 Phase 02 F2 landed in `rover-kiwi/audio_capture/src/main.rs`.)*
2. Add pure `parse_power_mode_param` and `should_open_mic(stream_wanted: bool, light_sleep: bool) -> bool` + unit tests in `rover-kiwi/audio_capture/src/main.rs`.
3. Add `Event::ParamUpdate { key, value }` arm in `main.rs`:
   - `"light"`: `power_light_sleep = true; rebuild_backoff.cancel();` drop `stream_opt.take()`, clear buffers.
   - `"active"`: `power_light_sleep = false;` if `stream_wanted && stream_opt.is_none()`, attempt immediate open calling `rebuild_backoff.on_stream_opened(now)` on `Ok` and `rebuild_backoff.on_rebuild_failure(now)` on `Err` (F9).
4. In `"audio_control"` and `"targeted_media_control"`, update `stream_wanted` + `capture_gate` without opening hardware or scheduling rebuild while `power_light_sleep == true`; in `"tick"`, skip capture and rebuild while sleeping.

### `param-update-audio-playback`
1. Add `is_cycle_clip_boot_mode()` (`POWER_BOOT_MODE == "cycle_clip"`) and `parse_power_mode_param(key, value)` + unit tests in `rover-kiwi/audio_playback/src/runtime.rs`.
2. Skip `plan.open(...)` at boot when `is_cycle_clip_boot_mode()` is true and report unavailable.
3. Add `Event::ParamUpdate { key, value }` arm in `runtime.rs`: `"light"` fails active TTS, drops `device.take()`, reports unavailable; `"active"` reopens `PlaybackDevice` and reports `SOURCE_IDLE`.

### `param-update-edge-voice`
1. Add `is_cycle_clip_boot_mode()` and `parse_power_mode_param(key, value)` + unit tests in `rover-kiwi/edge_voice/src/runtime.rs`.
2. Change `worker` to `Option<(WorkerHandle, Receiver<WorkerEvent>)>`; skip worker spawn on `POWER_BOOT_MODE=cycle_clip` and emit `VoiceState::Unavailable`.
3. Verify `worker.rs` drops `sherpa_onnx::OfflineTts` immediately on `WorkerCommand::Stop` and emits `WorkerEvent::Stopped`.
4. Add `Some(Event::ParamUpdate { key, value })` arm in `runtime.rs`: `"light"` rejects queued/active TTS (`VoiceNotReady`), stops/drains worker, emits `VoiceState::Unavailable`, sets `input_timeout()` to `500 ms`; `"active"` emits `VoiceState::Loading` and respawns worker.

### `param-update-central-stt`
1. Update `orchestra/central_speech_recognizer/src/status.rs` unit tests for `SttState::Standby`.
2. Refactor `orchestra/central_speech_recognizer/src/startup.rs` to provide `InFlightLoader` (holding `JoinHandle<()>` + `Receiver<Initialization>`) with `spawn_or_reuse` (mockable loader closure for tests!) so at most ONE loader thread ever exists at a time (F11).
3. Refactor `orchestra/central_speech_recognizer/src/runtime.rs`:
   - Check `is_standby_boot_mode()` (`POWER_BOOT_MODE == "standby"`, OQ2) before spawning initial loader; if true, emit `SttState::Standby` and enter `Standby` immediately without loading models.
   - Loop over `SttLifecycle { Loading, Ready, Standby, Error }` holding `in_flight_loader: Option<InFlightLoader>`:
     - `Ready` handles `Event::ParamUpdate { power_mode: "standby"|"light" }` -> flushes browser sessions, joins decode worker (dropping `OfflineRecognizer`), drops `SessionManager`, emits `SttState::Standby`.
     - `Standby` drains/drops any completed `in_flight_loader`, blocks on `events.recv()` once `in_flight_loader.is_none()`, answers `stt_status_request` with `SttState::Standby`, discards/rejects audio, wakes on `"active"` (reusing `in_flight_loader` if still in flight, F11!).
4. Add deterministic unit tests in `startup.rs` / `runtime.rs` covering `parse_power_mode_param`, `is_standby_boot_mode`, and rapid `Loading -> Standby -> Active` bounce proving the single in-flight loader is reused (loader invocation count == 1, F11).

## Todo List

```evcrate-tasks
[
  {
    "id": "param-update-gst-camera",
    "title": "Handle power_mode ParamUpdate in kornia_capture to close camera and unload YOLO/ReID in Light Sleep",
    "blocked_by": [
      "power-shared-types"
    ],
    "allowed_files": [
      "rover-kiwi/kornia_capture/src/main.rs",
      "rover-kiwi/kornia_capture/src/vision_pipeline.rs",
      "rover-kiwi/kornia_capture/src/vision_worker.rs"
    ],
    "constraints": [
      "Preserve desired camera demand across light sleep so resuming active restores exact demand without dropping controls.",
      "Unload YOLO, ReID, and ort::Environment cleanly when entering light sleep; keep ML lazy-loaded on resume.",
      "Do not modify rover-kiwi-dataflow.yml or other crates.",
      "Approval-gated verification: do not run cargo commands without explicit user approval."
    ],
    "acceptance": [
      "Event::ParamUpdate power_mode=\"light\" closes CameraCapture, shuts down VisionWorker, emits Disabled tracking telemetry, and suppresses tick capture.",
      "Event::ParamUpdate power_mode=\"active\" respawns lazy VisionWorker and reopens CameraCapture iff desired demand is enabled.",
      "Unit tests validate param parsing, idempotency, and demand preservation across light/active cycles."
    ],
    "verification": [
      "Approval-gated: cargo test -p kornia_capture",
      "Approval-gated: cargo clippy -p kornia_capture --all-targets -- -D warnings",
      "Approval-gated: cargo fmt --all -- --check"
    ]
  },
  {
    "id": "param-update-audio-capture",
    "title": "Handle power_mode ParamUpdate in audio_capture using Step 0 F2 stream_wanted and rebuild_backoff",
    "blocked_by": [
      "power-shared-types"
    ],
    "allowed_files": [
      "rover-kiwi/audio_capture/src/main.rs"
    ],
    "constraints": [
      "Requires Step 0 Phase 02 (audio-capture-recovery) merged first; use F2's stream_wanted and rebuild_backoff (do NOT call nonexistent CaptureGate::is_user_enabled or edit capture_gate.rs).",
      "Call rebuild_backoff.cancel() on light sleep; on active resume when stream_wanted is true, call on_stream_opened on Ok and on_rebuild_failure on Err.",
      "Approval-gated verification: do not run cargo commands without explicit user approval."
    ],
    "acceptance": [
      "Event::ParamUpdate power_mode=\"light\" cancels rebuild_backoff, drops CPAL Stream, flushes buffers, and keeps mic closed while updating stream_wanted on audio_control/targeted_media_control.",
      "Event::ParamUpdate power_mode=\"active\" attempts immediate stream open iff stream_wanted is true, delegating Ok/Err to rebuild_backoff.on_stream_opened/on_rebuild_failure.",
      "Unit tests validate param parsing, idempotency, and stream_wanted-vs-light-sleep gating."
    ],
    "verification": [
      "Approval-gated: cargo test -p audio_capture",
      "Approval-gated: cargo clippy -p audio_capture --all-targets -- -D warnings",
      "Approval-gated: cargo fmt --all -- --check"
    ]
  },
  {
    "id": "param-update-audio-playback",
    "title": "Handle power_mode ParamUpdate and --env POWER_BOOT_MODE=cycle_clip in audio_playback",
    "blocked_by": [
      "power-shared-types"
    ],
    "allowed_files": [
      "rover-kiwi/audio_playback/src/runtime.rs"
    ],
    "constraints": [
      "Fail active TTS cleanly via SourceArbiter before dropping PlaybackDevice so edge_voice/UI never hang awaiting playback_result.",
      "Skip opening speaker device at startup when POWER_BOOT_MODE=cycle_clip (delivered via dora start --env).",
      "Approval-gated verification: do not run cargo commands without explicit user approval."
    ],
    "acceptance": [
      "POWER_BOOT_MODE=cycle_clip boots audio_playback with speaker closed and emits unavailable playback state.",
      "Event::ParamUpdate power_mode=\"light\" drops PlaybackDevice and reports unavailable; power_mode=\"active\" reopens PlaybackDevice and reports idle.",
      "Unit tests cover param parsing and cycle_clip boot-mode detection."
    ],
    "verification": [
      "Approval-gated: cargo test -p audio_playback",
      "Approval-gated: cargo clippy -p audio_playback --all-targets -- -D warnings",
      "Approval-gated: cargo fmt --all -- --check"
    ]
  },
  {
    "id": "param-update-edge-voice",
    "title": "Handle power_mode ParamUpdate and --env POWER_BOOT_MODE=cycle_clip in edge_voice to unload/reload TTS",
    "blocked_by": [
      "power-shared-types"
    ],
    "allowed_files": [
      "rover-kiwi/edge_voice/src/runtime.rs",
      "rover-kiwi/edge_voice/src/worker.rs"
    ],
    "constraints": [
      "Do not load Supertonic TTS models at boot when POWER_BOOT_MODE=cycle_clip (delivered via dora start --env).",
      "Ensure worker thread exits and drops sherpa_onnx::OfflineTts on light sleep; reject pending/new TTS with VoiceReasonCode::VoiceNotReady.",
      "Reduce idle poll frequency when worker is unloaded (500ms timeout).",
      "Approval-gated verification: do not run cargo commands without explicit user approval."
    ],
    "acceptance": [
      "POWER_BOOT_MODE=cycle_clip starts edge_voice without spawning Sherpa TTS worker and emits VoiceState::Unavailable.",
      "Event::ParamUpdate power_mode=\"light\" cancels/drains worker, frees TTS model, and emits VoiceState::Unavailable; power_mode=\"active\" emits Loading and reloads worker.",
      "Unit tests validate param parsing, boot-mode detection, and idle timeout behavior."
    ],
    "verification": [
      "Approval-gated: cargo test -p edge_voice",
      "Approval-gated: cargo clippy -p edge_voice --all-targets -- -D warnings",
      "Approval-gated: cargo fmt --all -- --check"
    ]
  },
  {
    "id": "param-update-central-stt",
    "title": "Handle power_mode ParamUpdate, POWER_BOOT_MODE=standby, and single-loader guard in central_speech_recognizer",
    "blocked_by": [
      "power-shared-types"
    ],
    "allowed_files": [
      "orchestra/central_speech_recognizer/src/runtime.rs",
      "orchestra/central_speech_recognizer/src/startup.rs",
      "orchestra/central_speech_recognizer/src/status.rs"
    ],
    "constraints": [
      "Skip initial Sherpa load and emit SttState::Standby when POWER_BOOT_MODE=standby (OQ2).",
      "Retain/reuse or join the single in-flight sherpa-model-loader handle across Loading/Standby/Active bounces so a second concurrent loader thread can NEVER be spawned (F11).",
      "Use events.recv() (zero polling) in Standby once no loader is in flight; answer stt_status_request immediately.",
      "Approval-gated verification: do not run cargo commands without explicit user approval."
    ],
    "acceptance": [
      "POWER_BOOT_MODE=standby boots directly into SttState::Standby with zero Sherpa model allocation until power_mode=\"active\" arrives.",
      "Event::ParamUpdate power_mode=\"standby\" flushes browser sessions, joins decode worker (dropping OfflineRecognizer), drops VAD sessions, and emits SttState::Standby; power_mode=\"active\" emits Loading and reloads Ready.",
      "Unit tests prove param parsing, standby boot detection, SttState::Standby status construction, and single-loader reuse on rapid standby->active bounce (loader spawn count == 1)."
    ],
    "verification": [
      "Approval-gated: cargo test -p central_speech_recognizer",
      "Approval-gated: cargo clippy -p central_speech_recognizer --all-targets -- -D warnings",
      "Approval-gated: cargo fmt --all -- --check"
    ]
  }
]
```

- [x] <!-- evcrate-task:param-update-gst-camera --> Handle power_mode ParamUpdate in kornia_capture to close camera and unload YOLO/ReID in Light Sleep
- [x] <!-- evcrate-task:param-update-audio-capture --> Handle power_mode ParamUpdate in audio_capture using Step 0 F2 stream_wanted and rebuild_backoff
- [x] <!-- evcrate-task:param-update-audio-playback --> Handle power_mode ParamUpdate and --env POWER_BOOT_MODE=cycle_clip in audio_playback
- [x] <!-- evcrate-task:param-update-edge-voice --> Handle power_mode ParamUpdate and --env POWER_BOOT_MODE=cycle_clip in edge_voice to unload/reload TTS
- [x] <!-- evcrate-task:param-update-central-stt --> Handle power_mode ParamUpdate, POWER_BOOT_MODE=standby, and single-loader guard in central_speech_recognizer

## Completion Record (2026-12-10)

- Approved 2026-12-10 (“Approve with noted issues”) after review cycle 3; verification records 268 passed, 0 failed, 3 ignored, with formatting, clippy, and locked workspace check passed ([review](../reports/evc-code-reviewer-261210-1206-standby-phase02-03-cycle3.md)).
- **Deferred to Phase 06; not verified:** live Dora `ParamUpdate`, real camera/ALSA lifecycle, model-memory release, wake latency, OS signal handling, and Docker/ARM acceptance. No hardware acceptance criterion is marked complete.


## Success Criteria

- All 5 crates pass unit tests, clippy (`-D warnings`), and `cargo fmt --check` once approved.
- **Deferred to Phase 06 (not verified):** Live runtime verification of device release (`fuser` / ALSA / RSS drop) in Light Sleep, ~200 MiB STT unload and Standby boot, and model-free `cycle_clip` boot.

## Risk Assessment

- **USB camera / ALSA reopen EBUSY after Light Sleep**: Reopen failures log `warn!` and keep node alive; `audio_capture` delegates to Step 0 F2's `rebuild_backoff.on_rebuild_failure(now)` for automatic recovery.
- **Duplicate Sherpa loader on rapid `standby <-> active` toggle (F11)**: Eliminated by `InFlightLoader` reuse/join invariant + unit test.
- **Rollback**: Each crate task is an independent commit and reverts cleanly without affecting other nodes.

## Security Considerations

- `Event::ParamUpdate` and `--env POWER_BOOT_MODE` originate only from local `power_service` / Dora coordinator. Values are strictly matched against fixed string enums (`active | light | standby | cycle_clip`).

## Next Steps

- All 5 tasks unblock Phase 05 (`docker-power-service-integration`) and Phase 06 (`runtime-acceptance-standby-suite`).
