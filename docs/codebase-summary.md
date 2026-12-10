# Codebase Summary

Snapshot date: 2026-12-10

## Scope

- Distributed rover control stack with Dora and Zenoh.
- Workstation/orchestra side for UI, speech, TTS, and bridge fan-out.
- Rover side for capture, ML inference, control, and rover-side JPEG view output.
- Shared Rust types in `robo_rover_lib`.
- Web UI in `robo-control-app`.


## Dora 1.2.0 Migration Status

- Phase 01 updates the workspace toolchain to Rust 1.100.1 and the direct Dora dependency to `dora-node-api` 1.2.0 with `arrow-v59`; the lockfile resolves Arrow 59.3.3 and Zenoh 1.10.2. `dora-core` is no longer a direct workspace dependency.
- Phase 02 ports Rust node sources to the 1.2.0 API. Import Arrow from `dora_node_api::arrow_v59` (often aliased as `arrow`); `Event::Input` data is a `DoraArray` and should be read through `data.as_array()` as a borrowed `&ArrayRef` without copying. Convert Dora node errors with `.map_err(eyre::Report::from)`.
- Phase 03 aligns Docker builders and the Dora CLI with Rust 1.100.1 and Dora 1.2.0 (`dora-node-api` with `arrow-v59`; no `dora-core`); `rust-format` CI uses Rust 1.100.1, and `pybullet_sim` requires Python >=3.11 plus `dora-rs>=1.2,<2`. Entrypoints strip `build:` because image binaries are prebuilt; compose no longer sets container-wide `ZENOH_CONFIG`, while both bridges read `BRIDGE_ZENOH_CONFIG` from the dataflows. Rover sets `ORT_STRATEGY=system` to skip the download build script and copies staged amd64 ONNX Runtime 1.16.3 from `models/.runtime`; run `make models` before Docker builds. ARM64 ORT is a follow-up.
- Docker/CLI integration targets Dora 1.2.0; Phase 04 completed workstation amd64 runtime cutover, but end-to-end acceptance remains partial (tracking-worker latency exceeds 5 ms; servo output was unobserved). This describes integration tooling, not the migrated Rust node API; workspace manifest versions alone do not mean the overall migration is complete.
- Native Dora 1.2.0 startup uses `DORA_ZENOH_MULTICAST=off dora up`; per-node logs use `dora logs <dataflow-name> --node <node-name>`.
- Workstation Docker caveats: `docker-compose.workstation.yml` supports rootful Docker Engine only (not Podman); `make status` reports containers via `docker ps -a`. Zenoh shared memory can fall back to heap buffering in containers; SHM sizing remains a follow-up.


## Current Architecture

- Rover keeps capture, ML, and servo local; `kornia_capture` now isolates vision work in a dedicated worker.
- Main loop submits frames only when detection/tracking is enabled.
- Latest-frame slot is capacity-one, so fresh frames replace stale unprocessed frames.
- Worker results older than 150ms are dropped before publish.
- View/video output is throttled separately with `SOURCE_FPS` and `VIEW_STREAM_FPS`.
- Published video topic is `rover/{entity_id}/video/jpeg/v1`.
- Web UI receives `video_frame` as metadata plus binary JPEG bytes.
- Web UI emits authenticated, rate-limited media demand. `MediaDemandRegistry` scopes each hold by rover, consumer, and resource (camera, JPEG, microphone), so one browser or future recorder cannot release another consumer's media.
- Browser demand pins its rover at acquisition and is migrated only for that browser on fleet selection; disconnect, expiry, idle cleanup, and process shutdown release owned demand idempotently.
- Effective `0 -> 1` / `1 -> 0` transitions become `TargetedMediaControl` messages. Orchestra validates the target against the active fleet and decomposes only changed resources into the existing exact-rover camera, stream, and audio topics.
- `robo_rover_lib::recording_types` provides version-1, validated JSON contracts for future file-session commands/statuses, clip queries/results, and playback tickets; file-session Socket/Dora names are reserved as `recording_session_*`.
- `kornia_capture` gates view publication plus worker frame submission; local capture continues even when ML/tracking is disabled.
- Rover dataflows set `DETECTOR_INTRA_THREADS=2` and `REID_INTRA_THREADS=1`.
- `rover_controller` expires its cached visual-servo command after `SERVO_COMMAND_TIMEOUT_MS` (default 500 ms; missing, empty, unparseable, or 0 falls back to 500 ms), allowing manual drive/Stop to take over. Expiry is evaluated only on command input; there is no timer or automatic Stop when servo input dies. A `Normal` Stop received while servo is fresh is outranked and not replayed. On `Event::Stop`, the node best-effort sends Stop on `processed_rover_command`. Neither rover dataflow sets `SERVO_COMMAND_TIMEOUT_MS` or actively consumes `processed_rover_command` (the main flow's simulation edge is commented out). Verified by unit tests only; no runtime run.
- `audio_capture` auto-selects the preferred input device, assigns `stream_id`, `frame_id`, and `capture_timestamp_ms` to F32 frames, and records signal-level observability for silence detection.
- Rover `audio_converter` converts capture F32 to S16LE while preserving capture identity.
- Rover Zenoh publishes versioned PCM v1 packets; orchestra validates them and only accepts bounded legacy F32LE during rollout.
- Orchestra forwards S16LE directly to `web_bridge`, which emits binary audio attachments to browsers.
- `orchestra/media_recorder` is the Phase 2 Dora node for validated rover JPEG and PCM ingestion. It reads `RECORDING_ROOT`, optional `FFMPEG_PATH`/`FFPROBE_PATH`, and `RECORDING_*` limits; uses one bounded FIFO queue where a new video frame replaces the oldest queued video, or the oldest queued audio if no video is queued; writes `.partial/<recording_id>.mp4.partial` plus adjacent manifests; and atomically promotes finalized MP4/manifest pairs only after FFmpeg and ffprobe validation succeed.
- Phase 3 now wires `media-recorder` into `orchestra/orchestra-dataflow.yml`,
  exposes authenticated/rate-limited `recording_session_command`,
  `recording_clip_list`, and `recording_playback_ticket` Socket.IO events, and
  correlates recorder responses by request ID with reconnect status replay.
  `RECORDING_CONTROL_QUEUE_CAPACITY` and `RECORDING_REQUEST_TIMEOUT_SECONDS`
  bound bridge control state. Playback tickets are short-lived in-memory
  capabilities; `/recordings/playback/:ticket` streams finalized MP4 content
  with one-range `GET`/`HEAD` support after component-wise no-follow path
  authorization and file/manifest identity checks. Phase 4 still owns container
  deployment wiring around recorder output.
- Phase 5 adds the shared `MediaRecordingPage` with authenticated relative-path
  session controls, concurrent per-rover status cards, finalized clip browsing,
  short-lived ticket playback, reconnect/auth cleanup, and deterministic Vitest
  plus fake-Socket.IO Playwright coverage for desktop and mobile layouts.
- `recording_scheduler` persists private Mongo outbox snapshots for replay and
  acknowledgement, deterministically merges bridging overlap groups using the
  earliest `(planned_start, occurrence_id)` directory, and uses schedule
  supersession/tombstones to prevent cancelled future occurrences from reviving.
- The scheduler lifecycle reaches signed-in clients through authenticated
  `recording_occurrence_status` and `recording_scheduler_status` broadcasts.
  The scheduler UI is a third shared CONTROL/RECORDINGS/SCHEDULER view and is
  bound to the selected rover. Its normalized store uses authoritative
  snapshots, accepts only monotonic same-rover occurrence updates, and resets
  pending state before reconnect, authentication, or selected-rover resync.
  Schedule CRUD uses request IDs and revision compare-and-set; the UI does not
  make durable optimistic changes, and a conflict installs the server's current
  schedule before the user reapplies an edit. Manual recording remains usable
  when scheduler readiness is degraded.
- Phase 6 verified one-time and overlapping scheduled recordings, final-owner stop, and scheduler-disable/manual-recording rollback on the rootless Podman `linux/amd64` workstation stack. This is not ARM64 image execution or Raspberry Pi camera/audio acceptance; physical ARM acceptance remains pending.
- `central_speech_recognizer` now follows the Phase 01 STT contract: `SpeechTranscription` carries `source_kind`, `profile`, `target_entity_id`, `entity_id`, `stream_id`, `utterance_id`, `language`, `timestamp`, `duration_ms`, and optional `confidence`; `SttStatus` carries `state`, `profile`, `language`, `timestamp`, `error`.
- Authenticated browsers control STT streams with `voice_command_control` start/stop events and send ordered Float32 frames with `voice_command_audio`; the web bridge owns stream identity, snapshots the selected rover at start, and forwards bounded start/audio/stop messages to central STT.
- `central_speech_recognizer` has completed the Sherpa Phase 02 runtime cutover: it provisions fixed English/Vietnamese offline profile catalogs under `models/.cache/sherpa-onnx/asr`, validates required files, and loads Silero VAD plus the selected offline recognizer at startup.
- The live central STT decode loop accepts browser and rover streams, applies Sherpa VAD/offline recognition, and emits final-only transcriptions plus lifecycle status.
- Browser transcripts use the private `voice_command_transcription` event for their owning authenticated socket. Rover transcripts use authenticated `transcription` broadcasts. `stt_status` is cached and replayed on reconnect, with an explicit Dora status request when no cache exists.
- The UI now enforces the source split end to end: `VoiceControls` owns browser-private STT history and authoritative backend status/profile display, while `TranscriptionDisplay` shows only rover-origin fleet transcription with rover badges and null-safe confidence.
- Browser microphone transport lives in `packages/ui/src/hooks/use-browser-voice-capture.ts`. It emits exactly one start and one stop per stream, uses the actual `AudioContext` sample rate, forwards bounded Float32 frames in roughly 50 ms batches, flushes any partial frame before stop, and tears down media/worklet/context resources on stop, disconnect, unmount, mode switch, and deferred resume cancellation.
- Orchestra dataflow wires web-bridge `voice_command_audio`, `voice_command_control`, and `stt_status_request` outputs to central STT, and routes central `transcription` and `stt_status` outputs back to web-bridge.
- Browser STT transport limits are configured with `WEB_STT_QUEUE_CAPACITY`, `WEB_STT_STREAM_IDLE_SECONDS`, and `WEB_STT_CLOSING_SECONDS`.
- `web_bridge` maintains process-level `Arc<AudioDeliveryCounters>` (atomic, relaxed ordering) in `SharedState` so shutdown totals survive client disconnects; per-client `ClientState` counters remain for live debugging. Resolves the Approach A Phase 5 backlog item (Phase 06 completion report).
- Phase 05 added verification coverage for walkie/TTS pacing, queue policy assertions, and benchmark harness contract alignment; physical acoustic acceptance is still pending.

## Standby Prerequisite Reliability
- `audio_capture` uses `stream_recovery.rs` for atomic stream-fault signaling, 1–30 second rebuild backoff, reset after five healthy seconds, and five-second error-summary windows. The capture loop drops failed streams and retries from its Dora tick handler.
- Several `web_bridge` queue workers use `Notify` wakeups and bounded batch drains, yielding under backlog; its Dora event loop awaits `events.recv_async()`. `recording-processor-loops.rs` handles recording command/query forwarding and scheduler command/query/feedback processing, with notification-based idle waits plus expiry and retry timers.
- Orchestra wires `web-bridge` to the one-minute `power_keepalive` Dora timer input; its event handler explicitly accepts the input. The dataflow comment describes it as disarming the Dora 1.2 finish-straggler watchdog while the scheduler is inert or absent.
- `scripts/prune-dora-out.sh` prunes old UUID-named Dora run-log directories while keeping the newest N (default 10), preserving IDs reported as running by `dora list`, and leaving non-UUID entries and symlinks alone. It supports `--dry-run`; `make prune-dora-logs` exposes `KEEP` and `DRY_RUN`.

## Standby Power Service

- `common/power_service` now builds as a library and `power_service` binary. `main.rs` loads configuration and dispatches `OrchestraService` or `RoverService`; Orchestra coordinates managed rovers, cycle timers, Zenoh, and HTTP/SSE, while Rover reconciles persisted state, serves commands, publishes state, and auto-wakes after an Orchestra partition.
  - HTTP binds only to `127.0.0.1`: both roles expose `/health` (5-second cached Dora probe; default ports Orchestra `3031`, Rover `3032`); Orchestra additionally exposes `GET /v1/power/state`, `POST /v1/power/cmd`, `POST /v1/power/cycle-done`, and SSE `GET /v1/power/events`.
  - Zenoh defaults to peer mode with multicast disabled unless `POWER_ZENOH_CONFIG` supplies a JSON5 override. Orchestra listens on `tcp/0.0.0.0:7449`; Rover connects to `tcp/127.0.0.1:7449`. Keys: `power/{entity}/cmd` (queryable), `power/{entity}/state` (Rover publisher; Orchestra subscribes `power/*/state`), `power/orchestra/heartbeat`.
  - Environment: `POWER_ROLE` is required (`orchestra|rover`); Rover requires `ENTITY_ID`; Orchestra defaults `ENTITY_ID` to `orchestra` and requires `POWER_MANAGED_ROVERS` or `ENTITY_ID`. `POWER_DATAFLOW_NAME` defaults to `orchestra` or the entity ID; `POWER_DATAFLOW_YAML` to `orchestra/orchestra-dataflow.yml` or `rover-kiwi/rover-kiwi-dataflow.yml`.
  - Other defaults: `POWER_STATE_FILE=power-state.json`; `POWER_HTTP_PORT=3031`/`3032`; `POWER_ZENOH_LISTEN=tcp/0.0.0.0:7449` (Orchestra), `POWER_ZENOH_CONNECT=tcp/127.0.0.1:7449` (Rover); `POWER_MANAGE_DAEMON=true` (Orchestra)/`false` (Rover); `POWER_PRUNE_SCRIPT=scripts/prune-dora-out.sh`; `POWER_DORA_OUT_DIR=orchestra/out`/`rover-kiwi/out`; `POWER_PRUNE_KEEP=10`; `POWER_CYCLE_CLIP_SECONDS=10`; `POWER_PARTITION_WAKE_SECS=1800`; `DORA_BIN=dora`; `DORA_COORDINATOR_PORT` unset.
  - `POWER_STOP_ON_EXIT=false` (true/1/yes enables stopping the managed dataflow on service exit); `POWER_ZENOH_CONFIG` is unset by default. Runners pass `POWER_BOOT_MODE` to dataflows for boot restoration.
  - `config` validates settings; `dora_ctl` wraps Dora CLI lifecycle/parameter commands; `persistence` stores power state; `pruner` wraps `scripts/prune-dora-out.sh`; `state_machine` runs a single-owner actor for Orchestra/Rover FSMs.
- `power_mode` Dora `Event::ParamUpdate` handlers now exist in Rover `gst-camera` (`kornia_capture`), `audio-capture`, `audio-playback`, `edge-voice`, and Orchestra `central-speech-recognizer`. Rover `light` mode closes the camera and unloads vision, closes mic capture and clears buffers, closes playback and fails active TTS, and stops/unloads the TTS worker while rejecting queued speech; `active` resumes each resource according to preserved demand. Central STT treats `light`/`standby` as model-unloaded standby and reloads on `active`, reusing a single in-flight model loader.
- Boot modes are consumed by nodes: Rover `POWER_BOOT_MODE=cycle_clip` skips opening audio output and starting the edge-voice TTS worker; Orchestra `POWER_BOOT_MODE=standby` skips initial STT model loading. Phase 05 now wires `power_service` into Docker packaging and native Make targets.
- `robo_rover_lib::types::power_types` defines version-1 power contracts, validation helpers, and Zenoh key helpers (`power_cmd_key` -> `power/{entity}/cmd`, `power_state_key` -> `power/{entity}/state`); `speech_types::SttState` includes `Standby`.
- Phase 04 adds `common/web_bridge/src/power_client.rs` (`PowerClient`) for loopback HTTP/SSE at `127.0.0.1:3031` (`POWER_SERVICE_URL`, default `http://127.0.0.1:3031`); `POST /v1/power/cmd` times out after 185 s. `apply_snapshot` atomically accepts monotonic snapshots and emits `PowerStateTransition` only when mode or active cycle changes; `PreStoppingGuard` holds the `pre_stopping` gate so competing commands receive `busy_transition`.
- `common/web_bridge/src/cycle_clip.rs` (`CycleClipManager`) waits up to 20 s for a first frame and replays demanded `TargetedMediaControl` every 1 s; clips use `standby-cycles` and a local `clip_seconds` timer. It tracks `stop_request_id`, releases internal recording requests/results, and reports terminal cycle outcomes through `/v1/power/cycle-done`.
- `common/web_bridge/src/main.rs` authenticates and rate-limits `power_command`, emits cached/live `power_state`, replies with `power_command_result`, and reports gated commands through `command_rejected`. OQ1 rejects `set_light_sleep`, `set_standby`, and `wake` for non-selected rovers with `not_selected_rover`. SetStandby's five-step pre-stop gates commands, disables tracking and stops rover/arm, drains recordings, settles, reissues stops with a 100 ms flush, then forwards the request.
- Voice `voice_command_audio` uses the power gate; `voice_status` drives pending `TtsConfigCommand` replay through `node_handle`. Wake to `Active` resets rover voice state and replays currently demanded media controls.
- Power-aware helpers: `MediaDemandRegistry::snapshot_entity_controls` snapshots demanded media; `VoiceRuntimeState::reset_rover_for_wake` / `pending_replay_command` rearm TTS config; `RecordingState::admit_internal` / `wait_recording_stopped` support non-socket stop waiters; `ScheduledRecordingCoordinator::reject_for_standby` sends non-retryable feedback in Standby, CycleClip, Waking, or `pre_stopping`, while Light Sleep remains allowed.
- `orchestra/orchestra-dataflow.yml` passes `POWER_SERVICE_URL` (default `http://127.0.0.1:3031`) and `POWER_PRE_STOP_SETTLE_MS` (default 600 ms) to `web-bridge`. The external `robo-control-app` implements `useStandbyPower`, `PowerControlPanel`, single Socket.IO `:3030` transport, `SttState::Standby`, and replaces the legacy power model ([contract](./contracts/power-ui-contract.md)).
- Both Docker Cargo workspaces include `common/power_service`; Dockerfiles build and copy `/app/bin/power_service`, install `curl`, copy `scripts/prune-dora-out.sh` as executable, and create `/var/lib/robo-fleet` (owned by `dora` in Orchestra). Orchestra exposes `3030`, `7447`, and `7449`.
- Both entrypoints export `DORA_ZENOH_MULTICAST=off` and service configuration, prepare their container dataflow, then `exec /app/bin/power_service`; Orchestra removes its temporary `$required_files` and clears the exit trap first.
- Compose enables `init: true`, mounts `orchestra-power-state` and `rover-power-state` at `/var/lib/robo-fleet`, assigns Dora coordinator ports `6013` (Orchestra) and `6014` (Rover), and probes `/health` at `127.0.0.1:3031` and `127.0.0.1:3032`. Orchestra defaults `POWER_MANAGED_ROVERS` to `rover-kiwi`.
- Workstation overrides default both power Zenoh endpoints to `tcp/127.0.0.1:7449` via `WORKSTATION_ORCHESTRA_POWER_LISTEN` and `WORKSTATION_ROVER_POWER_ENDPOINT`.
- Native `make run-power-orchestra` and `make run-power-rover` share coordinator port `6013`, use HTTP ports `3031`/`3032` and loopback Zenoh `7449`, with distinct persistent `XDG_STATE_HOME`-based state-file defaults. `validate-recording-path` invokes its script through `bash`.

## Documentation Notes

- `ARCHITECTURE.md` is the main system reference.
- `README.md` is the quick-start and feature entry point.
- `SETUP_ENVIRONMENT.md` is the local dependency checklist.
