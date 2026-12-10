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
- Browser microphone transport lives in `/home/loidinh/WS/glean-hub/embed-app/robo-control-app/src/hooks/use-browser-voice-capture.ts`. It emits exactly one start and one stop per stream, uses the actual `AudioContext` sample rate, forwards bounded Float32 frames in roughly 50 ms batches, flushes any partial frame before stop, and tears down media/worklet/context resources on stop, disconnect, unmount, mode switch, and deferred resume cancellation.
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

- `common/power_service` builds the `power_service` binary and library. Its configuration, `DoraCtl` CLI adapter, persistence, pruner, `state_machine`, Zenoh link, and HTTP server modules run the Orchestra coordinator and Rover service. Orchestra owns daemon startup, managed-rover state, cycle timers, and local HTTP/SSE; Rover owns its named dataflow, state publication, and partition auto-wake.
- `robo_rover_lib/src/types/power_types.rs` defines power commands, snapshots, and Zenoh keys; `robo_rover_lib/src/types/speech_types.rs` includes `SttState::Standby`.
- Dora `Event::ParamUpdate` handles `power_mode=light|active` on the four Rover heavy nodes `gst-camera` (`kornia_capture`), `audio-capture`, `audio-playback`, and `edge-voice`. Orchestra's `central-speech-recognizer` handles `power_mode=standby|active`; its parser also recognizes `light`. `POWER_BOOT_MODE` start overrides configure `awake`, `cycle_clip`, or `standby`; nodes use them to avoid starting resources that should be unloaded.
- `common/web_bridge/src/power_client.rs` handles Orchestra loopback HTTP/SSE; `cycle_clip.rs` handles periodic recordings. `main.rs` handles authenticated `power_command`, live/cached `power_state`, `power_command_result`, and gated-command rejection.
- Both Docker workspaces package `power_service`; Compose uses separate power-state volumes and coordinator ports `6013`/`6014`. Entrypoints execute `/app/bin/power_service`; `/health` remains successful for a healthy Standby state.
- The browser controls one selected rover for Light Sleep, Standby, and Wake; other-rover actions return `not_selected_rover` (OQ1).

## Documentation Notes

- `ARCHITECTURE.md` is the main system reference.
- `README.md` is the quick-start and feature entry point.
- [Power UI wire contract](./contracts/power-ui-contract.md) documents browser power event schemas and selected-rover rules.
- `SETUP_ENVIRONMENT.md` is the local dependency checklist.
