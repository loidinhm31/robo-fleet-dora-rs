---
title: "Media recorder duration-limit deadlock fix"
description: "Remove audio-to-video circular wait, correct fractional video pacing, and prove sustained A/V recording beyond 60 seconds."
status: pending
priority: P1
effort: 13h
branch: main
tags: [bugfix, backend, media, ffmpeg, frontend, critical]
created: 2026-09-16
---

# Media recorder duration-limit deadlock fix

## Overview

Fix the ~28-second recording ceiling at its backpressure boundary. Keep FFmpeg video/audio writers independent, make the bounded audio handoff non-blocking under saturation, count degraded audio, replace truncated millisecond frame pacing with a rational frame clock, then run a real-time >=60-second A/V regression. Add rolling-compatible live drop telemetry so operators see degradation before stop/finalization.

Paths below are repository-relative unless marked **external UI checkout**. Line ranges describe the current tree and must be re-grounded before edits.

## Evidence and current behavior

- Root-cause report: `plans/reports/debugger-260916-1358-recording-duration-limit.md:10-35,42-103,204-280`.
- Audio buffer ceiling: FFmpeg queue `512 * 50 ms = 25.60 s` + 64 KiB pipe at 32,000 B/s `= 2.048 s` + 8 recorder chunks `= 0.40 s`; total `28.048 s`.
- FFmpeg already owns separate video/audio `PipePump` threads: `orchestra/media_recorder/src/ffmpeg-session.rs:120-191,322-383`.
- Deadlock remains because the sole session producer calls blocking audio `PipeQueue::enqueue`: `ffmpeg-session.rs:411-447`; full non-coalescing queue waits forever while FFmpeg waits for video.
- Video enqueue coalesces and does not wait: `ffmpeg-session.rs:425-436`. Audio enqueue waits: `438-446`.
- `run_worker` dispatches both streams serially: `orchestra/media_recorder/src/session-manager.rs:349-598`; a blocked audio call prevents later video calls.
- 30 FPS interval truncates to 33 ms at `session-manager.rs:463`, then repeats at `605,644,672`; error accumulates instead of preserving the `1000/30` rational timebase.
- Existing live test stops after 6.2 s: `orchestra/media_recorder/tests/recording-workflow.rs:554-698`; it never crosses the 28.05 s threshold.
- Current status contract has no drop counters: `robo_rover_lib/src/types/recording_types.rs:85-96`. Recorder mutates shared status only at start/terminal transitions: `session-manager.rs:454-457,677-680`.
- `web_bridge` already deduplicates and forwards changed status: `common/web_bridge/src/main.rs:3663-3728`; no new Socket.IO event needed.

## Required invariants

1. Full audio handoff can never block `run_worker`; video submission remains runnable.
2. Video and audio queues stay bounded. No unbounded channel, byte accumulator, retry backlog, or larger queue as a substitute for correctness.
3. Audio overload degrades explicitly: evict oldest pending audio, count entries/bytes, log it, continue recording. Never replay dropped bytes as later silence; that restores the same unbounded work/circular wait.
4. Existing video coalescing/backlog cap and stop/finalization timeout remain intact.
5. Capture timestamps remain timeline authority. CFR frame count uses exact integer-rational math, not repeated integer division or floating-point accumulation.
6. Final MP4 remains one H.264 video plus one mono AAC stream; manifest duration remains close to ffprobe duration.
7. Existing manifests remain readable. Status additions tolerate old recorder/new UI and new recorder/old UI during rolling deployment.
8. No Zenoh topic, rover capture, storage path, authorization, or media-demand change.

## Option analysis and decision

| Option | Benefit | Cost/risk | Decision |
|---|---|---|---|
| A. Make audio `enqueue` non-blocking; evict oldest pending chunk | Smallest root-cause fix; bounded memory/work; video immediately progresses | Audio discontinuity under real overload; must count it | **Adopt** |
| B. Add new audio/video dispatcher threads before existing pipe pumps | Producer calls can be isolated | Duplicates the independent `PipePump` layer already present; still needs bounded-channel drop policy; more shutdown/join states | Do not add another layer now |
| C. Existing independent pipe pumps + policy-specific non-blocking bounded queues | Breaks circular wait with current architecture; least moving parts | Requires explicit queue result/stats and regression coverage | **Recommended combination** |
| Increase `thread_queue_size`, Linux pipe size, or recorder capacity | Moves threshold | Deadlock remains; increases latency/memory | Reject |
| Unbounded audio queue | Avoids immediate producer block | Unbounded memory/finalization work; hides slow encoder | Reject |
| Coalesce dropped audio into deferred silence/work | Could preserve nominal duration | Retains unbounded logical work and can recreate finalization stall | Reject |

## Technical design

### 1. Policy-specific pipe queue

Replace `coalesce: bool` with a small explicit policy enum in `orchestra/media_recorder/src/ffmpeg-session.rs:322-447`:

- `VideoCoalesce`: preserve current tail replacement, logical-copy count, and `MAX_COALESCED_VIDEO_COPIES` failure.
- `AudioDropOldest`: if capacity exists, push normally; if full, `pop_front`, account evicted entry count and byte count, then `push_back` incoming payload and return immediately.
- Queue admission returns a typed outcome or stores monotonic stats under the existing mutex. Expose an immutable `PipeQueueStats { evicted_entries, evicted_bytes }` through `PipePump`/`FfmpegSession` for live status and final manifest accounting.
- Keep the current pump thread per file descriptor and nonblocking pipe `poll`: `ffmpeg-session.rs:471-547`. The writer may wait on its own pipe; the session producer may not wait for audio queue space.
- Remove `PIPE_SEND_TIMEOUT` and the audio `Condvar::wait_timeout` loop once no caller uses it. Keep the condvar for worker wake/close.
- Count queue evictions as audio gaps. Track bytes for logs/diagnosis; do not convert evicted bytes into delayed write work.

### 2. Rational video frame clock

Add a private, integer-only frame clock beside `run_worker` in `orchestra/media_recorder/src/session-manager.rs:349-598` rather than a new module:

- Map capture-relative PTS to a CFR slot with checked/saturating `u128` arithmetic: `slot = round(pts_ms * fps / 1000)`.
- Track emitted frame count. Before each new JPEG, repeat the previous JPEG until the current target slot; then emit the current JPEG once.
- Derive encoded video end from emitted frames: `round(emitted_frames * 1000 / fps)`. One 30 FPS frame is ~33 ms; 1,800 frames are exactly 60,000 ms.
- Use this derived end for final silence and completed/failed duration at current sites `session-manager.rs:604-672`.
- Keep `last_video_pts` for capture max-duration enforcement; do not mix capture PTS and encoded CFR duration.
- Avoid `f64`: deterministic cross-platform rounding, no cumulative 33 ms truncation.

### 3. Live counters and status cadence

Extend internal `SessionStatus` at `session-manager.rs:27-50` with `dropped_video` and `audio_gaps`. At most once per second while recording, update the shared status snapshot with:

- rational current duration;
- current partial-file bytes;
- `BoundedInputs::dropped_video()`;
- timeline audio gaps plus audio pipe evictions.

The recorder main loop already emits snapshots (`orchestra/media_recorder/src/main.rs:34-40`); `web_bridge` already broadcasts only changed values. Do not add a timer thread or new event name.

Add `dropped_video` and `audio_gaps` to `RecordingSessionStatus` with serde defaults in `robo_rover_lib/src/types/recording_types.rs:85-96`. Keep protocol version 1 because the change is additive and rolling-compatible:

- Rust new reader + old payload: missing fields deserialize to zero.
- Old reader + new payload: serde ignores unknown fields.
- External TypeScript fields are optional and rendered with `?? 0`.

Final manifest keeps its existing fields (`orchestra/media_recorder/src/clip-catalog.rs:12-19`); add pipe eviction count into existing `audio_gaps`, avoiding a manifest schema migration.

## Affected files

| Action | Path and current lines | Change |
|---|---|---|
| Modify | `orchestra/media_recorder/src/ffmpeg-session.rs:12-22,120-237,322-491` | Explicit queue policies; non-blocking oldest-audio eviction; queue stats; focused unit tests at `643-665` |
| Modify | `orchestra/media_recorder/src/session-manager.rs:27-50,349-680,714-858` | Status counters/cadence; rational frame clock; all truncated interval call sites; unit tests |
| Modify | `orchestra/media_recorder/tests/recording-workflow.rs:63-70,554-698` | Convert 6.2 s test to paced >=60 s regression; assert completion, duration, streams, skew, video drops |
| Modify | `robo_rover_lib/src/types/recording_types.rs:85-96,263-286` | Backward-compatible status counters |
| Modify | `robo_rover_lib/src/types/recording_types_tests.rs:76-90,143-168,202-220` | Default/validation/golden JSON coverage |
| Modify | `common/web_bridge/src/recording-socket.rs:61-108,239-255` | Prove duplicate status suppression and counter-change forwarding; production forwarding stays unchanged |
| Modify | `ARCHITECTURE.md:807-831,848-857` | Record independent bounded pipe queues, audio degradation, and live drop observability |
| Modify | `docs/codebase-summary.md:31-46` | Replace stale single-queue-only summary with ingress + per-pipe behavior and telemetry |
| Modify, external UI checkout | `/home/loidinh/WS/glean-hub/embed-app/robo-control-app/packages/shared/src/types/recording.ts:71-81` | Optional `dropped_video`/`audio_gaps` mirror |
| Modify, external UI checkout | `/home/loidinh/WS/glean-hub/embed-app/robo-control-app/packages/shared/src/types/recording-fixtures.ts:9-19` | Counter fixture values |
| Modify, external UI checkout | `/home/loidinh/WS/glean-hub/embed-app/robo-control-app/packages/ui/src/components/features/recording-session-control.tsx:60-68` | Live `DROPPING VIDEO` / `AUDIO GAPS` warning, accessible text |
| Modify, external UI checkout | `/home/loidinh/WS/glean-hub/embed-app/robo-control-app/packages/ui/src/components/features/recording-session-control.test.tsx:14-130` | Counter warning and clear-state tests |

No change planned for `orchestra/orchestra-dataflow.yml`: existing `recording_session_status` edge at `193-224,270-275` carries the additive fields.

## Phases

### Phase 1 — Decouple audio/video progress at the pipe handoff (4h)

1. In `ffmpeg-session.rs:322-409`, replace the boolean queue mode with named video/audio policies; preserve one writer thread per pipe.
2. In `411-447`, implement constant-time full-audio eviction under the existing mutex. Never call `wait_timeout` for audio.
3. Record evicted entries and bytes with saturating counters; expose snapshots through `PipePump` and `FfmpegSession`.
4. Keep failure checks before enqueue, closed-queue rejection, video coalescing cap, close/cancel/join ordering, and bounded finalization unchanged.
5. Add direct queue unit tests: capacity never exceeds 8; ninth audio admission evicts first and returns; newest audio retained in FIFO order; counters exact; video coalescing behavior unchanged; close rejects admission.
6. In `session-manager.rs:510-583,602-662`, merge audio eviction count into timeline/manifest `audio_gaps`; add rate-limited warning with recording ID, total evictions, and bytes.

**Exit:** no full-audio state can wait on queue capacity; video handoff remains callable; memory/work bounds preserved.

### Phase 2 — Eliminate fractional-frame drift; preserve bounded ingress (3h)

1. Introduce the private rational frame-clock helper and checked multiply/divide rounding.
2. Replace interval/repeat logic at `session-manager.rs:461-509`. Track emitted frames explicitly; avoid per-frame floating point/allocation.
3. Replace final-silence and status-duration expressions at `604-672` with the same rational clock output. Delete every `1000 / video_fps` timing use in this path.
4. Keep shared `BoundedInputs` at configured capacity and its video-preferred policy (`74-155`). Do not expand it or split it unless Phase 3 proves another blocking producer operation.
5. Add unit cases for 24, 29/30, and 60 FPS boundaries; specifically prove 1,800 frames at 30 FPS maps to 60,000 ms and no 600 ms/minute drift.
6. Update live status no more than once/second with duration, bytes, video drops, and audio gaps; terminal status uses the same counters.

**Exit:** frame count/duration derive from one rational model; no truncated interval remains; ingress remains bounded and non-backpressuring.

### Phase 3 — Sustained >=60-second A/V regression and targeted verification (3h)

1. Extend/rename `paced_live_sized_audio_video_preserves_capture_duration_on_stop` at `recording-workflow.rs:554-698`; do not add a second redundant real-time test.
2. Configure `max_duration_ms >= 70_000`, sufficient output bytes, and a bounded finalization deadline.
3. Preserve production pressure: 640x480 JPEG, 15 FPS capture timestamps, 30 FPS CFR output, mono 16 kHz S16LE, 50 ms/1,600-byte audio chunks, initial pre-video audio burst, 2 ms pacing loop.
4. Feed for at least 60.2 s, stop, and require terminal completion within a bounded deadline. The test must not be `#[ignore]` unless CI places it in an explicit always-run long-integration lane.
5. Assert: one completed clip; ffprobe/validator sees one H.264 + one AAC stream; MP4 duration >=58,000 ms; manifest-to-MP4 duration delta <=150 ms; A/V stream skew <=500 ms where ffprobe exposes stream durations; `dropped_video == 0`; no hang at/after 28.05 s.
6. Run focused proof:
   - `cargo test -p media_recorder ffmpeg_session::tests -- --nocapture`
   - `cargo test -p media_recorder session_manager::tests -- --nocapture`
   - `cargo test -p media_recorder --test recording-workflow paced_live_sized_audio_video_preserves_capture_duration_on_stop -- --nocapture`
   - `cargo test -p robo_rover_lib recording_types_tests -- --nocapture`

**Exit:** real FFmpeg sustained recording crosses twice the former ceiling and finalizes with the requested duration and zero admitted-video loss.

### Phase 4 — Surface live degradation; document and rollout (3h)

1. Add serde-defaulted counters to the Rust status and update constructors/golden JSON tests.
2. In `common/web_bridge/src/recording-socket.rs`, add a focused cache test: exact duplicate returns unchanged; increased counter returns changed. Keep forwarding code at `main.rs:3663-3728` as-is.
3. Coordinate the separately versioned UI checkout. Add optional TS counters, fixture values, visible warning badges only when nonzero, and an `aria-live` assertion. Preserve local elapsed timer behavior.
4. UI proof from `/home/loidinh/WS/glean-hub/embed-app/robo-control-app`:
   - `pnpm --filter @robo-fleet/ui test -- recording-session-control.test.tsx`
   - exercise an active status with counters changing from 0 to nonzero; confirm warning appears without state/timer reset.
5. Update architecture/codebase summary after behavior is proven. State that queue growth is not mitigation and audio loss is observable graceful degradation.
6. Staged rollout: recorder/shared contract/web bridge first (old UI safely ignores fields), then UI. Observe counter rates and 60+ s clip durations before broad deployment.

**Exit:** operators see live degradation; old/new components interoperate; docs match behavior.

## Verification strategy

- **Root-cause unit proof:** direct full audio queue admission returns immediately and evicts exactly one oldest entry.
- **Scheduling unit proof:** rational frame clock has exact 60 s result at 30 FPS and stable non-divisor behavior.
- **Behavioral proof:** paced real FFmpeg run exceeds 60 s and cleanly stops/finalizes.
- **Artifact proof:** `validate_mp4` plus ffprobe duration/stream assertions; manifest counters and duration agree.
- **Transport proof:** changed counters invalidate web-bridge dedup once; duplicate snapshots remain suppressed.
- **UI proof:** nonzero counter renders warning while timer and controls remain usable.
- **Manual smoke after targeted tests:** run one 90 s recording in the Orchestra stack, inspect live warnings, stop, then compare wall clock, manifest, and `ffprobe`. This is deployment smoke, not a replacement for the permanent 60 s regression.

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| Audio content discontinuity when overloaded | Oldest-only bounded eviction; count gaps/bytes; visible warning; video timeline remains authoritative |
| Eviction masks a permanently undersized encoder | Retain video backlog cap/process failure and finalization timeout; log monotonic audio eviction totals; do not silently grow buffers |
| Off-by-one CFR repeats | One helper owns slot/repeat/end calculations; boundary unit tests; ffprobe duration assertion |
| Long test is host-load sensitive | Real-time pacing, broad lower duration bound, bounded completion deadline, stream-skew tolerance; deterministic queue unit test covers saturation independent of CPU |
| Added live status traffic | Mutate snapshots at most 1 Hz per active session; reuse existing web-bridge dedup and event |
| Rolling contract mismatch | Serde defaults, optional TS fields, no event/protocol-version change |
| Old manifests fail catalog scan | Reuse existing manifest fields; no required manifest field added |
| Extra dispatcher threads complicate shutdown | Do not add them; retain current two `PipePump` workers and join path |

## Rollback plan

1. Ship as one backend artifact so queue policy and rational duration cannot diverge.
2. If regression appears, roll back recorder/web-bridge binaries together. Finalized MP4/manifest format remains compatible; additive status fields are ignored/defaulted.
3. UI may roll back independently because fields are optional and event name unchanged.
4. Do not roll back by increasing queue sizes or FFmpeg `thread_queue_size`; that only postpones the deadlock.
5. Preserve failed/partial artifacts under existing catalog rules for diagnosis; never delete unrelated recordings.

## Definition of done

- Audio queue saturation cannot block the session producer.
- Separate video pump continues while audio is saturated.
- No `1000 / video_fps` timing truncation remains in `run_worker` finalization/duration logic.
- Non-ignored >=60 s real-time A/V regression passes and reports `dropped_video == 0`.
- Final MP4 duration >=58 s, valid H.264/AAC, bounded A/V skew, clean stop.
- Audio evictions are counted in manifest/live status and visible in UI when nonzero.
- Architecture and codebase summary describe the implemented bounds and degradation policy.

## Unresolved questions

1. Should a sustained audio-eviction rate eventually fail the session, or remain graceful degradation with warning only? Recommendation: warning only for this fix; define a failure threshold from production data later.
2. Which CI lane should own the unavoidable 60+ s FFmpeg test while keeping it always-run? Recommendation: media-recorder integration lane, not `#[ignore]`.
3. Is `-thread_queue_size 512` still needed after the fix? Recommendation: leave unchanged; benchmark separately because resizing it is not a correctness fix.
4. Physical rover acceptance: does ARM64 camera/ML load introduce timestamp regressions or additional drops? Run the 90 s deployment smoke on hardware after workstation proof.
5. External UI checkout path differs from the stale architecture path (`/mnt/data/...`); confirm `/home/loidinh/WS/glean-hub/embed-app/robo-control-app` is the deployment source before Phase 4.