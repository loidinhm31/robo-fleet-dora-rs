# LightSleep Scheduler Media-Wake & Live Browser E2E Report

- **Date:** 2026-12-11
- **Branch:** `standby-lightsleep-scheduler-e2e` (base `fd3285b`)
- **UI Checkout (read-only):** `/home/loidinh/WS/glean-hub/embed-app/robo-control-app` (`main` @ `638657d`, includes Deferred S3)
- **Overall Verdict:** **PASS** (Rust workspace gate 633/633 tests, 0 clippy warnings, release build green; Live Browser E2E 5/5 scenarios passed with 0 errors and 0 console errors)

## 1. Scope & Implementation Summary

### Part 1 — Recording-Only Media Wake in `LightSleep` & Deferred S3 Stop-Command Fix

Enabled scheduled recordings (and cycle clips) to wake camera + microphone capture exclusively for recording while the rover remains in `PowerMode::LightSleep`:

- **Wire Contracts (`robo_rover_lib`, `orchestra/zenoh_bridge`, `orchestra/command_parser`)**:
  - Added optional backwards-compatible `light_sleep_recording_wake: Option<bool>` (`#[serde(default, skip_serializing_if = "Option::is_none")]`) to `TargetedMediaControl`, `CameraControl`, and `AudioControl`.
  - Forwarded `light_sleep_recording_wake` in `orchestra/zenoh_bridge` (`targeted_media_payloads`) from `TargetedMediaControl` into both `CameraControl` and `AudioControl`.
- **Media Demand Registry & Power Gating (`common/web_bridge`)**:
  - Added recording-consumer tracking (`scheduled:*`, `recording:*`, `cycle_clip:*`) in `MediaDemandRegistry` (`has_recording_demand`, `acquire_recording_consumer`, `release_recording_consumer`, `shutdown_controls`) and emitted `TargetedMediaControl` with `light_sleep_recording_wake: Some(true)` / `Some(false)` even when browser viewers concurrently hold camera/stream demand.
  - Wired `enqueue_recording_demand`, `release_recording_demand`, `cycle_clip`, `Event::Stop` shutdown, and `handle_power_transition(LightSleep)` replay when recording demand is active.
  - **Deferred S3 Fix (discovered during live browser E2E)**: Added `camera_control_requires_active_power`, `audio_control_requires_active_power`, and `stream_control_requires_active_power` in `common/web_bridge/src/main.rs` so browser `Stop`/`Pause` demand-release commands bypass `check_socket_command_allowed` in `LightSleep`/`Standby`, while all `Start`/`Resume`/unknown commands remain blocked (`rover_in_light_sleep` / `rover_in_standby`).
- **Capture Nodes (`rover-kiwi/kornia_capture`, `rover-kiwi/audio_capture`)**:
  - Added `recording_wake: bool` to `PowerModeGate` (`should_hold_camera_open = desired_camera_open && (!light_sleep || recording_wake)`) and `audio_capture` (`is_light_sleep_suppressed = power_light_sleep && !recording_wake`).
  - Kept `VisionWorker` (YOLO/ReID) unloaded, tracking disabled, `edge-voice` unloaded, and `audio-playback` closed throughout `LightSleep` scheduled recordings.
  - Immediately closed `/dev/video0` and `/dev/snd/*` upon `recording_wake: Some(false)` release while preserving browser `desired_camera_open`/`stream_wanted` for automatic resume on `Wake`.

### Rust Workspace Verification Gate

| Command | Result | Details |
|---|---|---|
| `cargo fmt --all -- --check` | PASS | Clean formatting |
| `cargo clippy --workspace --all-targets -- -D warnings` | PASS | 0 diagnostics (only 2 pre-existing unused-dep manifest warnings on `pathfinding`/`image`) |
| `cargo test --workspace` | PASS | **633 passed, 0 failed** (including 164 in `web_bridge`, 35 in `audio_capture`, plus `kornia_capture`, `robo_rover_lib`, `orchestra_zenoh_bridge`, `command_parser`, `power_service`) |
| `cargo build --release --workspace` | PASS | All release binaries built cleanly |

---

## 2. Live Browser E2E Environment

- **Orchestra `power_service`:** `POWER_ROLE=orchestra`, `:3031`, Dora coordinator `:6013`, Zenoh `tcp/127.0.0.1:7449`, `RECORDING_SCHEDULER_ENABLED=true`, `web_bridge` Socket.IO `:3030`
- **Rover `power_service`:** `POWER_ROLE=rover`, `ENTITY_ID=rover-kiwi`, `:3032`, real V4L2 camera `/dev/video0`, real ALSA capture/playback, real Supertonic TTS + YOLO12n/OSNet models
- **MongoDB:** `robo-mongodb` (`127.0.0.1:27017`, fresh DB `robo_e2e_261211_r2`)
- **UI Dev Server:** `robo-control-app` (`pnpm dev` on `http://localhost:25010`, unmodified read-only checkout)
- **Browser:** Playwright Chromium (`chromium-1228`, `--mute-audio`, viewport `1440x900`), executed `2026-12-11T08:26:33.096Z` → `2026-12-11T08:30:03.559Z` (3m 30s)

---

## 3. Scenario Results Matrix

| # | Scenario | Status | Key Verification Evidence | Screenshot |
|---|---|---|---|---|
| 1 | Login & Active Baseline | **PASS** | Logged in via `ServerSettings` (`http://localhost:3030`), `ACTIVE` mode, 10+ live frames rendered, audio started via `TranscriptionDisplay`, `/dev/video0` held by `kornia_ca` and `/dev/snd/*` by `audio_cap`/`audio_pla` | [01-active-video-audio.png](e2e-261211-assets/01-active-video-audio.png) |
| 2 | Active → LightSleep + Deferred S3 | **PASS** | Clicked `Light Sleep` → `LIGHT SLEEP`; arm/movement controls disabled (`armHomeDisabled=true`); **Deferred S3**: clicked `Rover audio Stop` → confirmed cleanly with **0** `power-alert` and **0** `audio-release-unconfirmed` banners (`commandRejections=[]`); `lsof /dev/video0` empty; `lsof /dev/snd/*` (rover) empty; `rover-kiwi` stayed `Running` (11 nodes) | [02-lightsleep-deferred-s3.png](e2e-261211-assets/02-lightsleep-deferred-s3.png) |
| 3 | Live Scheduled Recording in LightSleep | **PASS** | Primary `CONTROL` tab remained mounted with active `CameraViewer` (browser holding `Camera+Jpeg` demand) while second tab created 1-min schedule `"LightSleep Proof 15:28"` (`scheduled/lightsleep-e2e`). Woke only `kornia_ca` + `audio_cap` while `power_mode=light_sleep`; `VisionWorker`, `edge-voice`, and `audio-playback` remained unloaded/closed. Completed naturally (`57.77s`, `1,231,718 B`, `state=completed`). Immediately after release: `lsof /dev/video0=[]` and `lsof /dev/snd/*=[]` while staying in `light_sleep`. Valid H.264 640×480 + AAC 16kHz mono MP4 verified via `ffprobe`. | [03-lightsleep-recording-active.png](e2e-261211-assets/03-lightsleep-recording-active.png) / [04-lightsleep-recording-completed.png](e2e-261211-assets/04-lightsleep-recording-completed.png) |
| 4 | LightSleep → Wake | **PASS** | Clicked `Wake` → `ACTIVE`; controls re-enabled; `VisionWorker`, `edge-voice`, and `audio-playback` respawned; live video **auto-resumed** (`387 → 399` frames) without clicking Start Stream | [05-wake-from-lightsleep.png](e2e-261211-assets/05-wake-from-lightsleep.png) |
| 5 | Active → Standby → Clip Library & Scheduler Rejection → SE8 Wake | **PASS** | Clicked `Standby` → `STANDBY`; `rover-kiwi` stopped (`orchestra` Running, 6 nodes); Socket.IO `:3030` stayed connected; `stt_status=standby`; Clip Library displayed `a7e291c3-18e1-4a27-b36c-69533cee6861.mp4`; 1-shot schedule in `Standby` rejected cleanly (`state=failed`, `reason_code=unavailable`, `detail="coordinator rejected scheduled transition"`); clicked `Wake` → `ACTIVE`, `rover-kiwi` restarted (`Running`, 11 nodes), viewer **auto-resumed live video (SE8)** (`408 → 421` frames), 0 `media-release-unconfirmed` banners | [06-standby-clip-library.png](e2e-261211-assets/06-standby-clip-library.png) / [07-wake-from-standby-se8.png](e2e-261211-assets/07-wake-from-standby-se8.png) |

---

## 4. Detailed Evidence

### 4.1 `lsof` Hardware Device Proof Across Transitions

| Phase | `/dev/video0` | `/dev/snd/*` (rover nodes) | Power Mode |
|---|---|---|---|
| Step 1 — Active (video + audio) | `kornia_ca` (PID 1590981) | `audio_cap` (PID 1590930, `pcmC1D0c`), `audio_pla` (PID 1590932, `pcmC1D0p`) | `active` |
| Step 2 — LightSleep (idle) | **empty (`[]`)** | **empty (`[]`)** | `light_sleep` |
| Step 3 — LightSleep (scheduled recording active) | `kornia_ca` (PID 1590981) | `audio_cap` (PID 1590930, `pcmC1D0c`) — **`audio_pla` NOT open** | `light_sleep` |
| Step 3 — LightSleep (immediately post-release) | **empty (`[]`)** | **empty (`[]`)** (`all=[]`, `rover=[]`) | `light_sleep` |

### 4.2 `ffprobe` Output for Recorded LightSleep MP4

Artifact: `scheduled/lightsleep-e2e/a7e291c3-18e1-4a27-b36c-69533cee6861.mp4` (`recording_id=a7e291c3-18e1-4a27-b36c-69533cee6861`, `occurrence_id=467f99fb-6613-5811-a0e4-49fa14c2efbe`, `group_id=c0d9518e-c401-54c5-a34e-a2f68f77349d`)

```json
{
  "streams": [
    {
      "codec_name": "h264",
      "codec_type": "video",
      "width": 640,
      "height": 480
    },
    {
      "codec_name": "aac",
      "codec_type": "audio",
      "sample_rate": "16000",
      "channels": 1
    }
  ],
  "format": {
    "format_name": "mov,mp4,m4a,3gp,3g2,mj2",
    "duration": "55.433333",
    "size": "1231718"
  }
}
```

### 4.3 `dora list` Snapshots

- **In `LightSleep` (Step 2):** `rover-kiwi` `Running` (`11` nodes, uuid `01a2642c-8cb0-7a88-9390-5358284e161b`), `orchestra` `Running` (`6` nodes).
- **In `Standby` (Step 5):** Only `orchestra` `Running` (`6` nodes, uuid `01a2642c-308e-7afa-835c-75a0c3e6d9f2`); `rover-kiwi` cleanly stopped.
- **After `Standby → Wake` (Step 5):** Both `orchestra` (`6` nodes) and freshly spawned `rover-kiwi` (`11` nodes, uuid `01a26439-355e-750f-8201-09e134b6afca`) `Running`.

### 4.4 Node Log Excerpts (Live Run)

#### `gst-camera` (`kornia_capture`)
```text
2026-12-11T08:26:37.590402Z  INFO Entering light sleep power mode recording_wake=false
2026-12-11T08:26:37.623864Z  INFO Camera closed for light sleep
2026-12-11T08:28:00.293644Z  INFO Camera control from web: Start (recording_wake=Some(true))
2026-12-11T08:28:00.710579Z  INFO Camera restarted
2026-12-11T08:29:07.904610Z  INFO Camera control from web: Start (recording_wake=Some(false))
2026-12-11T08:29:07.955839Z  INFO Camera stopped action=Some(Start) light_sleep=true recording_wake=false
2026-12-11T08:29:09.017098Z  INFO Resuming active power mode desired_camera_open=true
2026-12-11T08:29:09.017199Z  INFO Respawned lazy VisionWorker after light sleep
2026-12-11T08:29:09.019447Z  INFO Camera restarted
```

#### `audio-capture`
```text
2026-12-11T08:26:37.591092Z  INFO Entering light sleep; stopping audio capture stream
2026-12-11T08:26:37.591279Z  INFO Audio capture stream stopped for light sleep
2026-12-11T08:26:37.882135Z  INFO Audio control received: Stop (recording_wake=None)
2026-12-11T08:28:00.287387Z  INFO Audio control received: Start (recording_wake=Some(true))
2026-12-11T08:28:00.288991Z  INFO Starting audio stream power_light_sleep=true recording_wake=true
2026-12-11T08:28:03.144568Z  INFO Audio stream started
2026-12-11T08:29:07.904711Z  INFO Audio control received: Stop (recording_wake=Some(false))
2026-12-11T08:29:07.904730Z  INFO Stopping audio stream power_light_sleep=true recording_wake=false
2026-12-11T08:29:07.904946Z  INFO Audio stream stopped
```

#### `edge-voice` & `audio-playback` (stayed unloaded/closed during scheduled recording)
```text
# edge-voice
2026-12-11T08:26:37.593185Z  INFO edge_voice entering light sleep; unloading TTS worker
2026-12-11T08:29:09.020993Z  INFO edge_voice resuming active mode; respawning TTS worker
2026-12-11T08:29:10.128711Z  INFO edge_voice worker loaded Supertonic model sample_rate=44100 speakers=10

# audio-playback
2026-12-11T08:26:37.593189Z  INFO entering light sleep; closed audio output device
2026-12-11T08:29:09.044357Z  INFO audio playback resumed sample_rate=44100 channels=2 sample_format=F32 volume=1.0
```

#### `recording-scheduler` (LightSleep success + Standby rejection)
```text
# Step 3: LightSleep scheduled recording succeeded
2026-12-11T08:28:00.237576Z  INFO scheduled recording start intent emitted event="recording_scheduler_due" occurrence_id=467f99fb-6613-5811-a0e4-49fa14c2efbe group_id=c0d9518e-c401-54c5-a34e-a2f68f77349d
2026-12-11T08:28:00.421011Z  INFO recording coordinator feedback received event="recording_scheduler_feedback" accepted=true applied=true retryable=false
2026-12-11T08:29:00.304345Z  INFO scheduled recording stop intent emitted event="recording_scheduler_stop" occurrence_id=467f99fb-6613-5811-a0e4-49fa14c2efbe group_id=c0d9518e-c401-54c5-a34e-a2f68f77349d
2026-12-11T08:29:07.904844Z  INFO recording coordinator feedback received event="recording_scheduler_feedback" accepted=true applied=true retryable=false

# Step 5: Standby scheduled recording rejected cleanly
2026-12-11T08:30:00.125943Z  INFO scheduled recording start intent emitted event="recording_scheduler_due" occurrence_id=94272cfa-0fd5-5a38-a99d-8ccbc9ae5236 group_id=a19ef3f8-a39f-5ab1-bb2f-d32423f6d8b4
2026-12-11T08:30:00.127985Z  INFO recording coordinator feedback received event="recording_scheduler_feedback" accepted=false applied=false retryable=false
2026-12-11T08:30:00.128925Z  WARN scheduled recording transition failed event="recording_scheduler_transition_failed" intent_id=3e8b1caf-077c-5401-a0c8-8f3877193b04 occurrence_id=94272cfa-0fd5-5a38-a99d-8ccbc9ae5236 group_id=Some("a19ef3f8-a39f-5ab1-bb2f-d32423f6d8b4") reason_code=Some(Unavailable)
```

---

## 5. Deferred S3 Bug Found & Fixed During E2E

During the initial live E2E pass, clicking **Rover audio Stop** while in `LightSleep` triggered `Rejected audio_control: rover_in_light_sleep` and displayed `Audio release unconfirmed` because `common/web_bridge/src/main.rs` rejected all `audio_control` / `camera_control` / `stream_control` socket events in `LightSleep`/`Standby` before checking whether the action was a demand-release (`Stop`/`Pause`).

Updating `web_bridge` to allow `Stop`/`Pause` demand-release commands through while continuing to reject `Start`/`Resume` (and malformed payloads) resolved the issue: in the final E2E run, `Rover audio Stop` confirmed immediately with `0` `commandRejections`, `0` `power-alert`, and `0` `audio-release-unconfirmed` banners, and `audio-capture` logged `Audio control received: Stop (recording_wake=None)`.

---

## 6. Clean Teardown Verification

- Stopped Orchestra `power_service`, Rover `power_service`, Dora coordinator/daemons (`DORA_COORDINATOR_PORT=6013`), Vite dev server (`:25010`), and `robo-mongodb` container.
- Confirmed `glean-hub-app` (`:3001`) and `glean-hub-server` (`:3000`) remained running and untouched.
- Removed temporary workspace symlink (`models/.cache`) and scratch files under `/tmp/robo-*` and `/home/loidinh/.cache/robo-e2e-recordings-261211`.
- Confirmed read-only UI checkout `/home/loidinh/WS/glean-hub/embed-app/robo-control-app` remained unmodified.

## 7. Unresolved Questions

None.
