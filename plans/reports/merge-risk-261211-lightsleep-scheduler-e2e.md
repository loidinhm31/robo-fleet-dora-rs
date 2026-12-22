# Merge Risk Report — LightSleep Scheduler Media-Wake & Live Browser E2E

- **Date:** 2026-12-11
- **Scope:** Working tree diff from merge base `fd3285b8556cd09fe917100fb15e7903ec06eb9f` (`feat/standby-power-service`) to `HEAD` `f2aee292467c7a15c212b2fa3b2ffc4628a23906` (`standby-lightsleep-scheduler-e2e`)
- **Alignment Context:** `plans/261209-0327-standby-power-service/phase-06-docs-and-runtime-acceptance.md` + owner-approved LightSleep recording scheduler & live browser E2E brief (Item `#14`)
- **Mode:** `--assess-only`

## Visual Summary

```mermaid
flowchart LR
    RS["recording_scheduler<br/>(Acquire / Release)"] --> WB["web_bridge<br/>MediaDemandRegistry<br/>(light_sleep_recording_wake)"]
    UI["robo-control-app<br/>Stop/Pause release"] --> WB
    WB -->|TargetedMediaControl| ZB["orchestra/zenoh_bridge<br/>(forward wake flag)"]
    ZB -->|CameraControl| KC["kornia_capture<br/>PowerModeGate<br/>(/dev/video0 only; VisionWorker off)"]
    ZB -->|AudioControl| AC["audio_capture<br/>(/dev/snd/* capture only)"]
```

## Merge Risk Card

**Merge risk: low**

**Alignment:** good ✅
- Directly implements recording-only media wake in `LightSleep` across wire types, `web_bridge`, `orchestra/zenoh_bridge`, `kornia_capture`, and `audio_capture` per Item `#14` and `plans/261209-0327-standby-power-service/phase-06-docs-and-runtime-acceptance.md`.
- Resolves Deferred S3 stop-in-sleep rejection discovered during live browser acceptance (`common/web_bridge/src/main.rs:5549-5568`), keeping all `Start`/`Resume`/malformed media commands blocked in `LightSleep`/`Standby`.

**Impact:** medium 👀
- Spans 12 Rust source/test files across 6 crates (`robo_rover_lib`, `orchestra/command_parser`, `orchestra/zenoh_bridge`, `common/web_bridge`, `rover-kiwi/kornia_capture`, `rover-kiwi/audio_capture`) touching live camera/ALSA capture gating and media power-mode command gating.
- Wire additions are strictly backwards-compatible optional fields (`#[serde(default, skip_serializing_if = "Option::is_none")]` at `robo_rover_lib/src/types/recording_types.rs:173`, `robo_rover_lib/src/types/video_types.rs:434`, `robo_rover_lib/src/types/video_types.rs:450`); no auth, secret, DB schema, or dependency changes.

**Verification:** good ✅
- Full workspace Rust gate passed with exit code `0`: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings` (0 diagnostics), `cargo test --workspace` (633 passed, 0 failed), `cargo build --release --workspace`.
- Live real-browser Playwright E2E passed all 5 scenarios (`plans/reports/e2e-261211-lightsleep-scheduler-browser.md`), with 7 screenshots (`plans/reports/e2e-261211-assets/01-active-video-audio.png` through `07-wake-from-standby-se8.png`), `ffprobe` H.264/AAC MP4 validation, and `lsof /dev/video0` & `lsof /dev/snd/*` empty proof before and immediately after scheduled recording release.

**Rollback cost:** low ✅
- Fully reversible two-way door via single-commit revert (`f2aee29`); no database migrations, no persisted state format changes, and wire fields default cleanly to `None`.

**Error detection:** good ✅
- Structured `tracing` diagnostics emit on every `recording_wake` acquire/release, `LightSleep` camera/mic open/close, and `EBUSY` retry/backoff (`rover-kiwi/kornia_capture/src/main.rs`, `rover-kiwi/audio_capture/src/main.rs`).
- Blocked commands emit `command_rejected` socket events and rejected standby schedules emit terminal `recording_scheduler_transition_failed` (`reason_code=Unavailable`) verified in live run logs.

## Evidence Table

| Check / Artifact | Scope | Result | Reference |
|---|---|---|---|
| Wire contract backwards compatibility | `TargetedMediaControl`, `CameraControl`, `AudioControl` | PASS | `robo_rover_lib/src/types/recording_types.rs:173`, `robo_rover_lib/src/types/video_types.rs:434,450`, `robo_rover_lib/src/types/recording_types_tests.rs` |
| Zenoh forwarding | `TargetedMediaControl` → `CameraControl` / `AudioControl` | PASS | `orchestra/zenoh_bridge/src/main.rs:1074,1103,1529` |
| Recording demand & Deferred S3 power gate | `MediaDemandRegistry`, `web_bridge`, `cycle_clip` | PASS | `common/web_bridge/src/media-demand-registry.rs:39,256,267,300,334`, `common/web_bridge/src/main.rs:5549-5568,6034` |
| Capture node LightSleep wake/release | `kornia_capture`, `audio_capture` | PASS | `rover-kiwi/kornia_capture/src/power_mode.rs:38-82`, `rover-kiwi/audio_capture/src/main.rs:538,694-698` |
| Rust workspace gate | `fmt`, `clippy -D warnings`, `test`, `build --release` | PASS (`exit 0`, 633/633 tests) | Workspace verification run on commit `f2aee29` |
| Live Browser E2E (5 scenarios) | Real Playwright Chromium + live `robo-control-app` + live stack | PASS (5/5, 0 errors) | `plans/reports/e2e-261211-lightsleep-scheduler-browser.md`, `plans/reports/e2e-261211-assets/*.png` |

## Unresolved Questions

- Independent `evc-code-reviewer` review on `fd3285b..HEAD` is running concurrently (`run_1e2808a409cf` / `task_fee2d0777122` / `ctx_bbd73e15098a`); any blocking findings will be addressed before the Coordinator review gate.
