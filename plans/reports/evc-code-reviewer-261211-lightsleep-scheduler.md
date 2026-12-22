# Code Review Report: LightSleep Recording-Only Media Wake & Browser E2E

## Code Review Summary

### Scope
- **Git range reviewed:** `fd3285b..HEAD` (commit `f2aee29` on branch `standby-lightsleep-scheduler-e2e`)
- **Files reviewed (12 Rust files + 1 report + 7 screenshots, +1392/-190 LOC non-binary):**
  - Wire contracts & Orchestra: `robo_rover_lib/src/types/recording_types.rs`, `robo_rover_lib/src/types/video_types.rs`, `robo_rover_lib/src/types/recording_types_tests.rs`, `orchestra/command_parser/src/main.rs`, `orchestra/zenoh_bridge/src/main.rs`
  - Media demand & power gating: `common/web_bridge/src/media-demand-registry.rs`, `common/web_bridge/src/cycle_clip.rs`, `common/web_bridge/src/main.rs` (plus read-only context in `common/web_bridge/src/power_client.rs`, `recording-processor-loops.rs`, `recording-socket.rs`)
  - Rover capture nodes: `rover-kiwi/kornia_capture/src/power_mode.rs`, `rover-kiwi/kornia_capture/src/main.rs`, `rover-kiwi/kornia_capture/src/power_mode_runtime_tests.rs`, `rover-kiwi/audio_capture/src/main.rs` (plus read-only routing/isolation checks in `rover-kiwi/zenoh_bridge/src/main.rs`, `rover-kiwi/rover-kiwi-dataflow.yml`)
  - E2E evidence: `plans/reports/e2e-261211-lightsleep-scheduler-browser.md` and `plans/reports/e2e-261211-assets/01..07-*.png`
- **Review focus:** Part 1 recording-only media wake during `LightSleep` + Deferred S3 stop/pause bypass; Part 2 E2E evidence alignment.
- **Updated plans:** None (read-only code review; plan file untouched per assignment constraints).

### Overall Assessment
- **Overall Quality Score:** **9.0/10**
- **Approval Verdict:** **APPROVED WITH SUGGESTIONS**
- **Summary:** Clean, minimal, backwards-compatible implementation of recording-only media wake in `LightSleep` and Deferred S3 demand-release bypass. Wire contracts preserve serde compatibility; `MediaDemandRegistry` isolates recording consumers (`scheduled:`, `recording:`, `cycle_clip:`) from browser viewers cleanly; `kornia_capture` and `audio_capture` keep `VisionWorker`, `edge-voice`, and `audio-playback` unloaded/closed during `LightSleep` recordings and close hardware immediately upon release while preserving browser intent for `Wake`. No Critical or High defects found; 2 Medium contract/resilience improvements and 4 Low polish/evidence notes below.

---

### Critical Issues
None (0).

---

### High Priority Findings
None (0).

---

### Medium Priority Improvements

1. **Wire contract vs. Orchestra Zenoh bridge mismatch on wake-only `TargetedMediaControl`**
   - **Location:** `robo_rover_lib/src/types/recording_types.rs:199-205`, `robo_rover_lib/src/types/recording_types_tests.rs:88-100`, `orchestra/zenoh_bridge/src/main.rs:1061-1108`
   - **Finding:** `TargetedMediaControl::validate()` explicitly accepts a wake-only message (`camera_enabled: None, jpeg_enabled: None, microphone_enabled: None, light_sleep_recording_wake: Some(bool)`), and both rover capture nodes handle `action: None` + `recording_wake: Some(...)` (`rover-kiwi/kornia_capture/src/main.rs:427-445`, `rover-kiwi/audio_capture/src/main.rs:569-576`). However, `orchestra/zenoh_bridge/src/main.rs:1066-1106` (`targeted_media_payloads`) emits `CameraControl` only inside `if let Some(enabled) = control.camera_enabled` and `AudioControl` only inside `if let Some(enabled) = control.microphone_enabled`.
   - **Impact:** Any valid wake-only `TargetedMediaControl` (or partial recording control omitting camera or mic) is silently dropped by `orchestra/zenoh_bridge` (returning `Ok(vec![])`). No current runtime bug because `web_bridge` recording paths (`common/web_bridge/src/main.rs:5038-5042`, `cycle_clip.rs:947-951`, `media-demand-registry.rs:280-287,314-321,344-351`) always populate all 3 resource booleans, but the validated wire contract and bridge disagree.
   - **Fix:** Either tighten `TargetedMediaControl::validate()` to require at least one resource field (since downstream `CameraControl`/`AudioControl` require a concrete `CameraAction`/`AudioAction`), or log a warning / document the bridge requirement and assert in `orchestra/zenoh_bridge` tests.

2. **Stale rover `recording_wake` not self-healed on `LightSleep` entry when `web_bridge` has zero recording demand**
   - **Location:** `common/web_bridge/src/main.rs:6025-6043`, `rover-kiwi/kornia_capture/src/main.rs:736-748`, `rover-kiwi/audio_capture/src/main.rs:732-742`
   - **Finding:** Rover capture nodes intentionally preserve `recording_wake` on `NodePowerMode::Light` so `SetLightSleep` mid-recording does not interrupt active capture. `handle_power_transition` (`common/web_bridge/src/main.rs:6025-6043`) replays `snapshot_entity_controls` on `PowerMode::LightSleep` only when `registry.has_recording_demand(entity_id)` is `true`, emitting nothing when `false`.
   - **Impact:** If `web_bridge` crashes (`SIGKILL`, skipping `Event::Stop` `shutdown_controls()`) or a transient Zenoh reconnect drops a `recording_wake: Some(false)` release while a recording was active, rover nodes retain `recording_wake = true` in memory; later `SetLightSleep` transitions will fail to close `/dev/video0` and `/dev/snd/*` until another recording completes or the rover restarts.
   - **Fix:** In `handle_power_transition` when `mode == PowerMode::LightSleep` and `!registry.has_recording_demand(entity_id)`, emit a defensive `TargetedMediaControl` carrying current effective `camera_enabled`/`jpeg_enabled`/`microphone_enabled` states with `light_sleep_recording_wake: Some(false)` to reconcile rover state against authoritative registry demand.

---

### Low Priority Suggestions

1. **Fatal `close_device()?` and unreset `last_capture` on light-sleep release in `kornia_capture`**
   - **Location:** `rover-kiwi/kornia_capture/src/main.rs:678-696` (compare `enter_light_sleep` at `736-748`)
   - **Finding:** `enter_light_sleep` logs a warning on `cam.close_device()` error (keeping node alive) and clears `*last_capture = None`. `handle_camera_control_with` propagates `cam.close_device()?` (exiting `main()` via `?` at `main.rs:341,444`) despite open errors at `main.rs:698-707` explicitly keeping the node alive, and leaves `last_capture` set, causing a one-off multi-minute `capture_interval_metrics` spike on next capture resume (`main.rs:155-161`).
   - **Fix:** Log-and-continue on `cam.close_device()` error in `handle_camera_control_with` and pass `last_capture: &mut Option<Instant>` to clear it whenever the camera closes.

2. **`stream_control_requires_active_power` permits `command: "start" | "resume"` when `video_enabled == Some(false)`**
   - **Location:** `common/web_bridge/src/main.rs:5563-5571`, `645-662`, `8852-8894`
   - **Finding:** `stream_control_requires_active_power` returns `false` for `{ command: "start" | "resume", video_enabled: Some(false), audio_enabled: Some(false) | None }`. `apply_stream_control` treats `video_enabled == false` as a release (so hardware cannot start), but it still updates `client.target_fps` (`main.rs:660-662`) during `LightSleep`/`Standby` rather than rejecting the `"start"`/`"resume"` verb. Unit tests at `main.rs:8852-8894` also omit `"pause"` and `"resume"` cases.
   - **Fix:** Restrict the bypass to `matches!(cmd.command.as_str(), "stop" | "pause") && cmd.audio_enabled != Some(true)` (unless clients intentionally emit `command: "start"` + `video_enabled: false` to stop), and add `"pause"`, `"resume"`, and `video_enabled: None` assertions to the test.

3. **Malformed media socket payloads silently dropped before `check_socket_command_allowed`**
   - **Location:** `common/web_bridge/src/main.rs:2031-2050`, `2071-2089`, `2110-2129`
   - **Finding:** Moving `check_socket_command_allowed` inside `if let Ok(web_cmd) = serde_json::from_value::<...>(data)` keeps malformed JSON payloads strictly blocked from mutating state or reaching hardware (matching Active-mode behavior), whereas previously they emitted `command_rejected` in sleep. Valid JSON with unknown `command` strings still emits `command_rejected`.
   - **Fix:** Optional: add an `else` branch with `log_validation_error` (matching `recording_session_command` at `main.rs:1590`) for observability.

4. **Minor E2E report evidence wording vs. screenshots**
   - **Location:** `plans/reports/e2e-261211-lightsleep-scheduler-browser.md:41, 53`, `plans/reports/e2e-261211-assets/03-lightsleep-recording-active.png`, `04-lightsleep-recording-completed.png`
   - **Finding:** Line 41 cites `fresh DB robo_e2e_261211_r2`, while screenshots `03` and `04` display 3 earlier jobs (`LightSleep Proof 15:17`, `15:20`, `15:23`) in `scheduled_jobs` and are scrolled to the top so the `LightSleep Proof 15:28` card is below the fold. The actual `15:28` recording (`a7e291c3-18e1-4a27-b36c-69533cee6861.mp4`, `00:57`, `1,231,718 B`) is independently corroborated by `06-standby-clip-library.png`, `ffprobe` JSON, `lsof` tables, and timestamped node logs (`08:28:00`–`08:29:07Z`).
   - **Fix:** Clarify line 41 (DB contained prior iterative pass schedules) or note `06-standby-clip-library.png` + node logs as the primary `15:28` completion proof.

---

### Positive Observations
- **Wire backwards-compatibility:** `Option<bool>` with `#[serde(default, skip_serializing_if = "Option::is_none")]` on `TargetedMediaControl`, `CameraControl`, and `AudioControl` (`robo_rover_lib/src/types/recording_types.rs:172-173`, `video_types.rs:433-434,449-450`) preserves legacy JSON payloads cleanly; `rover-kiwi/zenoh_bridge/src/main.rs:600-610` passes raw payloads through without stripping fields.
- **Clean consumer coexistence & lifecycle coverage:** `MediaDemandRegistry` (`common/web_bridge/src/media-demand-registry.rs:256-386`) handles overlapping recording consumers without flapping wake, preserves browser `Camera`/`Jpeg`/`Microphone` intent across recording release, and clears `light_sleep_recording_wake: Some(false)` across manual/scheduled/cycle-clip releases, queue rollbacks (`recording-processor-loops.rs:96`), timeouts (`main.rs:3007`), rejections (`main.rs:4202`), and `Event::Stop` (`main.rs:4697-4715`).
- **Strict node isolation & EBUSY resilience:** `edge-voice` and `audio-playback` have no media-control inputs (`rover-kiwi/rover-kiwi-dataflow.yml:47-107`). Both `kornia_capture` (`main.rs:697-709`, `power_mode.rs:64-83`) and `audio_capture` (`main.rs:150-245,694-710,848-896`) isolate recording wake cleanly, retry transient EBUSY/stream faults on tick while awake, and cancel backoff immediately on release.
- **Strong unit + live E2E verification:** Focused unit tests cover wire serde, Zenoh forwarding, registry overlap/shutdown, `web_bridge` scheduled LightSleep + mid-recording LightSleep + Deferred S3 gates, `kornia_capture` EBUSY retry & mid-recording sleep, and `audio_capture` wake/release. Live browser E2E screenshots (`01`, `02`, `05`, `06`, `07`), `lsof`, `ffprobe`, and node logs align directly with the code.

---

### Recommended Actions
1. Align `TargetedMediaControl::validate()` and `orchestra/zenoh_bridge::targeted_media_payloads()` on wake-only payloads (Medium #1).
2. Add defensive `light_sleep_recording_wake: Some(false)` emission in `handle_power_transition(LightSleep)` when `!has_recording_demand(entity_id)` to self-heal stale rover wake state after crashes/reconnects (Medium #2).
3. Make `cam.close_device()` non-fatal and reset `last_capture` in `kornia_capture::handle_camera_control_with` (Low #1); tighten/test `stream_control_requires_active_power` for `"pause"`/`"resume"` (Low #2).

---

### Metrics
- **Prior Rust Workspace Gate (reported on `f2aee29`):** `cargo fmt --all -- --check` PASS, `cargo clippy --workspace --all-targets -- -D warnings` PASS (0 diagnostics), `cargo test --workspace` PASS (633 passed, 0 failed), `cargo build --release --workspace` PASS.
- **Findings Count:** Critical: 0 | High: 0 | Medium: 2 | Low: 4
- **Secrets / Forbidden Files Check:** 0 secrets exposed; `.env` and `models/scripts/setup-models.sh` untouched and unread.

---

### Unresolved Questions
1. Do any external UI clients intentionally emit `stream_control` with `{ command: "start", video_enabled: false }` as a demand-release signal, or can `stream_control_requires_active_power` restrict sleep bypass strictly to `"stop" | "pause"`?
