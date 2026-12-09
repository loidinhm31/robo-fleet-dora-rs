# Code Review: Phase 06 Cycle 3 (Final) — `feat/standby-prereq-fixes`

- **Plan**: `plans/261209-0239-standby-prereq-fixes/phase-06-docs-and-verification.md`
- **Scope**: `git diff 758169f..HEAD` (`93bf6cd`, `0ca9625`, `9efb730`, `3925c7f`)
- **Date**: 2026-12-09
- **Mode**: Read-only review
- **Score**: **8/10** (9/10 after 1-line clippy fix in `robo_rover_lib`)

## Overall Assessment

- **`3925c7f` (override switch-back)**: Sound, minimal, idiomatic. All 6 correctness invariants hold: no permanent stream loss, strict 10s rate limit, honors `stream_wanted` / `AudioAction::Stop`, preserves backoff state without double-counting, flushes/reinitializes `PreflightSignalProbe`, zero per-tick log noise. Matches live F2 run evidence.
- **Style commits (`93bf6cd`, `0ca9625`, `9efb730`)**: 100% behavior-neutral. Moved `#[cfg(test)] mod tests` blocks in `common/web_bridge/src/main.rs` and `recording-socket.rs` verified byte-for-byte identical.
- **Gate blocker**: `93bf6cd` ("fix existing clippy warnings" in `robo-rover-lib`) missed one test-only warning (`robo_rover_lib/src/types/tts_types/tests.rs:69-70`), causing `cargo clippy ... -p robo_rover_lib --all-targets -- -D warnings` to exit 101.

## Critical Issues

None (no correctness, safety, concurrency, or security regressions in `758169f..HEAD`).

## Warnings

1. **`robo_rover_lib/src/types/tts_types/tests.rs:69-70` (Clippy gate failure — exit 101)**
   - `93bf6cd` fixed lib clippy warnings in `robo_rover_lib` but missed `clippy::field_reassign_with_default` in `lib test`:
     ```rust
     let mut config = TtsRuntimeConfig::default();
     config.speed = f32::NAN;
     ```
   - Fails `cargo clippy -p rover_controller -p audio_capture -p web_bridge -p robo_rover_lib --all-targets -- -D warnings`.
   - Fix: `let config = TtsRuntimeConfig { speed: f32::NAN, ..Default::default() };`.

2. **`rover-kiwi/audio_capture/src/main.rs:174-191` & `777-799` (Fallback dropped before override open succeeds)**
   - On switch trigger, working fallback `_stream` is dropped (`main.rs:176`) before `try_open_input_stream` opens the override (necessary due to single ringbuf `producer` + ALSA contention).
   - Transient USB plug-in race (device enumerated before PCM ready): produces `>= 1s` capture gap before `main.rs:204` retries via `RebuildBackoff` (recovers cleanly, never permanently stranded).
   - Persistent unopenable override (e.g., `EBUSY` or incompatible capture config while device stays listed): `try_open_input_stream` matches `AUDIO_DEVICE` by name (`main.rs:777-781`) and returns `Err` without falling back, leaving `stream_opt = None` (retrying every 30s) until override opens or disappears. Consistent with pre-existing startup/post-fault `AUDIO_DEVICE` policy; acceptable if intentional, worth noting.

3. **`common/web_bridge/Cargo.toml:28` (Pre-existing manifest warning)**
   - `cargo clippy` emits non-fatal manifest warning: `unused dependency 'image'`. Pre-existing, outside `758169f..HEAD` scope.

## Suggestions

1. **`rover-kiwi/audio_capture/src/main.rs:1325-1416` (Test assertions for `override_recheck` lifecycle)**
   - `unavailable_logs_report_actual_scheduled_delay_across_all_paths` passes `&mut *_recheck` to `open_input_stream_with` / `apply_audio_stream_action_with` but does not assert `override_recheck` is cancelled on `Err` or `AudioAction::Stop` (e.g., pre-arm `on_stream_opened(t, true)` before triggering `Err`/`Stop` and assert `!recheck.is_due(...)`).

2. **`rover-kiwi/audio_capture/src/main.rs:521-699` (Argument count growth)**
   - `open_input_stream_with_backoff`, `open_input_stream_with`, `apply_audio_stream_action`, `apply_audio_stream_action_with` now carry 12–13 parameters behind 4 `#[allow(clippy::too_many_arguments)]`. Defer to a later cleanup: group stream lifecycle state into a small internal struct.

3. **`rover-kiwi/audio_capture/src/main.rs:135,177` (Timestamp drift across slow ALSA I/O)**
   - `now` captured at tick entry (`main.rs:135`) before `list_input_device_names()` and `try_open_input_stream()` is reused for `on_stream_opened(now, ...)` / `on_rebuild_failure(now)`. Negligible under normal ms-scale ALSA calls; only matters if ALSA stalls for seconds.

4. **`rover-kiwi/audio_capture/src/main.rs:155-168` (Minor API redundancy)**
   - `should_switch_to_override` takes `Option<&str>`, while the sole non-test caller (`main.rs:164`) always passes `Some(target)` after unwrapping `active.override_miss`. Acceptable for pure unit-testability.

## Priority (1) Verification Matrix (`3925c7f`)

| Invariant | Verdict | Evidence |
| --- | --- | --- |
| Cannot leave node permanently without stream | PASS (with Warning #2) | Failed switch calls `rebuild_backoff.on_rebuild_failure(now)` (`main.rs:590`) -> `main.rs:204` retries at 1/2/4/8/16/30s while `stream_wanted == true`. |
| Cannot thrash faster than 10s | PASS | `OverrideRecheck::RECHECK_INTERVAL = 10s` (`stream_recovery.rs:120`); `should_switch_to_override` checks `is_due` before enumerating and calls `mark_checked(now)` before returning (`stream_recovery.rs:164-169`); fallback reopen resets to `now + 10s` (`main.rs:583`). |
| Cannot bypass `stream_wanted` / `AudioAction::Stop` | PASS | `AudioAction::Stop` (`main.rs:684-697`) sets `stream_wanted = false`, cancels `rebuild_backoff` & `override_recheck`, drops stream; `should_switch_to_override` also gates on `stream_wanted` (`stream_recovery.rs:161`). |
| Cannot double-count / lose backoff state | PASS | `RECHECK_INTERVAL` (10s) > `HEALTHY_RESET_DURATION` (5s), so `observe_healthy` (`main.rs:154`) resets backoff before switch; switch `Err` sets `next_attempt = now + >=1s` so `main.rs:204` is `false` same tick; switch `Ok` arms fresh `healthy_since`. |
| Cannot leak preflight probe state | PASS | `main.rs:175` flushes pending probe (`capture_preflight_partial`) before dropping fallback; `main.rs:584-585` allocates fresh `PreflightSignalProbe` on `Ok(active)`. |
| Zero per-tick log noise | PASS | `override_miss == None` skips block; fallback skips 199/200 ticks via `is_due`; absent recheck at 10s logs nothing; logs only on actual switch attempt. |

## Priority (2) Style Commit Audit (`93bf6cd`, `0ca9625`, `9efb730`)

- **`93bf6cd`**: `Default` impls delegating to `Self::new()` (`arm_telemetry.rs`, `types/mod.rs`, `rover_types.rs`), `!is_multiple_of` guarded by `channels == 0` check (`audio_types.rs:90-93`), `.first()` (`types/mod.rs:104`), `Matrix4 *=` right-multiplication (`kinematics.rs:38,120`), dropped `.clone()` on `Copy` `Matrix3` (`mecanum_kinematics.rs:146`), `#[allow(clippy::result_unit_err)]` (`metric_window.rs:121`). **Behavior-neutral.**
- **`0ca9625`**: `input_rate > output_rate && input_rate.is_multiple_of(output_rate)` (`audio_capture/src/main.rs:1045`). **Behavior-neutral.**
- **`9efb730`**: removed redundant `as u64` (`audio_counters.rs:279`), unused `use uuid` (`web_bridge/src/main.rs:28`), trailing `return;` at end of closure (`main.rs:1686`), `vec![..]` -> `[..]` (`main.rs:1821`), `.map(...)` refactors (`main.rs:4591,4684`), `type LimiterMap` alias (`security.rs:20`), `as_chunks::<4>().0.iter()` equivalent to `chunks_exact(4)` (`walkie-audio-protocol.rs:110-115`), moved `#[cfg(test)] mod tests` to EOF with zero internal diff (`main.rs`, `recording-socket.rs`). **Behavior-neutral.** (Note: `is_multiple_of` requires Rust >= 1.87, `as_chunks` >= 1.88; host uses Rust 1.100.0, no workspace MSRV pinned.)

## Reviewed Files (14 in `758169f..HEAD` + supporting context)

- `rover-kiwi/audio_capture/src/main.rs`
- `rover-kiwi/audio_capture/src/stream_recovery.rs`
- `robo_rover_lib/src/types/arm_telemetry.rs`
- `robo_rover_lib/src/types/audio_types.rs`
- `robo_rover_lib/src/types/mod.rs`
- `robo_rover_lib/src/types/rover_types.rs`
- `robo_rover_lib/src/utils/kinematics.rs`
- `robo_rover_lib/src/utils/mecanum_kinematics.rs`
- `robo_rover_lib/src/utils/metric_window.rs`
- `common/web_bridge/src/audio_counters.rs`
- `common/web_bridge/src/main.rs`
- `common/web_bridge/src/recording-socket.rs`
- `common/web_bridge/src/security.rs`
- `common/web_bridge/src/walkie-audio-protocol.rs`
- Context inspected: `robo_rover_lib/src/types/tts_types/tests.rs`, `robo_rover_lib/src/utils/device_detection.rs`, `rover-kiwi/audio_capture/src/signal_metrics.rs`, `plans/261209-0239-standby-prereq-fixes/phase-06-docs-and-verification.md`, `plans/261209-0239-standby-prereq-fixes/phase-02-audio-capture-recovery.md`, `plans/reports/evc-tester-261209-phase06-static-and-binaries.md`

## Validation Commands & Exit Codes

| Command | Exit | Result |
| --- | --- | --- |
| `cargo test -p audio_capture` | `0` | 28 passed, 0 failed (`stream_recovery::tests`: 9/9 incl. 3 new override tests). |
| `cargo clippy -p rover_controller -p audio_capture -p web_bridge -p robo_rover_lib --all-targets -- -D warnings` | `101` | `audio_capture` clean; failed in `robo_rover_lib` (`lib test`) at `robo_rover_lib/src/types/tts_types/tests.rs:70:5` (`clippy::field_reassign_with_default`); non-fatal manifest warning `unused dependency 'image'` in `common/web_bridge/Cargo.toml:28`. |
| `cargo fmt --all -- --check` | `0` | Clean (no diff). |

## Unresolved Questions

1. Should `robo_rover_lib/src/types/tts_types/tests.rs:69-70` be fixed in a tiny follow-up commit so `cargo clippy ... -p robo_rover_lib --all-targets -- -D warnings` exits 0?
2. Is silent-mode backoff (rather than reverting to fallback) the desired policy if a reappeared `AUDIO_DEVICE` device is listed by ALSA but persistently fails to open (e.g., `EBUSY` or unsupported format)?
3. `plans/261209-0239-standby-prereq-fixes/phase-06-docs-and-verification.md:152` (`runtime-acceptance-verification`) remains `[ ]`; coordinator should mark complete once final review/clippy fix closes.
