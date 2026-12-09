# Phase 02: Audio Capture Recovery (F2)

## Context Links

- Overview: [plan.md](./plan.md)
- Brainstorm report: `plans/reports/brainstorm-261207-2334-deep-sleep-power-mode.md` (§12.2, §13 F6)
- Source evidence:
  - `rover-kiwi/audio_capture/src/main.rs` (lines 82–100 startup open, lines 120–223 `tick` handler, lines 224–293 `audio_control`/`targeted_media_control`, lines 406–460 `apply_audio_stream_action`, lines 493–679 `try_open_input_stream`/`build_input_stream_for_format` error callback at line 676, lines 853–989 existing tests)
  - `rover-kiwi/audio_capture/src/capture_gate.rs` (existing sibling pure state module)
  - `rover-kiwi/rover-kiwi-dataflow.yml` (lines 7–9: `tick: dora/timer/millis/50`)

## Overview

- **Priority**: P1 (Prevents 14–18M log lines / 30s disk-fill and tight ALSA POLLERR CPU spin)
- **Status**: Done — 2026-12-09
- **Effort**: 2h
- **Goal**: Bound CPAL ALSA error spins to `<= 50 ms`, rate-limit error logging to first error + at most one summary per 5 s, drop and rebuild the stream with exponential backoff (`1, 2, 4, 8, 16, 30 s`), respect `AudioAction::Start`/`Stop` user intent, and keep the node alive if the microphone disappears.

## Completion notes

- Implemented and unit/fixture tested. Live mic fault injection was deferred by the user and is NOT verified.

## Key Insights

- `cpal 0.15.3` ALSA capture worker executes `continue` with no sleep on `POLLERR`; the ONLY way to stop the spin is dropping the `cpal::Stream`.
- `audio-capture` already receives a `50 ms` `tick` input (`dora/timer/millis/50`) in both `rover-kiwi-dataflow.yml` and `rover-kiwi-direct-dataflow.yml`.
- Creating a fresh per-stream `(Arc<AtomicBool>, Arc<AtomicU64>)` fault signal inside each `ActiveStream` prevents a late callback from a dropped stream from poisoning a newly rebuilt stream.
- Existing crate layout separates pure state machines into sibling modules (`capture_gate.rs`, `signal_metrics.rs`, `audio_dump.rs`), keeping `main.rs` clean and testable without hardware/ALSA.

## Requirements

- **Callback**: Increment per-stream `AtomicU64` error counter; set `AtomicBool` via `compare_exchange(false, true, AcqRel, Acquire)` and log `warn!` ONLY on the first transition (`false -> true`) per episode. Do zero other work in the callback.
- **Tick drop**: On every `tick`, if active stream's `failed` flag is set, flush `preflight_probe.log_if_pending("capture_preflight_partial")`, **drop `Stream` FIRST** (joining the CPAL ALSA worker thread within `<= 50 ms`) **BEFORE** calling `fault.take_error_count()`, then seed `ErrorSummaryLimiter` with the first-fault timestamp (`last_emitted = Some(now)`) and remaining errors (`errors.saturating_sub(1)`) so no duplicate summary fires within the initial 5 s window; clear `audio_buffer` + ringbuf `consumer`, and schedule rebuild if `stream_wanted == true`.
- **Rate-limited summary**: Pure `ErrorSummaryLimiter` emits at most one summary log per 5 s carrying accumulated suppressed errors since last emission (seeded on first episode fault so short `< 5 s` episodes emit at most 1 log total, satisfying `<= 1 + duration / 5 s`).
- **Rebuild backoff**: Pure `RebuildBackoff` uses explicit table `BACKOFF_SECS = [1, 2, 4, 8, 16, 30]` with one unambiguous indexing rule (`delay = BACKOFF_SECS[step_index]; step_index = (step_index + 1).min(5)`) shared across startup, `AudioAction::Start`, and post-fault paths. After `5` consecutive failed rebuilds, logs `"device unavailable"` once and keeps retrying every `30 s` while node stays alive.
- **User intent**: Track `stream_wanted: bool` (initial `true`, matching `CaptureGate::new(true)`). `AudioAction::Stop` sets `stream_wanted = false`, drops stream, and cancels pending rebuild. `AudioAction::Start` sets `stream_wanted = true`, re-enables rebuild, and attempts immediate open (falling back to backoff on error).
- **Sustained-health reset**: Reinitialize `PreflightSignalProbe` on `Ok(active)`, but reset `RebuildBackoff` ONLY after the reopened stream has stayed healthy (fault-free) for `HEALTHY_RESET_DURATION = 5 s` (prevents 1 Hz open-then-`POLLERR` flapping on flaky devices).
- **Startup silent mode**: If initial startup `try_open_input_stream` fails, keep node alive in silent mode and arm `RebuildBackoff` (so hot-plugged mic recovers unless user sends `Stop`).

## Architecture & Non-Goals

- New sibling module `rover-kiwi/audio_capture/src/stream_recovery.rs` (<200 lines) holds pure deterministic types:
  - `StreamFaultSignal` (atomic flag + counter + `record_error() -> bool` + `is_failed()` + `take_error_count()`)
  - `RebuildBackoff` (explicit table `BACKOFF_SECS = [1, 2, 4, 8, 16, 30]`, `step_index: usize`, `consecutive_failed_rebuilds: u32`, `unavailable_threshold = 5`, `unavailable_logged`, `next_attempt: Option<Instant>`, `healthy_since: Option<Instant>`, `HEALTHY_RESET_DURATION = 5 s`; methods: `schedule_after_fault(now)`, `on_rebuild_failure(now) -> bool`, `on_stream_opened(now)`, `observe_healthy(now)`, `is_due(now)`, `cancel()`)
  - `ErrorSummaryLimiter` (`window = 5 s`, `pending_errors: u64`, `last_emitted: Option<Instant>`, methods: `record_first_fault(total_errors, now)`, `record(count)`, `take_due(now) -> Option<u64>`)
- `main.rs` wraps `Stream` in `struct ActiveStream { _stream: Stream, fault: StreamFaultSignal }` and delegates recovery decisions to `stream_recovery`.
- **Non-goals**: Do not modify `audio_playback`, `audio_converter`, `robo_rover_lib`, or dataflow YAMLs.

## Related Code Files

- **Create**: `rover-kiwi/audio_capture/src/stream_recovery.rs`
- **Modify**: `rover-kiwi/audio_capture/src/main.rs`

## Implementation Steps

### `audio-capture-recovery`

1. Create `rover-kiwi/audio_capture/src/stream_recovery.rs` implementing:
   - `StreamFaultSignal` (`Clone` wrapper around `Arc<AtomicBool>` + `Arc<AtomicU64>`):
     - `record_error(&self) -> bool`: `error_count.fetch_add(1, Ordering::Relaxed); failed.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire).is_ok()`.
     - `is_failed(&self) -> bool` (`Acquire`), `take_error_count(&self) -> u64` (`swap(0, Ordering::Relaxed)`).
   - `RebuildBackoff`:
     - Constants: `BACKOFF_SECS: [u64; 6] = [1, 2, 4, 8, 16, 30]`, `UNAVAILABLE_AFTER_FAILURES: u32 = 5`, `HEALTHY_RESET_DURATION: Duration = Duration::from_secs(5)`.
     - Single indexing rule helper `fn next_delay(&mut self) -> Duration`: reads `d = Duration::from_secs(BACKOFF_SECS[self.step_index])`, advances `self.step_index = (self.step_index + 1).min(BACKOFF_SECS.len() - 1)`, returns `d`.
     - `schedule_after_fault(&mut self, now: Instant)`: clears `healthy_since = None`; if `next_attempt.is_none()`, computes `delay = self.next_delay()` and sets `next_attempt = Some(now + delay)` without incrementing `consecutive_failed_rebuilds`.
     - `on_rebuild_failure(&mut self, now: Instant) -> bool`: clears `healthy_since = None`; computes `delay = self.next_delay()`; increments `consecutive_failed_rebuilds += 1`; sets `next_attempt = Some(now + delay)`; returns `true` iff `consecutive_failed_rebuilds >= UNAVAILABLE_AFTER_FAILURES && !unavailable_logged` (setting `unavailable_logged = true`). Used identically by startup open failure, `AudioAction::Start` open failure, and scheduled tick rebuild failure.
     - `on_stream_opened(&mut self, now: Instant)`: clears `next_attempt = None` and sets `healthy_since = Some(now)` (does NOT reset `step_index` / `consecutive_failed_rebuilds` yet, preventing 1 Hz open-then-`POLLERR` oscillation).
     - `observe_healthy(&mut self, now: Instant)`: when `healthy_since` is `Some(since)` and `now.saturating_duration_since(since) >= HEALTHY_RESET_DURATION`, resets `step_index = 0`, `consecutive_failed_rebuilds = 0`, `unavailable_logged = false`, `healthy_since = None`.
     - `is_due(&self, now: Instant) -> bool`: `self.next_attempt.is_some_and(|at| now >= at)`.
     - `cancel(&mut self)`: resets `next_attempt = None`, `healthy_since = None`, `step_index = 0`, `consecutive_failed_rebuilds = 0`, `unavailable_logged = false`.
   - `ErrorSummaryLimiter`:
     - `new(window: Duration)` (`5s`).
     - `record_first_fault(&mut self, total_errors: u64, now: Instant)`: called when a faulted stream is dropped after its callback already logged 1 `"Audio stream error detected"` line; adds `total_errors.saturating_sub(1)` to `pending_errors` and seeds `last_emitted = Some(now)` if `last_emitted.is_none()` (or `now.saturating_duration_since(last) >= self.window`) so no summary log emits inside the same 5 s window.
     - `record(&mut self, count: u64)`: `pending_errors = pending_errors.saturating_add(count)`.
     - `take_due(&mut self, now: Instant) -> Option<u64>`: if `pending_errors == 0`, returns `None`; if `last_emitted.is_none_or(|t| now.saturating_duration_since(t) >= self.window)`, updates `last_emitted = Some(now)` and returns `Some(std::mem::take(&mut self.pending_errors))`; else `None`.
2. Add unit tests in `stream_recovery.rs` covering:
   - `StreamFaultSignal`: first `record_error` returns `true`, subsequent 100 calls return `false`, `take_error_count` returns `101` and resets to `0`.
   - `RebuildBackoff`:
     - Startup / `AudioAction::Start` failures (`on_rebuild_failure` ×7): exact delay sequence `1, 2, 4, 8, 16, 30, 30 s`; `became_unavailable == true` ONLY on failure #5 (false on #1–4 and #6+).
     - Post-fault sequence (`schedule_after_fault` followed by 6 `on_rebuild_failure` calls): exact wait sequence `1, 2, 4, 8, 16, 30, 30 s`; `became_unavailable == true` ONLY on rebuild failure #5.
     - Flapping open-then-fault (`schedule_after_fault` -> `on_stream_opened(t)` -> `observe_healthy(t + 4.9s)` -> `schedule_after_fault`): backoff does NOT reset (escalates `1 -> 2 -> 4 s`), whereas after `observe_healthy(t + 5.0s)` backoff resets to `1 s` and re-arms unavailable alert.
     - `cancel` clears pending `next_attempt` and resets state.
   - `ErrorSummaryLimiter`: `record_first_fault(1, t0)` emits nothing at `t0 + 50ms` or `t0 + 5s`; `record_first_fault(50, t0)` emits nothing before `t0 + 5s` and emits `Some(49)` at `t0 + 5s`; subsequent bursts accumulate and emit at most once per `5 s` window.
3. In `rover-kiwi/audio_capture/src/main.rs`:
   - Declare `mod stream_recovery;` and define `struct ActiveStream { _stream: Stream, fault: StreamFaultSignal }`.
   - Update `try_open_input_stream` and `build_input_stream_for_format` to create a fresh `StreamFaultSignal`, move a clone into CPAL's error callback (`main.rs:676`):
     ```rust
     move |err| {
         if fault_for_cb.record_error() {
             tracing::warn!(error = %err, "Audio stream error detected; scheduling rebuild");
         }
     }
     ```
     and return `Result<ActiveStream>`.
   - Initialize `stream_wanted = true`, `mut rebuild_backoff = RebuildBackoff::new()`, `mut error_summary = ErrorSummaryLimiter::new(Duration::from_secs(5))`. If startup `try_open_input_stream` fails, keep `stream_opt = None` and call `rebuild_backoff.on_rebuild_failure(Instant::now())`.
   - In `"tick"` (`main.rs:120`):
     - Compute `let now = Instant::now();`.
     - If `stream_opt.as_ref().is_some_and(|s| s.fault.is_failed())`: destructure `let ActiveStream { _stream, fault } = stream_opt.take().unwrap();`, call `preflight_probe.log_if_pending("capture_preflight_partial")`, **`drop(_stream)` FIRST** (joins CPAL worker so no more errors increment), **THEN** `let errors = fault.take_error_count(); error_summary.record_first_fault(errors, now);`, call `clear_capture_buffers(&consumer, &mut audio_buffer)`, and if `stream_wanted`, call `rebuild_backoff.schedule_after_fault(now)`.
     - Else if `stream_opt.is_some()`: call `rebuild_backoff.observe_healthy(now)` (resets backoff only after 5 s of fault-free capture).
     - If `let Some(errors) = error_summary.take_due(now)`: emit `tracing::warn!(error_count = errors, window_secs = 5, "Audio stream error summary")`.
     - If `stream_opt.is_none() && stream_wanted && rebuild_backoff.is_due(now)`: clear capture buffers and attempt `try_open_input_stream(...)`. On `Ok(active)`: set `stream_opt = Some(active)`, call `rebuild_backoff.on_stream_opened(now)`, reset `preflight_probe = PreflightSignalProbe::new(sample_rate, channels, PRE_FLIGHT_DURATION_MS)`, log `info!("Audio stream rebuilt successfully")`. On `Err(e)`: if `rebuild_backoff.on_rebuild_failure(now)` returns `true`, log `tracing::error!(error = %e, retry_secs = 30, "Audio input device unavailable after 5 rebuild attempts; continuing periodic retry")`, else log `tracing::warn!(error = %e, "Audio stream rebuild failed; backing off")`.
   - Update `apply_audio_stream_action` (`main.rs:406–460`) and both callers (`"audio_control"`, `"targeted_media_control"`) to pass `&mut stream_wanted` and `&mut rebuild_backoff`:
     - `AudioAction::Stop`: `*stream_wanted = false; rebuild_backoff.cancel();` drop `stream_opt`, clear buffers.
     - `AudioAction::Start`: `*stream_wanted = true;`; if `stream_opt.is_none()`, attempt immediate `try_open_input_stream`; on `Ok`, call `rebuild_backoff.on_stream_opened(Instant::now())` and reset `preflight_probe`; on `Err`, call `rebuild_backoff.on_rebuild_failure(Instant::now())`.
4. Verify existing tests at `main.rs:853–989` still pass unchanged.

## Todo List

```evcrate-tasks
[
  {
    "id": "audio-capture-recovery",
    "title": "Bound ALSA POLLERR spin with rate-limited logging and backoff stream rebuild in audio_capture",
    "blocked_by": [],
    "allowed_files": [
      "rover-kiwi/audio_capture/src/main.rs",
      "rover-kiwi/audio_capture/src/stream_recovery.rs"
    ],
    "constraints": [
      "CPAL error callback must only update atomics and log at most the first error per episode; no locks, sleep, or unbounded logs in callback.",
      "Drop cpal::Stream (joining its ALSA worker) BEFORE reading take_error_count(), and seed ErrorSummaryLimiter on the first episode fault so no summary emits within the same 5s window.",
      "Each Stream instance must own a fresh StreamFaultSignal so late callbacks from a dropped stream cannot fail a rebuilt stream.",
      "Reset RebuildBackoff only after 5s of fault-free capture (not immediately on Ok(open)) to prevent 1 Hz open-then-POLLERR flapping.",
      "Respect AudioAction::Start and AudioAction::Stop via stream_wanted across both audio_control and targeted_media_control inputs.",
      "Node must stay alive when device is unavailable.",
      "Approval-gated verification: do not run cargo commands without explicit user approval."
    ],
    "acceptance": [
      "Stream fault sets AtomicBool + increments AtomicU64, drops Stream on next 50ms tick (<=50ms spin bound) BEFORE take_error_count(), and seeds ErrorSummaryLimiter so no second log emits within the initial 5s window.",
      "Error summary logs emit at most once per 5s window with accumulated suppressed error count.",
      "Rebuild backoff uses explicit table [1, 2, 4, 8, 16, 30]s with one indexing rule across startup, AudioAction::Start, and post-fault paths; logs device unavailable once after 5 consecutive failed rebuilds and keeps retrying every 30s; resets only after 5s of fault-free capture.",
      "AudioAction::Stop cancels rebuilds; AudioAction::Start re-enables and reinitializes PreflightSignalProbe on open.",
      "Pure unit tests for RebuildBackoff (including startup, post-fault, and flapping <5s vs >=5s healthy reset), ErrorSummaryLimiter (including first-fault seeding), and StreamFaultSignal plus all existing audio_capture tests pass."
    ],
    "verification": [
      "Approval-gated: cargo test -p audio_capture",
      "Approval-gated: cargo clippy -p audio_capture --all-targets -- -D warnings",
      "Approval-gated: cargo fmt --all -- --check"
    ]
  }
]
```

- [x] <!-- evcrate-task:audio-capture-recovery --> Bound ALSA POLLERR spin with rate-limited logging and backoff stream rebuild in audio_capture

## Success Criteria

- Unit tests prove exact backoff progression, once-only unavailable alert, 5 s summary rate limit, and first-error-only callback gating.
- Runtime error injection (Phase 06) confirms log volume `<= 1 + duration/5s` and automatic stream recovery when mic returns.

## Risk Assessment & Security Considerations

- **Stale callback race & final spin count**: Mitigated by per-`ActiveStream` `StreamFaultSignal` and dropping `_stream` (joining the CPAL worker) before `take_error_count()`.
- **Flapping open-then-`POLLERR` oscillation**: Mitigated by resetting `RebuildBackoff` only after 5 s of sustained fault-free capture (`observe_healthy`).
- **Blocking tick loop**: `try_open_input_stream` only executes at backoff intervals (`>= 1 s`, then `30 s`), never every 50 ms tick.
- **Rollback**: Revert single commit; no wire or YAML schema changed.

## Next Steps

- Disjoint from other phases; feeds Phase 06 runtime acceptance verification (mic unplug/revoke test).
