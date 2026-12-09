# Code Review: Standby Prerequisite Fixes (Phases 02–05 + Phase 06 Docs)

**Score: 8/10** · **Critical: 0** · **Warnings: 6** · **Suggestions: 4** · **Verdict: Approve with minor fixes (Phase 06 runtime checks still pending)**

## Scope

- **Commit range**: `git diff 88101e6..HEAD` (`HEAD` = `1ba8d03`, branch `feat/standby-prereq-fixes`) + uncommitted `git diff -- CLAUDE.md`
- **Plan**: `plans/261209-0239-standby-prereq-fixes/plan.md` (phases 02–05 + phase 06 docs; phase 01 commit `88101e6` inspected for safety context (c))
- **Prior evidence**: `plans/reports/evc-tester-261209-standby-prereq-phase-02-05.md` (probe-7 symlink bug fixed in `1ba8d03` and re-verified here)
- **Out of scope**: `models/scripts/setup-models.sh`, untracked plans/scripts, `.env` (not read)
- **Files reviewed (14)**:
  - `rover-kiwi/audio_capture/src/stream_recovery.rs`
  - `rover-kiwi/audio_capture/src/main.rs`
  - `orchestra/orchestra-dataflow.yml`
  - `scripts/prune-dora-out.sh`
  - `scripts/tests/prune-dora-out-test.sh`
  - `Makefile`
  - `common/web_bridge/src/main.rs` (via `git diff -w` + direct reads)
  - `common/web_bridge/src/recording-socket.rs`
  - `common/web_bridge/src/recording-schedule-queues.rs`
  - `common/web_bridge/src/recording-schedule-gateway.rs`
  - `common/web_bridge/src/recording-schedule-feedback-spool.rs`
  - `common/web_bridge/src/stt_bridge.rs`
  - `common/web_bridge/src/stt_bridge/tests/ingress.rs`
  - `CLAUDE.md`
  - *(Context-only reads: `rover-kiwi/rover_controller/src/main.rs`, `rover-kiwi/sim_interface/src/main.rs`, `rover-kiwi/visual_servo_controller/src/main.rs`, `rover-kiwi/rover-kiwi-dataflow.yml`, `rover-kiwi/rover-kiwi-direct-dataflow.yml`, `common/web_bridge/src/stt_ingress.rs`, `common/web_bridge/src/walkie-audio.rs`, `robo_rover_lib/src/types/arm_types.rs`, `docker/scripts/entrypoint-orchestra.sh`)*

## Overall Assessment

Solid, disciplined implementation aligned with YAGNI/KISS/DRY. Zero critical security, deadlock, or lost-wakeup bugs. `prune-dora-out.sh` (`1ba8d03`) closes all symlink/dot/dotdot target spellings cleanly and passes 8/8 fixture tests. `web_bridge` removes all 11 idle 5–10 ms sleep polls, keeps `MutexGuard` out of `.await`, switches the main loop to `events.recv_async().await`, and aborts all 15 spawned tasks on shutdown. `audio_capture` bounds ALSA `POLLERR` spins to `<= 50 ms` with clean state separation. Main gaps: one pre-existing request-drop bug inside the refactored `schedule_processor`, a startup backoff log mismatch (`retry_secs = 30` when actual delay is `16 s`), a fragile `SttBridge` net-length growth check, and three inline-copy consumer tests.

## Critical Issues

None (0).

## Warnings (6)

1. **Pre-existing schedule request drop inside refactored `schedule_processor`** — `common/web_bridge/src/main.rs:3035-3059`
   - `next_command()`/`next_query()` pops a live browser schedule command/query unconditionally before checking `prefer_feedback`. When `feedback.is_some() && prefer_feedback`, `next` selects `feedback` (`L3047-3053`) and silently drops the already-popped `request` (browser waits for 15 s TTL expiry). Pre-existing in `88101e6`, but now runs in up-to-32 tight drain cycles.
   - **Fix**: Guard dequeue with `let request = if prefer_feedback && feedback.is_some() { None } else { ... };`.
2. **Audio startup/`Start` failure #5 logs `retry_secs = 30` while scheduled delay is `16 s`** — `rover-kiwi/audio_capture/src/main.rs:492-498`, `rover-kiwi/audio_capture/src/stream_recovery.rs:44,66-79`
   - `BACKOFF_SECS = [1, 2, 4, 8, 16, 30]`. Post-fault calls `schedule_after_fault` first (consumes index 0 = `1 s`), so 5th `on_rebuild_failure` hits index 5 = `30 s`. Startup (`main.rs:109`) and `AudioAction::Start` (`main.rs:524`) call `on_rebuild_failure` directly from index 0, so failure #5 schedules `BACKOFF_SECS[4] = 16 s` while logging `retry_secs = 30`.
   - **Fix**: Return `(bool, Duration)` from `on_rebuild_failure` (or log `delay.as_secs()`).
3. **`SttBridge::close_owner` / `sweep` use net `queue.len() > before_len` instead of explicit push flag** — `common/web_bridge/src/stt_bridge.rs:108-122,131-156`, `common/web_bridge/src/stt_ingress.rs:122-140`
   - If one `close_owner`/`sweep` cancels an unstarted stream (`retain` removes >=2 messages) and pushes `Stop` (+1) for a second active stream, `queue.len() > before_len` is `false` and skips `notify_one()`. Safe in production today because `before_len > 0` implies a consumer wakeup/drain is already in flight, but fragile.
   - **Fix**: Return `bool` (`true` iff `Stop` pushed) from `enqueue_marked_close` and OR across iterations.
4. **Defensive `pending_feedback` serialization-error path tight-spins** — `common/web_bridge/src/main.rs:3060-3067,3117-3123`
   - If `serde_json::to_vec(&value.feedback)` fails, `pending_feedback` retains the item with `needs_retry_delay = false`, hitting `L3119` -> `yield_now().await; continue;` (100% CPU spin vs old 10 ms sleep). Extremely unlikely for typed structs, trivial to harden by setting `needs_retry_delay = true` at `L3064`.
5. **Retry delay in `schedule_processor` wakes early on `schedule_notify`/`spool_notify`** — `common/web_bridge/src/main.rs:3106-3115`
   - Unlike `run_stt_transport_loop` (`L334-346`, pinned 100 ms timer servicing only `sweep_interval`), `schedule_processor` puts `schedule_notify.notified()` and `spool_notify.notified()` in the `needs_retry_delay` `select!`. During Mongo outage, a stored permit or new browser schedule request wakes early (0 ms) and immediately re-runs failing `spool.next().await` before checking `schedule` requests. Mild extra retries/logs, not an idle spin.
6. **Three Phase 05 tests use inline loop copies + missing sweep media-release notify test** — `common/web_bridge/src/main.rs:5874-6110,934-960`
   - `recording_state_notify_…`, `recording_schedule_state_notify_…`, and `stt_bridge_request_status_…` test producer notifies against test-local consumer loops rather than production `recording_processor`/`schedule_processor`. `release_browser_media_demand` (called by session/idle sweeps at `L2699,2765`) has no notify unit test despite Phase 05 acceptance naming it.
   - *(Operational note: pre-existing clippy debt in `robo_rover_lib` [9], `web_bridge` [12], `audio_capture` [1] blocks `-D warnings` gate; 0 new lints from this branch per tester §3.)*

## Suggestions (4)

1. **`send_dora_json_output` ignores `send_output` errors** — `common/web_bridge/src/main.rs:288-290,3310-3316,3334-3343`: returns `true` whenever `node.lock()` succeeds even if `send_output` returned `Err`, logging `"Sent fleet ..."` falsely on send error (pre-existing behavior preserved; easy to return `send_output(...).is_ok()` and `warn!` on error).
2. **NUL-delimited `find`/`sort` in `prune-dora-out.sh`** — `scripts/prune-dora-out.sh:129-132`: `find ... -printf '%T@ %f\0' | LC_ALL=C sort -zrn` + `IFS=' ' read -r -d '' _mtime name` hardens against pathological newline-containing directory names in `out/`.
3. **Line-ending consistency** — `Makefile:61,225-229` and `CLAUDE.md:100-124` have mixed CRLF/LF (pre-existing; `Makefile:61` `make clean` flipped CRLF→LF in diff).
4. **Plan status tracking** — `plans/261209-0239-standby-prereq-fixes/plan.md:19,27-31` and phase-02..06 checkboxes remain `Pending` (`0/9`); update after merge/Phase 06 runtime checks.

## Specific Questions (a–d)

### a. Notify conversions — lost wakeup, stranded item, or `notify_one` single-permit hazard?

- **All 7 command loops (`run_notify_batch_loop`, `common/web_bridge/src/main.rs:255-276`, wired at `3134, 3150, 3168, 3186, 3202, 3284, 3325`)**: **Safe.** Each `(queue, notify)` has a single consumer and distinct `Arc<Notify>`. All push sites (`1842, 1880, 1993, 2186, 2404`, `apply_fleet_select:915-924`, `enqueue_media_controls:363-374` + all callers `627, 766, 843, 875, 954, 6252, 6276` including sweeps `2699, 2765`) drop locks before `notify_one()`. Consumer drains up to 32, yields if `hit_limit || has_more`, and always re-checks `drain_vec_batch` before parking in `notify.notified().await`. Multiple concurrent producers coalescing into one permit cannot strand items.
- **`recording_processor` (`main.rs:2917-2995`, `recording-socket.rs:172-270`)**: **Safe.** Single consumer; all 5 enqueue methods (`enqueue_command`, `enqueue_scheduled_command`, `enqueue_clip_query`, `enqueue_playback_query`, `enqueue_delete_query`) drop locks before `notify_one()`, and no direct queue pushes remain. Consumer drains up to 32 across all 4 deques, continues on stale scheduled discard (`L2948`), and checks `has_queued_work()` (`L2988`) before parking.
- **`schedule_processor` (`main.rs:3001-3132`, `recording-schedule-queues.rs:79-102`, `recording-schedule-gateway.rs:83,158`, `recording-schedule-feedback-spool.rs:42-96,115-124`)**: **No lost wakeup or stranded item.** `dirty` starts `true` (crash-recovery startup drain), `persist()` (including `persist_blocking` across threads/runtimes) sets `dirty.store(true, Release)` then `notify_one()`, consumer uses `take_dirty()` (`swap(false, AcqRel)`), re-marks `dirty` on `Ok(Some)` and `Err`, and leaves `dirty` untouched on `Ok(None)` so concurrent `persist()` wins. Even if `expire_interval.tick()` wins `select!` (`L3124-3130`), the loop immediately re-checks `take_dirty()` and `schedule` queues. **Caveats**: Warning #1 (pre-existing `request` drop when `prefer_feedback && feedback.is_some()`), Warning #4 (defensive serialization-error spin), Warning #5 (early retry wake on notify during Mongo outage).
- **`audio_stream_processor` (`main.rs:2230-2244, 3212-3266`, `walkie-audio.rs:54-99`)**: **Safe.** `admit` only queues on `Ok(())`; `walkie_notify.notify_one()` runs after lock release (`L2244`); consumer drains up to 32 at loop top, checks `metrics().queue_frames > 0` (`L3251`) before parking in `select!{metrics_interval, walkie_notify}`.
- **`stt_transport_processor` (`main.rs:306-359, 3270-3279`, `stt_bridge.rs:58-201`, `stt_ingress.rs:9-140`)**: **No lost wakeup in production.** `handle_control`/`handle_audio` compute `grew` under lock and notify post-unlock on both `Ok` and `Err` (covering `stt_ingress.rs:86-114` Err-path `Stop`). `request_status` notifies post-unlock (`stt_bridge.rs:198-200`). Failed delivery calls `retry_delivery`, waits 100 ms on pinned `retry_sleep` while servicing `sweep_interval`, then `continue`s directly to drain without parking. **Caveat**: Warning #3 (`close_owner`/`sweep` net-length check).
- **Shutdown (`main.rs:3361, 4647-4756`)**: `while let Some(event) = events.recv_async().await` has zero inner `.await` points (no `MutexGuard` across `.await`), exits cleanly on `None` or `Event::Stop`, and aborts all 15 spawned tasks (`L4741-4755`).

### b. `audio_capture` recovery — drop order, Start/Stop, and `main.rs:109` ignored return?

- **Drop-before-read order (`rover-kiwi/audio_capture/src/main.rs:139-150`, `stream_recovery.rs:18-31`)**: **Correct.** Callback does `error_count.fetch_add(1, Relaxed)` before `failed.compare_exchange(false, true, AcqRel, Acquire)`. On next 50 ms tick, `stream_opt.take()` moves out `ActiveStream`, `drop(_stream)` (`L143`) runs before `fault.take_error_count()` (`L144`) and `clear_capture_buffers` (`L146`). Dropping `cpal::Stream` stops/joins the ALSA worker thread, establishing happens-before so `take_error_count()` captures the exact final count and no callback can race with buffer clearing. `record_first_fault(errors, now)` subtracts the 1 logged error and seeds `last_emitted = Some(now)` so `take_due(now)` (`L154`) does not emit a duplicate summary within 5 s. Fresh `StreamFaultSignal` per `try_open_input_stream` (`L704`) isolates late callbacks from rebuilt streams.
- **Start/Stop handling (`main.rs:277-350, 463-554`)**: **Correct.** Both `audio_control` and `targeted_media_control` update `capture_gate` and pass `&mut stream_wanted` + `&mut rebuild_backoff` to `apply_audio_stream_action`. `Stop` (`L540-552`) sets `stream_wanted = false`, calls `rebuild_backoff.cancel()`, drops `ActiveStream` before clearing buffers, preventing tick rebuilds. `Start` (`L520-539`) sets `stream_wanted = true`, attempts immediate open when `stream_opt.is_none()`, resets `PreflightSignalProbe` and calls `on_stream_opened` on `Ok`, or `on_rebuild_failure` on `Err`. `observe_healthy(now)` (`L151`) resets backoff only after 5 s fault-free capture.
- **Ignored return at `rover-kiwi/audio_capture/src/main.rs:109`**: **Harmless.** `rebuild_backoff` is freshly created at `L89` (`consecutive_failed_rebuilds == 0`), so the first `on_rebuild_failure` sets it to `1 < 5` and is guaranteed to return `false`. Counting startup failure as attempt #1 matches `phase-02-audio-capture-recovery.md:62,91`. **Related bug found**: on that startup (and `AudioAction::Start`) path, failure #5 schedules `16 s` while `main.rs:495` logs hardcoded `retry_secs = 30` (Warning #2).

### c. Safety (context from `88101e6`) — if visual servo goes silent, does anything downstream stop the motors?

- **Verified directly in repo**:
  1. **No motor/serial hardware driver exists in this repository** (`Cargo.toml:1-35`, `rover-kiwi/` listing, repo-wide grep for `processed_rover_command`).
  2. **Neither active rover dataflow consumes `rover-controller/processed_rover_command`**: `rover-kiwi/rover-kiwi-dataflow.yml:222-238` has `sim-interface` commented out (`L233`); `rover-kiwi/rover-kiwi-direct-dataflow.yml:172-181` has zero subscribers.
  3. **`rover_controller` has no timer input** (`rover-kiwi/rover_controller/src/main.rs:70-190`): `select_command` / `process_arbitrated_command` only run when `rover_command*` (`L84-110`) or `servo_command` (`L120-140`) arrives; nothing emits `Stop` when servo goes silent. (On `Event::Stop`, `L181` sends best-effort `Stop`.)
  4. **`visual_servo_controller` does not emit `Stop` when tracking ends**: `rover-kiwi/visual_servo_controller/src/main.rs:220-231` returns `(None, enhanced_telemetry)` when `state != TrackingState::Tracking`.
  5. **`rover_controller` outputs integrated `JointPositions`, not velocity**: `rover_controller/src/main.rs:414-437` integrates `Velocity` over `control_rate_dt = 0.05` s into accumulated wheel positions (`RoverCommand::JointPositions`). `rover-kiwi/sim_interface/src/main.rs:354-416` is a stateless position forwarder to `urdf-viz` with no watchdog timer (`L254-442`); silence naturally stops position increments in `urdf-viz`.
- **Inferred / architectural implication**: If a future velocity-controlled motor/serial driver or MCU subscribes to `processed_rover_command` (or holds last velocity/torque), **nothing currently in-repo will stop the motors on visual-servo silence**. Stopping physical motors safely on servo silence requires either a motor-driver/MCU deadman timeout (recommended hardware layer invariant, matching `brainstorm-261207-2334-deep-sleep-power-mode.md:249`) or a timer input on `rover_controller` emitting `Stop` on expiry.

### d. Which tester-listed test gaps are worth closing before merge?

Evaluating `plans/reports/evc-tester-261209-standby-prereq-phase-02-05.md` §8:
- **Already closed in `1ba8d03`**: #1 (`link//` symlink bypass) and #2 (protected `/` and repo root refusal) — verified 8/8 PASS in `scripts/tests/prune-dora-out-test.sh`.
- **Close before merge**:
  1. **Tester #6 (`release_browser_media_demand` notify test)**: Trivial (~15 lines, zero production refactor) in `common/web_bridge/src/main.rs`; directly covers Phase 05 acceptance for session/idle sweep media-demand releases.
  2. **Tester #4 (extract & test production `schedule_processor` loop, optionally `recording_processor`)**: `schedule_processor` is the highest-complexity loop in Phase 05 (and where Warning #1/#4/#5 live). Extracting its step/loop function like `run_stt_transport_loop` replaces the inline-copy test (`L5966-6047`) with real regression coverage.
  3. *(If Warning #2 is fixed)*: 1 assertion in `stream_recovery.rs` verifying returned delay on startup failure #5 + 2-line multi-instance `StreamFaultSignal` isolation check.
- **Defer / do not close**:
  - **Tester #3 (audio tick ordering / Start-Stop trait seam)**: Low ROI / YAGNI abstraction over 15 lines of `cpal::Stream` glue; covered by inspection + Phase 06 runtime mic-revoke test.
  - **Tester #5 (`rover_controller::send_shutdown_stop` trait seam)**: Out of Phase 02–05 scope (`88101e6`), 5-line helper, YAGNI.
  - **Tester #7 (tighten STT retry timeout from `250 ms`)**: Keep `250 ms` to avoid flakes under load (tester §4 observed 7x slowdown under CPU burn) while still proving <1 s sweep retry.

## Validation Commands & Results

| Command | Exit | Result |
|---|---|---|
| `bash -n scripts/prune-dora-out.sh scripts/tests/prune-dora-out-test.sh` | 0 | Syntax clean |
| `bash scripts/tests/prune-dora-out-test.sh` | 0 | **8/8 PASS** (includes `1ba8d03` symlink spellings + protected dirs) |
| `make -n prune-dora-logs` | 0 | `./scripts/prune-dora-out.sh --keep "10"` |
| `DRY_RUN=1 make -n prune-dora-logs KEEP=5` | 0 | `./scripts/prune-dora-out.sh --keep "5" --dry-run` |
| `grep -rn 'Emergency (0)' CLAUDE.md ARCHITECTURE.md docs/` | 1 | **0 matches** (zero remaining priority drift) |
| Prior tester suite (`evc-tester-261209-standby-prereq-phase-02-05.md`, commit `4a6ed6c`; Rust files unchanged in `1ba8d03`) | 0 / 101 | `rover_controller` 7/7, `audio_capture` 24/24, `web_bridge` 128/128 (5/5 runs incl. loaded), `cargo fmt --check` clean; `clippy -D warnings` failed on pre-existing lints only (0 new) |

## Unresolved Questions

1. Fix pre-existing `schedule_processor` `request`-drop bug (`common/web_bridge/src/main.rs:3035-3059`) on this branch or track separately?
2. Waive pre-existing `clippy -D warnings` debt (`robo_rover_lib` 9, `web_bridge` 12, `audio_capture` 1) for this branch, or fix in a preparatory commit?
3. When will Phase 06 approval-gated live workstation checks (Orchestra >180 s keepalive, mic unplug/rebuild, `pidstat -w -t` idle delta, real `make prune-dora-logs` + `dora list --status running -q`) run — before or after merge?
4. Confirm whether future physical motor/serial node will own the deadman watchdog for visual-servo silence (or whether a timer-driven Stop will be added to `rover_controller` before hardware integration).
