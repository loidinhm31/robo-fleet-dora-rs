# Phase 05: Web-Bridge Event-Driven Loops (F6)

## Context Links

- Overview: [plan.md](./plan.md)
- Brainstorm report: `plans/reports/brainstorm-261207-2334-deep-sleep-power-mode.md` (§12.3, §20.2)
- Simplify review: `plans/reports/agy-review-261208-2208-standby-design-simplify.md` (§3.4, §4)
- Source evidence:
  - `common/web_bridge/src/main.rs`:
    - `SharedState` (lines 1009–1104)
    - Push helpers & sites: `enqueue_media_controls` (229–252), `apply_fleet_select` (762), `release_browser_media_demand` (776–810), recording socket handlers (1394, 1436, 1501, 1577, 1628), `arm_command` (1668), `rover_command` (1706), `tracking_command` (1819), `tts_command` (2012), `audio_stream`/walkie (2044–2068), `voice_command_control`/`audio` (2119, 2153), `fleet_subscription` (2228), disconnect (2346, 2361), sweeps (2509–2609), `apply_scheduled_effects` (5871, 5878, 5905, 5915)
    - 11 idle sleep-poll consumer loops: `_recording_processor` (2735–2819), `_schedule_processor` (2825–2915), `arm_command_processor` (2917–2944), `rover_command_processor` (2948–2976), `targeted_media_control_processor` (2981–3002), `_tracking_command_processor` (3006–3027), `_tts_command_processor` (3031–3050), `audio_stream_processor` (3054–3098), `_stt_transport_processor` (3102–3134), `_fleet_subscription_processor` (3139–3195), `_fleet_select_processor` (3201–3229)
    - Main Dora event loop: `events.recv()` (3245–3246) + per-event `tokio::time::sleep(10ms)` (4667); shutdown aborts (4671–4675)
    - Non-idle retry (LEAVE UNTOUCHED): `std::thread::sleep(10ms)` at line 5874 (bounded recorder queue backpressure for durable manual stop)
  - Supporting modules:
    - `common/web_bridge/src/recording-socket.rs` (`RecordingState`: lines 49–59, 165–201)
    - `common/web_bridge/src/recording-schedule-queues.rs` (`RecordingScheduleState`: lines 30–70, 149–188; test struct literals at 216, 252, 273)
    - `common/web_bridge/src/recording-schedule-gateway.rs` (command push 83–88, query push 164–169)
    - `common/web_bridge/src/recording-schedule-feedback-spool.rs` (`persist` 57–73, `persist_blocking` 78–115, `next` 117–132)
    - `common/web_bridge/src/stt_bridge.rs` (`SttBridge`: lines 30–179) and `common/web_bridge/src/stt_ingress.rs` (lines 84–114: error paths call `enqueue_marked_close` pushing `Stop` before returning `Err`)
  - Dora 1.2.0 API verified: `dora-node-api-1.2.0/src/event_stream/mod.rs:1052` (`pub async fn recv_async(&mut self) -> Option<Event>`).

## Overview

- **Priority**: P1 (Eliminates ~1,100+ idle Tokio wakeups/s and 100 idle MongoDB `find_one`/s needed for Rev 9 variant `a-alt` idle power)
- **Status**: Done — 2026-12-09
- **Effort**: 3.5h (`web-bridge-notify-command-queues`: 1h, `web-bridge-notify-media-recording-loops`: 1.5h, `web-bridge-event-loop-recv-async`: 1h)
- **Goal**: Replace all 11 idle 5–10 ms sleep-poll loops in `web_bridge` with `Arc<tokio::sync::Notify>` wakeups (keeping existing bounded queues/admission semantics) and replace the blocking `events.recv()` + per-event 10 ms sleep in the main Dora event loop with `events.recv_async().await`.

## Completion notes

- Implemented and unit/fixture tested. Live idle CPU / `pidstat` check was deferred by the user and is NOT verified.

## Key Insights

- **Why `Notify` over `tokio::sync::mpsc`**: Keeps existing bounded admission semantics (`RecordingState::enqueue_command` returning `Err` when full, `WalkieIngress` 40 ms queue budget, `SttBridge` ordered retry/drop), avoids rewriting existing unit tests that inspect `SharedState` queues directly, and requires minimal surgical edits.
- **No lost wakeups**: `tokio::sync::Notify::notify_one()` stores a permit when no consumer is awaiting. A producer that releases its mutex and calls `notify_one()` between the consumer observing empty and awaiting `notified().await` immediately wakes the consumer on the next poll.
- **Idle MongoDB elimination**: `_schedule_processor` currently calls `schedule_feedback_spool.next().await` every 10 ms even at idle (100 Mongo queries/s). Tracking a `feedback_dirty: Arc<AtomicBool>` (initialized `true` for crash-recovery startup drain, set `true` on `persist()` + `notify_one()`, cleared after `Ok(None)`) eliminates idle Mongo polls completely while preserving durability.
- **Lock hygiene**: Currently several command loops (`arm`, `rover`, `tracking`, `tts`, `fleet_sub`, `fleet_select`) hold their queue `MutexGuard` while locking `node_handle` and calling `send_output`. Popping into a local batch (<=32) and dropping the queue lock BEFORE locking `node_handle` or `.await` removes nested lock contention and guarantees no `std::sync::MutexGuard` crosses an `.await`.
- **Main loop `.await` audit**: Lines 3245–4666 contain zero `.await` points other than line 4667's `sleep(10ms)`, so switching to `while let Some(event) = events.recv_async().await` introduces no `MutexGuard`-across-await hazards and fixes the infinite-spin bug when `events` closes (`None`).

## Requirements

- All 3 tasks are strictly sequential (`blocked_by` chain) because all 3 edit `common/web_bridge/src/main.rs`.
- **Drain-before-park invariant (applies to EVERY `Notify`-driven loop in Phase 05)**: `tokio::sync::Notify::notify_one()` stores **at most one permit**. Never park in `notified().await` or `tokio::select! { ..., _ = notified() => ... }` while any queue or pending retry item is non-empty. Every loop drains up to `const QUEUE_DRAIN_BATCH_LIMIT: usize = 32;` items at the top of the outer loop; if the batch hit `32` OR any queue remains non-empty, call `tokio::task::yield_now().await` and `continue` to the next drain cycle without parking. Only when drained empty (and no retry is pending) park in `notified().await` or `tokio::select!`.
- **Timers preserved**:
  - `_schedule_processor`: `1 s` `tokio::time::interval` (`MissedTickBehavior::Skip`) running `schedule.expire()` in **both** the retry `select!` and idle `select!` branches; `100 ms` retry branch ONLY while `pending_feedback.is_some()` or Mongo spool errored.
  - `audio_stream_processor` (walkie): `5 s` `metrics_interval` for `expire_streams` + `log_metrics("periodic")`, using drain-before-select.
  - `_stt_transport_processor`: `1 s` sweep interval for `stt_bridge.sweep()`; on delivery failure, wait `100 ms` (servicing `sweep_interval` ticks) and immediately `continue` back to drain — never falling into the idle `notified()` park.
  - Existing 60 s session/idle sweeps (`2513`, `2557`) and 1 s recording timeout sweep (`2613`): unchanged.
  - `main.rs:5874` `std::thread::sleep(10ms)` durable manual stop backpressure wait (and pre-existing synchronous `apply_scheduled_effects` / `persist_blocking` calls): explicitly unchanged (noted as pre-existing residual in `plan.md`).
- **Zero `std::sync::MutexGuard` held across `.await`**.
- **Tests**: Add deterministic `#[tokio::test]` tests verifying (1) push+notify wakes parked consumer promptly, (2) pre-await stored permit does not lose wakeup, (3) idle consumer does not spin over a 100 ms window. All existing `cargo test -p web_bridge` tests must pass.

## Architecture & Non-Goals

- Split across 3 focused, revertible commits:
  1. `web-bridge-notify-command-queues`: Plumbing + 7 `Vec` command queues (`arm`, `rover`, `targeted_media_control`, `tracking`, `tts`, `fleet_subscription`, `fleet_select`).
  2. `web-bridge-notify-media-recording-loops`: 4 stateful loops (`_recording_processor`, `_schedule_processor`, `audio_stream_processor`, `_stt_transport_processor`) + `Notify` wiring inside `RecordingState`, `RecordingScheduleState`, `RecordingScheduleFeedbackSpool`, and `SttBridge`.
  3. `web-bridge-event-loop-recv-async`: Main Dora event loop `events.recv_async().await`, remove line 4667 `sleep(10ms)`, abort all spawned processor handles on exit, and final idle/wakeup tokio unit tests.
- **Non-goals**: Do not replace queues with `tokio::sync::mpsc`; do not touch `main.rs:5874` retry wait; do not change Socket.IO event schemas or auth/rate-limit logic (serializes cleanly with `plans/260326-0157-web-bridge-auth-improvements`).

## Related Code Files

- **Modify (Task 1)**: `common/web_bridge/src/main.rs`
- **Modify (Task 2)**:
  - `common/web_bridge/src/main.rs`
  - `common/web_bridge/src/recording-socket.rs`
  - `common/web_bridge/src/recording-schedule-queues.rs`
  - `common/web_bridge/src/recording-schedule-gateway.rs`
  - `common/web_bridge/src/recording-schedule-feedback-spool.rs`
  - `common/web_bridge/src/stt_bridge.rs`
- **Modify (Task 3)**: `common/web_bridge/src/main.rs`

## Implementation Steps

### `web-bridge-notify-command-queues`

1. Import `tokio::sync::Notify` in `common/web_bridge/src/main.rs` and define `const QUEUE_DRAIN_BATCH_LIMIT: usize = 32;`.
2. Add per-consumer `Arc<Notify>` fields to `SharedState` (`main.rs:1009–1104`) and initialize them in `SharedState::new`:
   - `arm_command_notify: Arc<Notify>`
   - `rover_command_notify: Arc<Notify>`
   - `targeted_media_control_notify: Arc<Notify>`
   - `tracking_command_notify: Arc<Notify>`
   - `tts_command_notify: Arc<Notify>`
   - `fleet_subscription_notify: Arc<Notify>`
   - `fleet_select_notify: Arc<Notify>`
3. Add small push helpers (either methods on `SharedState` or free functions) that push under the queue lock, drop the lock, and call `notify.notify_one()` (keeping queue fields `pub` so existing tests keep compiling):
   - Update `enqueue_media_controls(queue, notify, controls)` and `enqueue_media_transitions(queue, notify, transitions)` (`main.rs:229–252`) and `release_browser_media_demand` (`main.rs:776–810`), plus the session-sweep (`2509–2525`) and idle-sweep (`2553–2589`) call sites to pass `targeted_media_control_notify` (only calling `notify_one()` when at least one control was enqueued).
   - Update push sites: `arm_command` (`1668`), `rover_command` (`1706`), `tracking_command` (`1819`), `tts_command` (`2012`), `fleet_subscription` (`2228`), and `apply_fleet_select` (`762` — notify AFTER releasing `fleet_status` + `fleet_select_command_queue` locks).
4. Refactor all 7 consumer loops (`arm_command_processor` `2917`, `rover_command_processor` `2948`, `targeted_media_control_processor` `2981`, `_tracking_command_processor` `3006`, `_tts_command_processor` `3031`, `_fleet_subscription_processor` `3139`, `_fleet_select_processor` `3201`) to:
   - Pop up to `QUEUE_DRAIN_BATCH_LIMIT` (32) items per iteration (popping via `queue.drain(..n)` or `VecDeque` / `remove(0)` while holding lock briefly, releasing lock BEFORE `serde_json::to_vec` and `node.lock().send_output(...)`).
   - If batch reached `32` or queue is still non-empty, `tokio::task::yield_now().await` and `continue` (per drain-before-park invariant); only when empty await `notify.notified().await`.
   - Remove the 7 unconditional `tokio::time::sleep(Duration::from_millis(10)).await` calls.
5. Add a `#[tokio::test]` in `common/web_bridge/src/main.rs` verifying that pushing to a command queue + calling `notify_one()` wakes a consumer within `< 50 ms`, handles a pre-await stored permit, and performs `0` wakeups over `100 ms` when idle.

### `web-bridge-notify-media-recording-loops`

1. **`RecordingState` (`common/web_bridge/src/recording-socket.rs`) + `_recording_processor` (`main.rs:2735–2819`)**:
   - Add `notify: Arc<tokio::sync::Notify>` to `RecordingState` (initialized in `RecordingState::from_env()`).
   - In `enqueue_command` and `enqueue_scheduled_command`, drop `queue` lock before calling `self.notify.notify_one()`.
   - Add `enqueue_clip_query`, `enqueue_playback_query`, `enqueue_delete_query` (each locks its deque, pushes, drops lock, calls `self.notify.notify_one()`) and `pub fn notified(&self) -> tokio::sync::futures::Notified<'_>` (or `pub fn notifier(&self) -> Arc<Notify>`).
   - Update `main.rs` push sites (`1501` `clip_queries`, `1577` `playback_queries`, `1628` `delete_queries`) to use the new helpers (`enqueue_command` sites at `1394`, `1436`, `5871`, `5878`, `5905` automatically notify). Leave `main.rs:5874` `std::thread::sleep(10ms)` untouched.
   - Refactor `_recording_processor` (`main.rs:2735–2819`): apply the drain-before-park invariant — drain up to 32 items across `next_command`, `clip_queries`, `playback_queries`, `delete_queries` (stale discarded scheduled commands continue draining within the batch rather than sleeping); if batch hit 32 (or any queue non-empty) `yield_now().await; continue;`, else `recording_notify.notified().await`. Remove line `2817` `sleep(10ms)`.
2. **`RecordingScheduleState` (`recording-schedule-queues.rs`), `recording-schedule-gateway.rs`, `RecordingScheduleFeedbackSpool` (`recording-schedule-feedback-spool.rs`), + `_schedule_processor` (`main.rs:2825–2915`)**:
   - Add `notify: Arc<tokio::sync::Notify>` to `RecordingScheduleState` (update `from_env()` and the 3 test struct literals at lines `216`, `252`, `273`); add `enqueue_command(&self, cmd) -> Result<(), &'static str>`, `enqueue_query(&self, query) -> Result<(), &'static str>` (push, drop lock, `notify_one()`), and `pub fn notifier(&self) -> Arc<Notify>`.
   - Update `recording-schedule-gateway.rs` (`83–88` and `164–169`) to call `state.schedule.enqueue_command(wrapped)` and `state.schedule.enqueue_query(query)`.
   - In `RecordingScheduleFeedbackSpool` (`recording-schedule-feedback-spool.rs`): add `notify: Arc<tokio::sync::Notify>` and `dirty: Arc<AtomicBool>` (initialized `true` so startup drains any pre-existing spooled records in Mongo!). In `persist()` (`lines 57–73`, also used by `persist_blocking`), after `insert_one` succeeds, set `self.dirty.store(true, Ordering::Release)` and call `self.notify.notify_one()`. Expose `pub fn notifier(&self) -> Arc<Notify>`, `pub fn take_dirty(&self) -> bool` (`swap(false, Ordering::AcqRel)`), and `pub fn mark_dirty(&self)` (`store(true, Ordering::Release)`).
   - Refactor `_schedule_processor` (`main.rs:2825–2915`):
     - Extract helper `expire_schedule_requests(&state_clone_schedule)` calling `state_clone_schedule.schedule.expire()` and logging timeouts.
     - Create `let mut expire_interval = tokio::time::interval(Duration::from_secs(1)); expire_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);`.
     - Loop (drain-before-park): drain up to 32 items per cycle (fair alternation `prefer_feedback` preserved). Only call `schedule_feedback_spool.next().await` when `pending_feedback.is_none()` AND `spool.take_dirty()` (if `Ok(Some(entry))`, call `spool.mark_dirty()` so draining continues until `Ok(None)`!). On spool `Err`, call `spool.mark_dirty()`, set `needs_retry_delay = true`, and break batch. On send/ack error retaining `pending_feedback`, set `needs_retry_delay = true` and break batch.
     - After batch:
       - If `needs_retry_delay`: `tokio::select!` on `schedule_notify.notified() => {}`, `spool_notify.notified() => {}`, `expire_interval.tick() => { expire_schedule_requests(&state_clone_schedule); }`, and `tokio::time::sleep(Duration::from_millis(100)) => {}`, then `continue`.
       - Else if batch hit 32 (or `schedule.queue_depth() > 0` / `pending_feedback.is_some()`): `tokio::task::yield_now().await; continue;`.
       - Else (idle): `tokio::select!` on `schedule_notify.notified() => {}`, `spool_notify.notified() => {}`, and `expire_interval.tick() => { expire_schedule_requests(&state_clone_schedule); }`.
     - Remove unconditional `sleep(10ms)` at line `2913`.
3. **Walkie `audio_stream_processor` (`main.rs:3054–3098`)**:
   - Add `walkie_notify: Arc<Notify>` to `SharedState`.
   - At `main.rs:2056–2068`, after `walkie_ingress.lock()...admit(...)` returns `Ok(())` and lock is dropped, call `shared_state_clone.walkie_notify.notify_one()`.
   - Refactor `audio_stream_processor` using the **drain-before-select** pattern (never drain inside a `select!` arm):
     - At the top of the outer `loop`, drain up to 32 frames from `walkie_ingress` (popping one frame, dropping lock, sending to Dora, recording metrics).
     - If batch hit 32 (or `walkie_ingress` still has queued frames), `tokio::task::yield_now().await; continue;`.
     - Only when empty, enter `tokio::select! { _ = metrics_interval.tick() => { expire_streams + log_metrics("periodic") }, _ = walkie_notify.notified() => {} }`.
4. **`SttBridge` (`stt_bridge.rs`) + `_stt_transport_processor` (`main.rs:3102–3134`)**:
   - Add `notify: Arc<tokio::sync::Notify>` to `SttBridge` (`SttBridge::new`); add `pub fn notifier(&self) -> Arc<Notify>`.
   - In `handle_control` and `handle_audio` (CRITICAL — `stt_ingress.rs:84–114` calls `enqueue_marked_close` pushing `Stop` before returning `Err` on malformed/queue-full frames): capture `let before_len = inner.queue.len();` under lock, invoke `stt_ingress::handle_*`, compute `let grew = inner.queue.len() > before_len;` BEFORE dropping `inner`, drop `inner`, and call `if grew { self.notify.notify_one(); }` **regardless of `Ok`/`Err`**. Apply the same `queue.len() > before_len` post-unlock notify to `close_owner` and `sweep`, and notify after unlock in `request_status`.
   - Refactor `_stt_transport_processor` (`main.rs:3102–3134`):
     - Create `let mut sweep_interval = tokio::time::interval(Duration::from_secs(1)); sweep_interval.set_missed_tick_behavior(Skip);`.
     - At top of outer `loop`, set `let mut retry_needed = false;` and `let mut drained = 0usize;`. Drain up to 32 messages from `stt_bridge.pop_message()`; on delivery failure call `stt_bridge.retry_delivery(message)`, set `retry_needed = true`, and `break` out of the batch loop.
     - After the batch loop:
       - If `retry_needed`: wait 100 ms while still servicing 1 s sweep ticks (`let retry_sleep = tokio::time::sleep(Duration::from_millis(100)); tokio::pin!(retry_sleep); loop { tokio::select! { _ = sweep_interval.tick() => { state_clone_stt.stt_bridge.sweep(); }, _ = &mut retry_sleep => break, } }`) and `continue` directly to the top of the outer drain loop — **never** fall into the idle `stt_notify.notified()` park.
       - Else if `drained == 32`: `tokio::task::yield_now().await; continue;`.
       - Else (drained empty, no retry): `tokio::select! { _ = sweep_interval.tick() => { state_clone_stt.stt_bridge.sweep(); }, _ = stt_notify.notified() => {} }`.
     - Remove `sleep(5ms)` at line `3132`.
   - Add deterministic unit/behavior tests (in `stt_bridge/tests` or `main.rs` tests):
     - `SttBridge`: malformed audio frame and queue-full frame that return `Err` still notify `SttBridge::notifier()`, allowing immediate delivery of the queued `BrowserControlOutput::Stop` without any further input.
     - STT retry loop helper/behavior: failed delivery re-enters drain and retries within ~100 ms without a new `notify_one()`.

### `web-bridge-event-loop-recv-async`

1. In `common/web_bridge/src/main.rs` (`lines 3245–4668`):
   - Replace `loop { if let Some(event) = events.recv() { match event { ... } } tokio::time::sleep(Duration::from_millis(10)).await; }` with `while let Some(event) = events.recv_async().await { match event { ... } }`.
   - Confirm zero `std::sync::MutexGuard` variables are live across `events.recv_async().await` (all locks inside `match event` are scoped to the match arm and dropped before the next iteration).
   - Remove the per-event `tokio::time::sleep(Duration::from_millis(10)).await` at line `4667`.
2. Update task handles & cleanup (`lines 2735–3205`, `4670–4676`): rename `_recording_processor`, `_schedule_processor`, `_tracking_command_processor`, `_tts_command_processor`, `_stt_transport_processor`, `_fleet_subscription_processor`, `_fleet_select_processor` (removing leading underscores) and `.abort()` all of them during shutdown alongside `socketio_handle`, `arm_command_processor`, `rover_command_processor`, `audio_stream_processor`, and `targeted_media_control_processor`.
3. Add `#[tokio::test]` tests covering:
   - `RecordingState` push + notify wakeup and idle non-spin.
   - `SttBridge` `request_status()` / `handle_control()` notify wakeup.
   - `RecordingScheduleState` `enqueue_command`/`enqueue_query` notify wakeup.
4. Confirm with grep that zero idle 5 ms / 10 ms `tokio::time::sleep` loops remain in `common/web_bridge/src/main.rs` (only 100 ms error-retry backoffs, 1 s/5 s/60 s periodic intervals, and the preserved `5874` `std::thread::sleep(10ms)` durable-stop wait).

## Todo List

```evcrate-tasks
[
  {
    "id": "web-bridge-notify-command-queues",
    "title": "Replace 10ms sleep-poll in 7 web_bridge command queue loops with tokio::sync::Notify",
    "blocked_by": [
      "orchestra-keepalive-timer"
    ],
    "allowed_files": [
      "common/web_bridge/src/main.rs"
    ],
    "constraints": [
      "Keep existing Mutex<Vec<...>> queues and public fields; do not rewrite to mpsc.",
      "Always release MutexGuard before calling notify_one(), locking node_handle, or awaiting.",
      "Use drain-before-park invariant (never park while queue non-empty): bounded drain batch (32) + yield_now() before awaiting notified().",
      "Strict serial order on common/web_bridge/src/main.rs: blocked by orchestra-keepalive-timer.",
      "Approval-gated verification: do not run cargo commands without explicit user approval."
    ],
    "acceptance": [
      "All 7 command loops (arm, rover, targeted_media_control, tracking, tts, fleet_subscription, fleet_select) wake via Notify with zero 10ms idle sleep.",
      "Every push site for all 7 queues (including session/idle sweep media demand releases and apply_fleet_select) calls notify_one() after lock release.",
      "Tokio unit test proves prompt wakeup on push, no lost wakeup on pre-await permit, and zero idle spin."
    ],
    "verification": [
      "Approval-gated: cargo test -p web_bridge",
      "Approval-gated: cargo clippy -p web_bridge --all-targets -- -D warnings",
      "Approval-gated: cargo fmt --all -- --check"
    ]
  },
  {
    "id": "web-bridge-notify-media-recording-loops",
    "title": "Convert recording, schedule, walkie audio, and STT transport loops to Notify + intervals",
    "blocked_by": [
      "web-bridge-notify-command-queues"
    ],
    "allowed_files": [
      "common/web_bridge/src/main.rs",
      "common/web_bridge/src/recording-socket.rs",
      "common/web_bridge/src/recording-schedule-queues.rs",
      "common/web_bridge/src/recording-schedule-gateway.rs",
      "common/web_bridge/src/recording-schedule-feedback-spool.rs",
      "common/web_bridge/src/stt_bridge.rs"
    ],
    "constraints": [
      "Preserve bounded admission (enqueue_command returning Err when full), WalkieIngress 40ms budget, and SttBridge ordered delivery/retry.",
      "Apply drain-before-park invariant to all 4 loops (never park in notified()/select! while any queue or pending retry is non-empty); drain walkie frames at loop top before select!.",
      "SttBridge must compute queue-grew under lock and call notify_one() after lock drop regardless of Ok/Err (covering stt_ingress.rs:84-114 Err-path Stop enqueues).",
      "_stt_transport_processor must re-enter drain after the 100ms delivery-failure wait (retry_needed / continue) and never fall into idle notified() park; _schedule_processor must run schedule.expire() on expire_interval.tick() in BOTH retry and idle select! branches.",
      "Leave main.rs:5874 std::thread::sleep(10ms) durable manual stop backpressure wait untouched.",
      "Startup must drain any pre-existing Mongo feedback spool records before parking on Notify.",
      "Never hold std::sync::MutexGuard across .await; update the 3 RecordingScheduleState test struct literals in recording-schedule-queues.rs.",
      "Approval-gated verification: do not run cargo commands without explicit user approval."
    ],
    "acceptance": [
      "_recording_processor, _schedule_processor, audio_stream_processor, and _stt_transport_processor contain zero 5ms or 10ms idle sleep polling and obey the drain-before-park invariant.",
      "_schedule_processor runs expire() on a 1s interval in both retry and idle select! branches, only queries Mongo on startup/notify/retry, and retries pending_feedback/spool errors at 100ms only when active.",
      "audio_stream_processor drains up to 32 walkie frames at loop top (yielding if full/non-empty) and only parks in select!{metrics_interval, walkie_notify} when empty.",
      "_stt_transport_processor keeps its 1s sweep interval, retries failed deliveries within ~100ms without a new notify, and SttBridge notifies on Err-path Stop enqueues (unit-tested for both behaviors).",
      "All existing web_bridge unit tests pass."
    ],
    "verification": [
      "Approval-gated: cargo test -p web_bridge",
      "Approval-gated: cargo clippy -p web_bridge --all-targets -- -D warnings",
      "Approval-gated: cargo fmt --all -- --check"
    ]
  },
  {
    "id": "web-bridge-event-loop-recv-async",
    "title": "Switch web_bridge main Dora event loop to events.recv_async().await and clean up task aborts",
    "blocked_by": [
      "web-bridge-notify-media-recording-loops"
    ],
    "allowed_files": [
      "common/web_bridge/src/main.rs"
    ],
    "constraints": [
      "Do not hold any std::sync::MutexGuard across events.recv_async().await.",
      "Preserve Event::Stop shutdown telemetry and media-demand release behavior.",
      "Leave main.rs:5874 std::thread::sleep(10ms) untouched.",
      "Approval-gated verification: do not run cargo commands without explicit user approval."
    ],
    "acceptance": [
      "Main loop uses while let Some(event) = events.recv_async().await with no per-event 10ms sleep and exits cleanly when EventStream closes.",
      "All background command/media/recording/schedule/STT/fleet processor tasks are aborted on shutdown.",
      "Unit tests verify RecordingState, RecordingScheduleState, and SttBridge Notify wakeups and idle non-spin.",
      "Zero idle 5ms/10ms tokio::time::sleep polls remain in common/web_bridge/src/main.rs."
    ],
    "verification": [
      "Approval-gated: cargo test -p web_bridge",
      "Approval-gated: cargo clippy -p web_bridge --all-targets -- -D warnings",
      "Approval-gated: cargo fmt --all -- --check",
      "Approval-gated (Phase 06 runtime acceptance): pidstat -w -t -p <pid> 10 1 before vs after confirming idle wakeups drop near 0."
    ]
  }
]
```

- [x] <!-- evcrate-task:web-bridge-notify-command-queues --> Replace 10ms sleep-poll in 7 web_bridge command queue loops with tokio::sync::Notify
- [x] <!-- evcrate-task:web-bridge-notify-media-recording-loops --> Convert recording, schedule, walkie audio, and STT transport loops to Notify + intervals
- [x] <!-- evcrate-task:web-bridge-event-loop-recv-async --> Switch web_bridge main Dora event loop to events.recv_async().await and clean up task aborts

## Success Criteria

- All `cargo test -p web_bridge`, clippy, and fmt checks pass once approved.
- Runtime `pidstat -w -t` check in Phase 06 shows idle context switches dropping dramatically (near 0/s at idle; actual values recorded only after live measurement).

## Risk Assessment & Security Considerations

- **Lost wakeup**: Prevented by `tokio::sync::Notify::notify_one()` stored permit semantics + drain-until-empty loop before `.await`.
- **Task starvation under burst**: Prevented by `QUEUE_DRAIN_BATCH_LIMIT = 32` + `tokio::task::yield_now().await`.
- **Deadlock / `!Send` future**: Prevented by dropping every `std::sync::MutexGuard` before `.await` and before acquiring `node_handle.lock()`.
- **Mongo spool recovery after crash**: Prevented by initializing `RecordingScheduleFeedbackSpool::dirty = AtomicBool::new(true)` so startup always runs an initial drain before parking.
- **Cross-plan overlap**: `plans/260326-0157-web-bridge-auth-improvements` and `plans/260916-1358-recording-duration-limit-deadlock-fix` overlap on `web_bridge`; serialize execution.
- **Rollback**: Each of the 3 sequential commits can be cleanly reverted individually or as a group.

## Next Steps

- `web-bridge-event-loop-recv-async` unblocks Phase 06 (`runtime-acceptance-verification`).
