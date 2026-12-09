# Code Review Cycle 2: Standby Prerequisite Fixes (Phases 02–05 + Phase 06 Docs)

**Score: 9/10** · **Critical: 0** · **Warnings: 0** · **Suggestions: 3** · **Verdict: Approve (all 6 cycle-1 warnings closed; Phase 06 live runtime checks still pending)**

## Scope

- **Commit range**: `1ba8d03..9d595fb` (3 commits on `feat/standby-prereq-fixes`) + uncommitted `git diff -- CLAUDE.md`
  - `dd25338` `fix(audio-capture): log actual scheduled retry delay on unavailable paths`
  - `6678b25` `fix(web-bridge): notify SttBridge close_owner and sweep from explicit stop push flag`
  - `9d595fb` `fix(web-bridge): extract processor loops and fix schedule_processor bugs`
- **Prior cycle**: `plans/reports/evc-code-reviewer-261209-0927-standby-prereq-impl-review.md` (8/10, 6 warnings)
- **Plan**: `plans/261209-0239-standby-prereq-fixes/plan.md` (read-only; not modified)
- **Out of scope**: `models/scripts/setup-models.sh`, untracked plans/scripts, `.env` (not read)
- **Files reviewed (9)**:
  - `rover-kiwi/audio_capture/src/main.rs`
  - `rover-kiwi/audio_capture/src/stream_recovery.rs`
  - `common/web_bridge/src/stt_bridge.rs`
  - `common/web_bridge/src/stt_ingress.rs`
  - `common/web_bridge/src/stt_bridge/tests/lifecycle.rs`
  - `common/web_bridge/src/recording-processor-loops.rs` *(new, 262 LOC)*
  - `common/web_bridge/src/recording-schedule-queues.rs`
  - `common/web_bridge/src/main.rs`
  - `CLAUDE.md` *(uncommitted diff)*
  - *(Context-only reads: `common/web_bridge/src/recording-schedule-feedback-spool.rs`, `git show 88101e6:common/web_bridge/src/main.rs`)*

## Overall Assessment

All 6 Cycle-1 warnings are genuinely closed with targeted regression tests and zero new critical or warning-level defects. Extraction of `run_recording_processor_loop` and `run_schedule_processor_loop` into `common/web_bridge/src/recording-processor-loops.rs` preserves production behavior 1:1 (queue priority order, stale `ScheduledCommandGuard` discard + demand release, Dora output IDs, `BinaryArray` encoding, `dirty` flag/crash-recovery drain, lock-free `.await` discipline, batch limit `32` + `yield_now`) while trimming ~170 lines from `common/web_bridge/src/main.rs` and replacing all 3 inline-copy tests with production-loop coverage. `CLAUDE.md` diff accurately documents `prune-dora-logs` and `CommandPriority` (`Emergency (4)`..`Low (1)`, `SERVO_COMMAND_TIMEOUT_MS` 500 ms arrival-triggered expiry). Security/performance clean: zero unsafe code, zero dynamic dispatch/heap-boxed futures, zero locks held across `.await`.

## Cycle-1 Warning Closure Status (6/6 Closed)

| # | Cycle-1 Warning | Status | Verification Evidence |
|---|---|---|---|
| 1 | `schedule_processor` drops popped command/query when `prefer_feedback && feedback.is_some()` | **Closed** | `common/web_bridge/src/recording-processor-loops.rs:172-185` guards dequeue with `if prefer_feedback && feedback.is_some() { None } else { ... }`; tested by `schedule_processor_does_not_drop_request_when_sending_feedback_and_alternates_fairly` (`common/web_bridge/src/main.rs:6073-6193`). |
| 2 | Audio startup/`Start` failure #5 logs hardcoded `retry_secs = 30` when delay is `16 s` | **Closed** | `RebuildBackoff::on_rebuild_failure` returns `(bool, Duration)` (`rover-kiwi/audio_capture/src/stream_recovery.rs:66-81`); `record_startup_open_failure` (`rover-kiwi/audio_capture/src/main.rs:457-469`) and `open_input_stream_with` (`L534-547`) log `retry_delay.as_secs()`; verified in `stream_recovery.rs:193-234` and `audio_capture/src/main.rs:1181-1351`. |
| 3 | `SttBridge::close_owner`/`sweep` use net `queue.len() > before_len` instead of push flag | **Closed** | `enqueue_marked_close` returns `bool` (`common/web_bridge/src/stt_ingress.rs:122-143`); `close_owner` (`stt_bridge.rs:103-123`) and `sweep` (`stt_bridge.rs:125-156`) OR `pushed_stop` across iterations and notify post-unlock iff `pushed_stop`. Single-stream `handle_control`/`handle_audio` (`stt_bridge.rs:65-100`) remain exact. Tested in `stt_bridge/tests/lifecycle.rs:115-185` (net shrink `2 -> 1`). |
| 4 | Defensive `pending_feedback` serialization-error path tight-spins (`yield_now`) | **Closed** | `common/web_bridge/src/recording-processor-loops.rs:200-205` sets `needs_retry_delay = true`, routing through the 100 ms `retry_sleep` (`L234-245`). |
| 5 | `schedule_processor` retry delay wakes early on `schedule_notify`/`spool_notify` | **Closed** | `common/web_bridge/src/recording-processor-loops.rs:234-245` uses pinned 100 ms `retry_sleep` servicing only `expire_interval.tick()` (matching `run_stt_transport_loop` at `main.rs:330-340`); tested by `schedule_processor_retry_pause_ignores_notifies_and_services_expiry` (`main.rs:6196-6241`). |
| 6 | Three Phase 05 tests use inline loop copies + missing `release_browser_media_demand` notify test | **Closed** | `main.rs:5764-5996` now exercise production `run_recording_processor_loop`, `run_schedule_processor_loop`, and `run_stt_transport_loop`; `release_browser_media_demand_notifies_only_when_transitions_occur` (`main.rs:5999-6070`) verifies both transition and no-transition paths. |

## Extraction Fidelity Check (`recording-processor-loops.rs`)

- **`run_recording_processor_loop`** (`recording-processor-loops.rs:72-131`, wired `main.rs:2912-2936`): Preserves exact dequeue priority (`command -> clip_query -> playback_query -> delete_query`), `ScheduledCommandGuard` liveness/expiry check + `enqueue_recording_demand(..., false)` discard, all 4 `RecordingDoraMessage` -> Dora output mappings, `QUEUE_DRAIN_BATCH_LIMIT` (`32`), and `has_queued_work()` park guard.
- **`run_schedule_processor_loop`** (`recording-processor-loops.rs:133-262`, wired `main.rs:2942-2961`): Preserves `ScheduleOutputKind` -> Dora output mapping, `BinaryArray` send + error handling, `expire_schedule_requests` (moved from `main.rs:295-304` to `recording-processor-loops.rs:61-70`) on 1 s `MissedTickBehavior::Skip` interval, `dirty` flag startup drain + re-mark-until-`Ok(None)` protocol, and `ScheduleFeedbackSpool` RPITIT delegation (`L35-59`) with exact error stringification.

## Critical Issues

None (0).

## Warnings

None (0).

## Suggestions (3)

1. **Simplify `audio_capture` test seam opportunistically** — `rover-kiwi/audio_capture/src/main.rs:472-637,1181-1351`: Two 11-arg `_with<F>` wrapper pairs (`#[allow(clippy::too_many_arguments)]`) + 171-line custom `tracing::Subscriber` test is heavier than needed for a 1-line hardcoded-constant bug (a ~15-line `log_open_stream_failure` helper would have sufficed). Zero runtime cost; keep for merge, simplify if touched later.
2. **Consider paused Tokio clock for retry-pause test** — `common/web_bridge/src/main.rs:6196-6241` (and idle-baseline tests `L5875-5886,5960-5971`): Uses real-time `10ms`/`45ms`/`80ms` sleeps against a `100ms` retry pause (`25ms` TTL). Clean across 31/31 runs, but under severe host CPU starvation an oversleep past 100 ms before `L6225` could flake; `#[tokio::test(start_paused = true)]` + `tokio::time::advance` would make it deterministic and instant.
3. **Commit `CLAUDE.md` and reconcile plan progress** — `CLAUDE.md:111-120,167-173` (uncommitted, clean/accurate; pre-existing mixed CRLF/LF) and `plans/261209-0239-standby-prereq-fixes/plan.md:19,27-31` (`Pending` / `0/9` until Phase 06 runtime verification completes).

## Specific Questions (a–b)

### a. Persistent feedback delivery / spool acknowledgement failure: starvation, comparison vs before, fix warranted now?

- **Are schedule commands/queries starved until they expire?** **Yes.**
  - `prefer_feedback` starts `true` (`common/web_bridge/src/recording-processor-loops.rs:147`).
  - When `feedback` is `Some` (held in `pending_feedback`), `L172` (`if prefer_feedback && feedback.is_some() { None }`) skips `schedule.next_command()`/`next_query()`.
  - On `deliver(Feedback)` error (`L224-231`) OR `spool.acknowledge(&feedback.id)` error (`L215-220`), both branches retain `pending_feedback`, set `needs_retry_delay = true`, and `break` **before** `L222` (`prefer_feedback = !is_feedback`).
  - After the 100 ms `retry_sleep` (`L234-245`), `pending_feedback.take()` restores `feedback = Some(...)` with `prefer_feedback` still `true`, so requests remain queued until recovery or `expire_interval` removes their `pending` entry (15 s default TTL, `recording-schedule-queues.rs:14,217-235`; `next_command`/`next_query` drop expired items via `is_live()` at `L181-199`).
  - *(On `spool.next()` error, `L162-167` pauses schedule delivery intentionally, identical to `88101e6:2845-2849`.)*
- **Is that worse than before?** **No overall — strictly better on `deliver` failure, safer/consistent on `acknowledge` failure:**
  - **`deliver` failing (Dora error)**: Strictly **better** than `88101e6` (`main.rs:2852-2907`) and `1ba8d03`. In `88101e6`, `sent == false` also kept `prefer_feedback == true` (`L2905-2907`) **and** unconditionally popped and silently dropped a live request every 10 ms (`L2852-2870`). In `9d595fb`, requests stay queued and survive transient Dora blips (<15 s). Furthermore, all 3 outputs share `node_clone_schedule` (`main.rs:2953-2959`); flipping `prefer_feedback = false` on `deliver` error would actively **lose** commands/queries because `L226` only retains `is_feedback` on `deliver` `Err`.
  - **`deliver` succeeding, `spool.acknowledge` failing (Mongo delete error)**: Subtle liveness change vs `88101e6` — in `88101e6:2886,2896-2907`, `sent` was `true` so `L2906` still flipped `prefer_feedback = false`, letting 50% of requests through while the pre-existing drop bug destroyed the other 50% (and `1ba8d03` already skipped `prefer_feedback` flip on ack error while dropping 100%). In `9d595fb`, 0% are dropped; pausing requests while Mongo `acknowledge` fails matches the existing Mongo `spool.next()` outage contract (`L164`: `"pausing schedule delivery"`), and the downstream `recording_scheduler` shares the same Mongo dependency.
- **Is a fix warranted now?** **No.** Keep as-is for merge. Flipping `prefer_feedback` on `deliver` failure would cause data loss (dropping commands/queries into a failing Dora output). Flipping `prefer_feedback = false` only on `acknowledge` failure is unnecessary while spool and scheduler share Mongo (if ever decoupled later, it is a 1-line addition before `break` at `L219`).

### b. Are the new test seams in `audio_capture/src/main.rs` and `web_bridge` proportionate, or over-engineered?

- **`rover-kiwi/audio_capture/src/main.rs` (`dd25338`)**: **Mildly over-engineered (marginal YAGNI), non-blocking.**
  - Adding two 11-parameter generic `_with<F>` wrapper pairs (`open_input_stream_with_backoff` -> `open_input_stream_with` at `L472-550`; `apply_audio_stream_action` -> `apply_audio_stream_action_with` at `L553-637`, adding two `#[allow(clippy::too_many_arguments)]` attributes) plus a 171-line test with a custom `tracing::Subscriber` (`L1181-1351`) is heavy for a 1-line hardcoded-constant bug (`retry_secs = 30`), especially when `stream_recovery.rs:193-234` already verifies the exact delay sequences and a ~15-line `log_open_stream_failure` helper would have tested the log formatting without duplicating two 11-arg signatures. Harmless (private, monomorphized, zero runtime overhead); no need to churn before merge.
- **`common/web_bridge/` (`9d595fb`: `recording-processor-loops.rs`, `recording-schedule-queues.rs`, `main.rs`)**: **Proportionate and well-justified.**
  - `run_recording_processor_loop<F>` (`recording-processor-loops.rs:72-131`) and `run_schedule_processor_loop<S, F>` (`L133-262`) mirror `run_stt_transport_loop` (`main.rs:301`), pull ~170 lines out of a 6,750-line `main.rs`, and eliminate 3 brittle inline-copy tests.
  - `ScheduleFeedbackSpool` (`L27-59`) uses RPITIT (`impl Future`, zero boxing/dynamic dispatch) and is genuinely required to test `run_schedule_processor_loop` — where 3 real bugs (Warnings #1/#4/#5) lived — without a live MongoDB daemon.
  - `RecordingScheduleState::for_test_with_ttl` (`recording-schedule-queues.rs:201-215`) is `#[cfg(test)]`-only (15 lines) and avoids global env-var races in parallel tests.

## Validation Commands & Results

| Command / Evidence | Exit | Result |
|---|---|---|
| `git status -s` | 0 | `CLAUDE.md` modified (in scope); `models/scripts/setup-models.sh` + untracked files out of scope |
| `git log --oneline --stat 1ba8d03..9d595fb` | 0 | 3 commits (`dd25338`, `6678b25`, `9d595fb`), 8 files changed |
| `git show dd25338`, `git show 6678b25`, `git show 9d595fb`, `git diff -- CLAUDE.md` | 0 | Full line-by-line review complete |
| `git show 88101e6:common/web_bridge/src/main.rs` (`L2825-2915`) | 0 | Verified pre-branch `schedule_processor` `sent`/`prefer_feedback` behavior for question (a) |
| Independent retest baseline (per dispatch; no rerun needed) | 0 | `web_bridge` 132/132 x31, `audio_capture` 25/25, `rover_controller` 7/7, `cargo fmt --check` clean, 0 new clippy diagnostics |

## Unresolved Questions

1. Confirm commit timing for uncommitted `CLAUDE.md` and plan status updates (`plans/261209-0239-standby-prereq-fixes/plan.md`) relative to Phase 06 approval-gated live workstation verification (Orchestra >180 s keepalive, mic unplug/rebuild, `pidstat -w -t` idle delta, real `make prune-dora-logs` + `dora list --status running -q`).
2. Confirm whether pre-existing `clippy -D warnings` debt (`robo_rover_lib` 9, `web_bridge` 12, `audio_capture` 1) remains waived for this branch.
