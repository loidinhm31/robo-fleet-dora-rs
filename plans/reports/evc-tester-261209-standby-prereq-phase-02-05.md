# Tester report: standby prereq fixes, phases 01-05

**Overall: FAIL.** All tests green, fmt green, bash self-test 7/7. Mandated clippy gate fails on pre-existing lints only (0 new diagnostics). Probe 7 confirms a real symlink-guard bypass in `prune-dora-out.sh`.

## 1. Request / authority

- Op: `run` (code-validation). Scope: `88101e6..4a6ed6c`, branch `feat/standby-prereq-fixes`, `/home/loidinh/WS/robo-fleet-dora-rs`.
- Plan: `plans/261209-0239-standby-prereq-fixes/phase-01..05`.
- Authority used: cargo test/clippy/fmt, bash self-test, temp-dir probe with `--dry-run`.
- Not run: dora, docker, make, prune on any real dir, live hardware, phase 06 runtime checks.
- No source/test/CI edits. No commits. docs worker's `CLAUDE.md` edit ignored.
- Env: Debian 13, Linux 6.12, 16 cores, bash, stable rustc.
- Probe 7 set `DORA_BIN=/nonexistent/dora`. Self-test always sets `DORA_BIN`. No real `dora` invoked.

## 2. Execution log

| # | Command (cwd repo root) | Exit | Result |
|---|---|---|---|
| 0 | `git diff --name-only 88101e6~1..HEAD -- robo_rover_lib` | 0 | empty (no robo_rover_lib changes in range; crate lives at `robo_rover_lib/`) |
| 1a | `cargo test -p rover_controller` | 0 | 7 passed / 0 failed / 0 ignored |
| 1b | `cargo test -p audio_capture` | 0 | 24 passed / 0 failed / 0 ignored |
| 1c | `cargo test -p web_bridge` | 0 | 128 passed / 0 failed / 0 ignored (2.48 s) |
| 2 | `cargo test -p web_bridge` x4, unloaded | 0,0,0,0 | 128/0/0 each, 2.23-2.28 s |
| 2 | `cargo test -p web_bridge`, under load | 0 | 128/0/0, **16.44 s** (7x slower). Load = 16 busy-loop `sh` burners + 60x loop of the rover_controller and audio_capture test binaries run directly |
| 3 | `cargo fmt --all -- --check` | 0 | clean |
| 4a | `cargo clippy -p rover_controller -p audio_capture -p web_bridge --all-targets -- -D warnings` | **101** | aborted at `robo_rover_lib` (9 pre-existing errors). Never reached our crates |
| 4b | same + `--no-deps` | **101** | 12 unique web_bridge diagnostics, 1 audio_capture. All pre-existing (see §3) |
| 4c | `cargo clippy -p rover_controller --all-targets --no-deps -- -D warnings` | 0 | clean (run separately because 4b aborted "waiting for other jobs") |
| 5a | `bash -n scripts/prune-dora-out.sh` | 0 | |
| 5b | `bash -n scripts/tests/prune-dora-out-test.sh` | 0 | |
| 5c | `bash scripts/tests/prune-dora-out-test.sh` | 0 | 7/7 PASS, 0 fail, 0 skipped |
| 7 | probe, §6 | 1 / 0 | see §6 |

Logs: `/tmp/claude-1000/s/145310793220/scratchpad/` (`test-*.log`, `flaky-*.log`, `clippy-*.log`, `prune-selftest.log`, `chain-summary.txt`).

## 3. Clippy attribution (`--no-deps`)

- **New diagnostics: 0.**
- Method: each diagnostic's line was blamed (`git blame -L`). Every blamed commit predates `88101e6`. File-touched-in-range was checked too.

| Location | Lint | Blame commit |
|---|---|---|
| common/web_bridge/src/main.rs:31 | redundant import | 845a9053 |
| common/web_bridge/src/main.rs:1694 | needless return | 14a35a0f |
| common/web_bridge/src/main.rs:1828 | useless vec! | d19f9ec4 |
| common/web_bridge/src/main.rs:4764 | manual Option::map | a8b4bb98 |
| common/web_bridge/src/main.rs:4857 | manual Option::map | 973a29c1 |
| common/web_bridge/src/main.rs:4872 | items after test module | 16fca25b |
| common/web_bridge/src/recording-socket.rs:64 | items after test module | 14a35a0f |
| common/web_bridge/src/audio_counters.rs:279 | same-type cast | 53bf3331 (file untouched in range) |
| common/web_bridge/src/security.rs:23,65,102 | very complex type x3 | 673e477f (file untouched) |
| common/web_bridge/src/walkie-audio-protocol.rs:111 | chunks_exact const | 6fc834f8 (file untouched) |
| rover-kiwi/audio_capture/src/main.rs:885 | is_multiple_of | 77facb46 |

- Pre-existing, outside range: `robo_rover_lib` (9 errors, files untouched in range) blocks the `--all-targets` gate. `Cargo.toml` manifest warning (unused `image`) also pre-existing.
- Conclusion: phase 01-05 `-D warnings` gates cannot pass until pre-existing debt is fixed or the gate is waived. Not a regression from this range.

## 4. Flakiness

- 5 extra `cargo test -p web_bridge` runs: **5/5 green** (4 unloaded, 1 loaded).
- Loaded run passed but took 16.44 s vs 2.3 s. The `<50 ms` wake assertions have margin under this load, though the load was heavy and not measured as a percentage.
- No retries needed. No failures in any run.

## 5. Acceptance mapping (phases 01-05)

Legend: ✅ tested through production code · ⚠️ partial or weak · ❌ no test (inspection or runtime only).

**Phase 01 (rover_controller, 7 tests)**
- ✅ Aged servo dropped; manual drive and Stop win → `stale_servo_releases_manual_drive_and_stop`, `stale_servo_without_manual_selects_nothing` (call production `select_command`).
- ✅ Fresh servo beats Normal; resumes after expiry → `fresh_servo_beats_normal_manual`, `fresh_servo_wins_again_after_expiry`.
- ✅ 499/500 ms boundary → `servo_expires_exactly_at_timeout`.
- ⚠️ Invalid env fallback → `servo_timeout_parsing_falls_back_to_default` tests the parser only. The `std::env::var` wiring in `main()` is untested.
- ❌ **`Event::Stop` best-effort Stop, log on error, no failed exit** → `send_shutdown_stop` has no seam for `DoraNode`; untested. Plausible wrong impl (return Err or skip send) passes all tests.

**Phase 02 (audio_capture, 24 tests; 6 new in `stream_recovery.rs`)**
- ✅ `StreamFaultSignal` counts all errors, logs first only → `fault_signal_logs_once_and_counts_all_errors`.
- ✅ Summary ≤1 per 5 s with accumulated count; first-fault seeding → `error_summary_limiter_seeds_first_fault_and_rate_limits_summaries`.
- ✅ Backoff table `[1,2,4,8,16,30]`, startup and post-fault paths → `rebuild_backoff_startup_*`, `rebuild_backoff_post_fault_*`.
- ✅ Unavailable flag once at 5; 30 s steady retry → pure flag and table tests.
- ✅ Healthy reset only after 5 s (4.9 s vs 5 s boundary) → `rebuild_backoff_resets_only_after_five_seconds_of_healthy_capture`.
- ✅ Stop cancels pending rebuild (pure) → `rebuild_backoff_cancel_clears_pending_and_resets_state`.
- ❌ **Tick ordering: drop `Stream` before `take_error_count()`, ≤50 ms spin** → `main.rs` tick branch (~L133-160). No test. Reversing the order passes all 24.
- ❌ **Start/Stop wiring**: `apply_audio_stream_action` (`stream_wanted`, `rebuild_backoff.cancel`, probe reinit on Start) → no test.
- ❌ **Per-stream `StreamFaultSignal` isolates late callbacks from a dropped stream** (success criterion) → only single-instance tested.
- ❌ Wiring of `observe_healthy` / `on_stream_opened` in the loop → no test.
- ❌ "Node stays alive when device unavailable" → inspection only.

**Phase 03 (orchestra YAML + web_bridge arm)**
- ✅ YAML declares `power_keepalive: {source: dora/timer/millis/60000, queue_size: 1}` on web-bridge. Verified by PyYAML parse (static; no automated test).
- ✅ Explicit match arm, trace level only → `common/web_bridge/src/main.rs:4640-4641` (static).
- ✅ web_bridge builds and existing tests pass → 128/128.
- ❌ "No Unhandled dora input warning over >180 s" → phase 06 runtime, not run (dora not approved).

**Phase 04 (prune script, self-test, Makefile)**
- ✅ Invalid `--keep` (0, -1, abc, "", bare) → test 1.
- ✅ `--dry-run` no-op → test 2.
- ✅ Newest-N by mtime; order-sensitive (name sort would fail) → test 3.
- ✅ Uppercase running UUID preserved → test 3 (fake dora emits uppercase).
- ✅ Empty out/ → test 4. Non-UUID dir, regular-file UUID, child symlink non-traversal → test 3.
- ✅ Unavailable dora fallback → test 7.
- ⚠️ Symlinked target rejection → test 5 covers `link` and `link/` only. **`link//` bypasses it (§6, defect).**
- ❌ Protected-dir refusal (`/`, repo root; script L107) → no test.
- ❌ Default `--keep 10` and default out dirs → never exercised (every test passes `--keep` and a dir).
- ❌ Makefile `prune-dora-logs`, `KEEP`/`DRY_RUN`, `make help` → static only (Makefile hunk reads correctly). `make` not run (not approved).

**Phase 05 (web_bridge event-driven loops)**
- ✅ Command queue prompt wake, pre-await permit, zero idle spin → `command_queue_notify_wakes_promptly_…` (exercises real `run_notify_batch_loop`, PollCounter=1 over 100 ms).
- ✅ 7 command loops wired to `run_notify_batch_loop` → `main.rs:3134, 3150, 3168, 3186, 3202, 3284, 3325` (static). Per-loop notify pairing untested.
- ✅ `apply_fleet_select` and empty media controls notify correctly → `fleet_select_and_media_controls_notify_on_push_only`.
- ✅ STT transport retries failed delivery without a new notify → `stt_transport_loop_retries_failed_delivery_without_new_notify` (real `run_stt_transport_loop`; bound is 250 ms vs spec ~100 ms, see §7).
- ✅ SttBridge notifies on Err-path Stop enqueues (gap and queue-full) → `stt_bridge/tests/ingress.rs::err_path_stop_enqueues_still_notify_notifier`.
- ⚠️ RecordingState / RecordingScheduleState / SttBridge consumer wakeups → tests use an **inline copy of the loop** (§7). Only the enqueue-side notify is proven.
- ❌ `_recording_processor`, `_schedule_processor` (expire on 1 s in both branches; 100 ms retry only when active; startup spool drain via `dirty=true`) → no test. Inspection: L2917-3000 and L3001-3130 match spec.
- ❌ `audio_stream_processor` drains 32 walkie frames, parks only on `{metrics_interval, walkie_notify}` → no test (`walkie-audio-tests.rs` covers protocol only).
- ❌ Session and idle sweep media-demand releases notify the targeted-media queue → no test (`enqueue_media_controls` callers at L627, L766, L843). Named explicitly in acceptance.
- ❌ Main `recv_async` loop exits on stream close; 15 spawned tasks aborted at shutdown → inspection only (`main.rs:3361`, `4741-4755`: all 15 aborted).
- ✅ No 5/10 ms idle sleeps left. Remaining sleeps: 100 ms retry waits, 60 s/1 s sweep intervals, and the pre-existing 10 ms durable-stop wait at `main.rs:6370` (formerly 5874), preserved.

## 6. Probe 7 (requested): symlink target with trailing slashes

Fixture in `mktemp -d` (`/tmp/prune-probe-*`): `real/` with 3 UUID dirs, `link -> real`. Command: `DORA_BIN=/nonexistent/dora scripts/prune-dora-out.sh --keep 1 --dry-run <target>`.

| target | exit | output |
|---|---|---|
| `link` | 1 | `Error: target must be a real directory, not a symlink…` (rejected) |
| `link/` | 1 | same (rejected) |
| **`link//`** | **0** | `[dry-run] prune …/real/…002`, `…/real/…001`; `out_dir=…/real kept=1 … pruned=2 dry_run=1` (**accepted**) |
| **`link///`** | **0** | same (**accepted**) |
| control `real//` | 0 | same as real dir |

- Root cause: `clean_target="${target%/}"` (L93) strips one slash only. `-L "link//"` follows the symlink, so L101 passes. `realpath` then resolves to `real/`.
- Impact: the stated guard (symlink target rejected) is bypassed. A non-dry run would delete UUID children of the symlink's target. Operator-supplied path only, so not remote-exploitable. Still a violated invariant.
- Not run for real. Fixtures removed.
- Self-test does not cover this (test 5 uses `link` and `link/` only). Fix that only handles one more slash would still pass test 5.

## 7. Tests that would still pass if behaviour broke

1. **`recording_state_notify_wakes_…`, `recording_schedule_state_notify_wakes_…`, `stt_bridge_request_status_…`**: consumer is a test-local copy of the loop. Reverting `_recording_processor` or `_schedule_processor` to 10 ms polling, or breaking drain-before-park, leaves all three green. Only the producer notify (`enqueue_*`, `request_status`, `handle_control`) is exercised.
2. **`stt_transport_loop_retries…`**: asserts `timeout(250 ms)`. Spec says ~100 ms. A retry at ~240 ms passes.
3. **`command_queue_notify_wakes…`**: proves the generic helper. Swapping the notify `Arc` between two of the seven loops passes.
4. **Tick ordering (audio)**: `take_error_count()` before `drop(stream)` passes all 24 tests.
5. **Event::Stop (rover)**: removing the Stop send entirely passes all 7 tests.
6. **Prune test 5**: a fix that strips one more slash passes; `//` stays open.
7. **`fleet_select…`**: checks notify presence only, not notify-after-unlock (ordering not observable without a concurrency test).

## 8. Missing-test priority

1. Prune: double-slash symlink (defect, §6). Add a `link//` fixture to test 5.
2. Prune: protected-dir refusal for `/` and repo root.
3. Audio: unit-test the tick ordering and Start/Stop wiring by extracting a small state machine, or accept inspection-only and say so.
4. web_bridge: recording/schedule/walkie/STT processors. Extract the loop body to a fn and drive the production one, instead of inline copies (§7.1).
5. rover: `send_shutdown_stop` behind a small trait seam, to test send-error logging and no-Err exit.
6. web_bridge: sweep-path media-release notifies (§5).
7. Tighten the STT retry bound from 250 ms toward spec (~100 ms, with CI slack).

## 9. Risks and observations (not test failures)

- **Lazy servo expiry (rover):** expiry only runs on incoming events (no tick). A silent servo with no manual traffic leaves the last servo velocity as the processed output. `CLAUDE.md` L169 documents this as intended. Whether the motor node has its own watchdog is unknown (see §10).
- **Clippy:** `robo_rover_lib` (9 errors) blocks the `--all-targets` gate. Debt predates this range.
- **Diff size:** `common/web_bridge/src/main.rs` shows +3712/−3712 raw, +934/−438 ignoring whitespace. Most churn is re-indentation. Review burden is high.
- **Makefile:** `make clean` help line appears as a `-`/`+` pair with identical visible text (diff `88101e6~1..4a6ed6c`). Likely whitespace or EOL only. Not byte-checked. Nit.
- **Audio startup:** `rover-kiwi/audio_capture/src/main.rs:109` calls `rebuild_backoff.on_rebuild_failure(...)` as a statement, discarding its bool return. Post-fault path (L492) uses it. Whether the startup failure should count toward the 5-failure "unavailable" threshold is unclear (see §10).

## 10. Unresolved questions

1. Should the pre-existing clippy debt (robo_rover_lib 9 errors, plus 12 web_bridge and 1 audio_capture lints) be fixed before merge, or is the `-D warnings` gate waived for this branch?
2. Does the downstream motor/rover node have a watchdog that stops motion when the processed command stops refreshing? If not, lazy servo expiry can leave the rover moving on the last servo velocity.
3. Should the initial startup open failure count as failed rebuild #1 of the 5? The spec wording is ambiguous.
4. Phase 06 runtime checks (>180 s keepalive with zero Unhandled warnings, pidstat, prune on real out/ dirs, `make help`) remain unexecuted pending dora/make approval.
5. Route for fixes: §6 defect → `/evc-cmd-fix-x-test` (or debug pipeline). Retest scope: prune self-test plus new `link//` fixture.
