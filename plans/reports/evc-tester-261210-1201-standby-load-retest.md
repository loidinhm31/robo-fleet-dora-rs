# power_service standby load retest (post load-flake fix)

**Verdict: PARTIAL.** Checks 1, 2, 3, 5 PASS. Check 4 answered on current code, but "assertion removed/weakened" cannot be verified: `zenoh_link/` is untracked, no git baseline.

Tree: `feat/standby-power-service`, HEAD `9519f2f`, uncommitted. Read-only run. No source/manifest/plan edits. Only this report written.

## 1. Authority / policy

- Read: `test-principles.md`, `code-validation.md` (operation `run`).
- Env prefix on every cargo command: `CARGO_TARGET_DIR=.../target CARGO_BUILD_JOBS=8 ORT_STRATEGY=system ORT_LIB_LOCATION=.../onnxruntime-1.16.3/lib LD_LIBRARY_PATH=... timeout 600`.
- Cargo commands used: test, clippy, fmt `--check`, check. None forbidden.
- Logs: `/tmp/claude-1000/s/099699521991/scratchpad/` (`test_1.log`, `clippy.log`, `fmt.log`, `ws_check.log`, `locked_check.log`, `repeat/`).

## 2. Results

| # | Check | Command | Exit | Result |
|---|---|---|---|---|
| 1a | test | `cargo test -p power_service --no-fail-fast` | 0 | 67 lib + 10 + 2 passed, 0 failed |
| 1b | clippy | `cargo clippy -p power_service --all-targets -- -D warnings` | 0 | clean (cached "Finished", 0 warnings) |
| 1c | fmt | `cargo fmt -p power_service -- --check` | 0 | clean |
| 2a | unloaded x30 | same test cmd, loop | — | **30/30 rc=0, 0 fail** |
| 2b | 16-CPU load x30 | same test cmd, 16× `while :; do :; done` | — | **30/30 rc=0, 0 fail** |
| 3a | workspace | `cargo check --workspace --all-targets` | 0 | OK. Pre-existing warning only: unused deps `pathfinding`, `image` in `web_bridge` manifest |
| 3b | lock | `cargo check --locked -p power_service --all-targets` | 0 | OK, lock consistent with manifests |
| 3c | Cargo.lock | md5 before/after whole session | — | unchanged (`910647e1…`) |
| 5 | leftovers | `ps` for power_service / fake-dora / while-loop / cargo test | — | none. 16 busy-loop PIDs (541091–541106) confirmed dead |

Repeat tallies per binary, all runs:
- 67-test lib: 60/60 ok (wall 0.30–0.34 s, one 0.72 s).
- 10-test integration: 60/60 ok (~3.2 s each; the loaded series used the same runs).
- 2-test integration: 60/60 ok.
- Zero `panicked`, `timed out`, or `Elapsed` lines in any of 60 run logs.

Caveat on 2b: the busy-loop PIDs were recorded and killed, but liveness during each loaded run was not sampled. Load average was ~15 at end of series, so load was present.

## 3. Check 4: changed tests

### `cmd_queryable_bounds_concurrency_and_shuts_down_promptly` (`zenoh_link/pubsub.rs:1008`)

- **Concurrency bound.** Production `serve_rover_cmd_queryable` acquires the semaphore permit before spawning each handler. `on_contact()` runs in `dispatch_rover_query` inside the spawned handler, after the permit. So `active` counts admitted handlers only.
  - Test waits for `active >= 2`, then asserts no `> 2` within 80 ms, then asserts `== 2`.
  - Proves the cap at 2 with 4 queries in flight. Yes.
- **Shutdown prompt.** `cmd_task` must join within 300 ms of `shutdown_tx.send(true)` while handlers are blocked in `GateStartCtl::start`. `actor_join` must join within 300 ms after release. Production `in_flight.shutdown().await` aborts blocked handlers. Yes.
- **Weak points (not introduced by this fix as far as read):**
  - The "no 3rd handler" check is wall-clock bounded (80 ms). The final `== 2` is the stronger assertion.
  - Entry waits `let _ = entered_rx.wait_for(..)` and `let _ = active_rx.wait_for(..)` ignore `Err`. Outer 10 s timeout still catches a stall, and the count asserts still catch a wrong count.
  - Does not assert the other 2 queries were actually queued; not required for the bound claim.
- **Assertion removal/weakening:** cannot verify. `pubsub.rs` is untracked (`?? common/power_service/src/zenoh_link/`), so `git diff` has no baseline. Debugger report says all assertions and both 300 ms bounds kept. Cycle-2 report placed this test at `pubsub.rs:988`, now 1008; consistent with the added helper and watch code, but not proof.

### `param_set_fails_fast_on_non_transient_error_and_exhaustion` (`dora_ctl.rs:501`)

- `git diff` on `dora_ctl.rs` shows only the `#[tokio::test(start_paused = true)]` attribute on this fn. Its assertions are unchanged from HEAD.
- Fail-fast: 1 spec and `DoraCtlError::Cli`. Real and deterministic.
- Exhaustion: `cli.rs` uses `tokio::time::Instant` (line 11), so paused clock applies. Expected attempts at virtual t=0,5,10,15,20,25 ms, then exhausted.
  - Assertion is `specs().len() >= 2`. Weak: does not pin attempt count (6) or the "after N attempt(s)" message. Pre-existing weakness; the fix did not weaken it.
  - Retry exhaustion vs other Cli error is not distinguished beyond the variant.
- The fix removed the wall-clock flake: "elapsed > 25 ms during preemption" can no longer exhaust the window early.

### Production behaviour changes (`pubsub.rs`, `dora_ctl.rs`)

- `pubsub.rs`:
  - `spawn_rover_cmd_queryable` now delegates to new `spawn_rover_cmd_queryable_with_limit`, passing `MAX_CONCURRENT_ROVER_QUERIES` (16). Same value. Declares queryable before `tokio::spawn`.
  - `serve_rover_cmd_queryable`, `dispatch_rover_query`, shutdown path: read, not changed by this fix per debugger. No baseline to prove it.
  - Test-only: `GateStartCtl` now uses `watch`.
- `dora_ctl.rs`: `pub use cli::{DEFAULT_*}` re-export added. Not mentioned in the debugger report. Visibility-only, no behaviour change, but it is an undocumented production-surface change.
- `Cargo.toml`: `tokio` `test-util` dev-dep is the fix. The `[[bin]]`, axum, zenoh, reqwest, futures-util entries are prior uncommitted work, not this fix.
- `Cargo.lock`: diff vs HEAD shows only prior-work entries (axum, zenoh, reqwest, wasm-streams). `--locked` passes and md5 is stable, so the fix needed no lock change. `test-util` adds no crate entries.

## 4. Disposition

- Load flake: **not reproduced**. 60/60 repeat runs green, 30 of them under 16-CPU load. Prior evidence was 1/10 loaded failure. A single-run clean sample does not prove the flake is gone; the reduction in wall-clock dependence is by code reading.
- Gates: test, clippy `-D warnings`, fmt, workspace check, locked check all green.
- Partial because check 4 cannot confirm "no assertion removed" for `pubsub.rs` without a baseline.

## Unresolved questions

1. Was any assertion in `cmd_queryable_bounds_concurrency_and_shuts_down_promptly` removed or relaxed relative to the pre-fix file? Needs a pre-fix copy of `zenoh_link/pubsub.rs` (none in git; `zenoh_link/` untracked). Settle by diffing against a copy saved before the fix.
2. Was the `pub use cli::{DEFAULT_*}` re-export in `dora_ctl.rs` part of this fix or earlier work? Debugger report does not list it.
3. Loaded runs did not sample busy-loop liveness per run. If stronger evidence is wanted, re-run loaded series with `ps` sampling per run.
4. `web_bridge` manifest warns about unused `pathfinding` and `image`. Pre-existing, outside `power_service`; not investigated.
