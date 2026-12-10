# Code Review (Cycle 3 — Final): Standby Power Service Phase 02 + Phase 03

**Score:** 8.8/10  
**Recommendation:** Approve for commit (0 critical; 2 narrow warnings, 2 minor suggestions — none block Phase 02/03 acceptance).  
**Scope:** Uncommitted working tree vs HEAD `9519f2f` (`feat/standby-power-service`) — Phase 02 (`common/power_service` incl. Cycle 2 fixes + load-flake fixes) + Phase 03 (`kornia_capture`, `edge_voice`, `central_speech_recognizer`, `audio_capture`, `audio_playback`) + baseline fixes (`object_tracker`, `reid_extractor`, `Cargo.lock`). Ignored `rover-kiwi/zenoh_bridge/zenoh_config.local.json5`; Phases 04–06 out of scope.  
**Counts:** 0 critical · 2 warnings · 2 suggestions

---

## Cycle 2 Findings Fix Status (C1, W1–W3, S1–S3) & Regression Audit

| ID | Status | Evidence (`file:line`) & Regression Check |
|---|---|---|
| C1 | **Fixed** (narrow edge case -> W1) | [orchestra_reconcile.rs:45-64](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/state_machine/orchestra_reconcile.rs#L45-L64), [helpers.rs:189-202](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/state_machine/helpers.rs#L189-L202), [tests_actor.rs:784-1142](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/state_machine/tests_actor.rs#L784-L1142), [helpers.rs:367-401](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/state_machine/helpers.rs#L367-L401). Strict `<` while `Unreachable` or `Error` recovers transient transport and local STT `Error` faults on equal-timestamp heartbeats; `restore_snapshot` advances `updated_at_ms = now_ms.max(prev.saturating_add(1))` on `CycleClip -> Standby` and `Waking -> Active` (safe against overflow, no flapping on `Error` or `Standby -> Wake`). Narrow split-brain edge case on `Active -> SetStandby/SetLightSleep` lost-reply + queued heartbeat -> W1. |
| W1 | **Fixed** (bound too wide -> W2) | [types.rs:38](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/state_machine/types.rs#L38), [orchestra_helpers.rs:34-60](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/state_machine/orchestra_helpers.rs#L34-L60), [orchestra_reconcile.rs:31-41](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/state_machine/orchestra_reconcile.rs#L31-L41), [tests_actor.rs:1145-1251](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/state_machine/tests_actor.rs#L1145-L1251). Both pubsub and command-reply watermark paths reject `> now + MAX_ROVER_CLOCK_FUTURE_SKEW_MS` with `warn!`. Fixture edit in [tests_orchestra.rs:1029](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/state_machine/tests_orchestra.rs#L1029) (`9_999_999_000_000` -> `+1 h`) **legitimate**: preserves skewed `next_cycle_at_ms: Some(9_999_999_999_999)` and all assertions. 7-day window wider than needed -> W2. |
| W2 | **Fixed** | [zenoh_link.rs:36-122,202-293,420-533](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/zenoh_link.rs#L36-L122). Split into 5 action classes derived from exact Rover CLI/prune bounds + 10 s headroom: `Wake` 135 s (15+10+55+15+30+10), `SetStandby`/`StopToStandby` 75 s (55+10+10), `StartCycleClip` 55 s (15+30+10; `< 60 s` guard), `SetLightSleep` 25 s (5+10+10), `GetState`/`SetCycleInterval` 10 s. Cuts actor-stall blast radius 1.8×–5.4× for non-Wake actions; shared-actor Wake stall remains known out-of-scope. |
| W3 | **Fixed** (verified by read) | [actor.rs:114-153](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/state_machine/actor.rs#L114-L153), [drain.rs:53-110](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/state_machine/drain.rs#L53-L110). Snapshots `waking_before` from `all_rx.borrow()` **before** `drain_handle.notify_cycle_done(...)`, then short-circuits on `waking_before.or_else(|| waking_snapshot())` iff `!tx.is_closed()`. Eliminates the notify-then-borrow TOCTOU cleanly across all thread interleavings; dead-actor path still returns mailbox-closed `Err`. |
| S1 | **Fixed** | All 12 `shutdown_rx.changed()` sites break/`return None` on `res.is_err() \|\| *shutdown_rx.borrow()`: [pubsub.rs:132,153,310,402,463,561](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/zenoh_link/pubsub.rs#L132-L565), [health.rs:119](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/http_server/health.rs#L119-L123), [http_server.rs:97,260](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/http_server.rs#L260-L264), [cycle_scheduler.rs:72,141,398-430](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/orchestra_runner/cycle_scheduler.rs#L72-L145), [rover_runner.rs:318](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/rover_runner.rs#L318-L322). Audited all `watch::channel` callers: `shutdown_tx` held in `OrchestraService`/`RoverService` (and every test) until shutdown; no loop exits early, partial `start()` errors clean up instead of spinning. |
| S2 | **Fixed** | [main.rs:22-40](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/main.rs#L22-L40), [zenoh_link.rs:214-246](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/zenoh_link.rs#L214-L246). `ZenohTimeoutConfig::from_dora_bounds` wired into `OrchestraRunnerOptions` in `main.rs`. |
| S3 | **Fixed** | [shutdown_signal.rs:199](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/tests/shutdown_signal.rs#L199). Uses `.expect("dora-calls.log should exist")`; non-vacuous. |

**Load-flake fixes verified:** [pubsub.rs:25-66,705-750,1007-1142](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/zenoh_link/pubsub.rs#L25-L66) (`spawn_rover_cmd_queryable_with_limit`, level-triggered `watch` in `GateStartCtl`, Zenoh `matching_listener` sync, `active_rx` concurrency cap check, both 300 ms shutdown bounds preserved), [dora_ctl.rs:13-17,500](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/dora_ctl.rs#L500) (`#[tokio::test(start_paused = true)]`), [Cargo.toml:31](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/Cargo.toml#L31) (`tokio` `test-util` dev-dep, `Cargo.lock` consistent under `--locked`). No product regressions.

---

## Critical Issues

None.

---

## Warnings

### W1. Narrow lost-reply + queued-heartbeat race can leave Orchestra `Active` while Rover is `Standby`/`LightSleep`
- **Location:** [common/power_service/src/state_machine/orchestra_reconcile.rs:45-64,92-158](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/state_machine/orchestra_reconcile.rs#L45-L64)
- **Failure scenario:**
  1. Rover is `Active @ T1` (Orchestra watermark `T1`). Rover's 30 s `Active @ T1` heartbeat arrives right as Orchestra `PowerActor` begins `SetStandby` (or `SetLightSleep`), queueing `RoverStateReported(Active @ T1)` in the actor mailbox behind the in-flight command.
  2. `SetStandby` reaches Rover and succeeds (`Standby @ T2`, `T2 > T1`), but the Zenoh reply is lost/times out so Orchestra enters `Unreachable` (watermark remains `T1`).
  3. Actor immediately processes the already-queued `Active @ T1`; because `Unreachable` now accepts `== T1`, Orchestra transitions `Unreachable -> Active`.
  4. Subsequent `Standby @ T2` (or `LightSleep @ T2`) heartbeats from Rover are dropped at line 158 because `handle_rover_state_reported` only reconciles `Standby`/`LightSleep` from `Unreachable`, not from `Active`. Orchestra reports `Active` (`/health` 200) while Rover is stopped in `Standby` until manual operator command (and 30-min partition auto-wake never fires because Orchestra heartbeats still reach Rover). *(Reverse `Standby -> Wake` self-heals via F5 `Active` reconciliation; `Error` self-heals via line 138; no flapping.)*
- **Suggested fix:** Reconcile strictly newer (`reported.updated_at_ms > last_rover_ms`) `Standby`/`LightSleep` snapshots when `current.mode == PowerMode::Active`, OR stamp `RoverStateReported` with monotonic receipt `Instant` and reject equal-watermark `Unreachable` recovery samples received before `fail_transport` entered `Unreachable`.

### W2. `MAX_ROVER_CLOCK_FUTURE_SKEW_MS` (7 days) leaves an unnecessarily long watermark-mute window
- **Location:** [common/power_service/src/state_machine/types.rs:33-38](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/state_machine/types.rs#L33-L38), [common/power_service/src/state_machine/orchestra_helpers.rs:34-60](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/state_machine/orchestra_helpers.rs#L34-L60), [common/power_service/src/state_machine/orchestra_reconcile.rs:155-157](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/state_machine/orchestra_reconcile.rs#L155-L157)
- **Failure scenario:** Any bad Rover clock jump inside `(now, now + 7 d]` (e.g., manual clock typo +3 d later corrected by NTP) or a single spoofed sample matching `current.mode` on `:7449` silently latches `last_rover_snapshot_ms` (line 156 logs nothing), muting all F5 `PartitionAutoWake`, `Error`, and `Unreachable` reconciliation for up to 7 days until Orchestra restarts. `SystemTime::UNIX_EPOCH` is UTC (timezone-independent; only dual-boot local-RTC adds up to ±14 h) and quartz RTC drift is seconds/week, not days.
- **Suggested fix:** Tighten `MAX_ROVER_CLOCK_FUTURE_SKEW_MS` from 7 days to **24 h** (`24 * 60 * 60 * 1_000`) — covers dual-boot local-RTC ±14 h + DST + drift while cutting worst-case mute duration 7× until `boot_id + state_seq` lands in Phase 06.

---

## Suggestions

1. **Inline single-caller `run_rover_cmd_queryable_with_limit` ([pubsub.rs:69-112](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/zenoh_link/pubsub.rs#L69-L112)):** Now that the concurrency test uses `spawn_rover_cmd_queryable_with_limit`, `run_rover_cmd_queryable_with_limit` is called only by `run_rover_cmd_queryable`; inline to keep DRY/YAGNI.
2. **Document Phase 04 `web_bridge` HTTP client timeout floor ([zenoh_link.rs:94-122](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/zenoh_link.rs#L94-L122)):** Worst-case mid-cycle `Wake` can reach ~168 s (18 s drain + 135 s Rover wake + 15 s Orchestra STT `param_set`); configure Phase 04 `web_bridge` `/v1/power/cmd` client timeout ≥ 180 s.

---

## Reviewed Files

- **`common/power_service`:** [Cargo.toml](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/Cargo.toml), [src/lib.rs](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/lib.rs), [src/main.rs](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/main.rs), [src/dora_ctl.rs](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/dora_ctl.rs), [src/dora_ctl/cli.rs](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/dora_ctl/cli.rs), [src/pruner.rs](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/pruner.rs), [src/zenoh_link.rs](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/zenoh_link.rs), [src/zenoh_link/pubsub.rs](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/zenoh_link/pubsub.rs), [src/http_server.rs](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/http_server.rs), [src/http_server/health.rs](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/http_server/health.rs), [src/orchestra_runner.rs](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/orchestra_runner.rs), [src/orchestra_runner/cycle_scheduler.rs](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/orchestra_runner/cycle_scheduler.rs), [src/rover_runner.rs](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/rover_runner.rs), [src/state_machine.rs](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/src/state_machine.rs), `src/state_machine/{actor,drain,helpers,orchestra,orchestra_cycle,orchestra_helpers,orchestra_interval,orchestra_ops,orchestra_reconcile,orchestra_wake,rover,rover_helpers,rover_ops,rover_wake_clip,types,tests_actor,tests_orchestra}.rs`, [tests/service_integration.rs](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/tests/service_integration.rs), [tests/shutdown_signal.rs](file:///home/loidinh/WS/robo-fleet-dora-rs/common/power_service/tests/shutdown_signal.rs).
- **Phase 03 spot-checks (unchanged since Cycle 2):** [rover-kiwi/kornia_capture/src/power_mode.rs](file:///home/loidinh/WS/robo-fleet-dora-rs/rover-kiwi/kornia_capture/src/power_mode.rs), [rover-kiwi/edge_voice/src/power_mode.rs](file:///home/loidinh/WS/robo-fleet-dora-rs/rover-kiwi/edge_voice/src/power_mode.rs), diff stat across `orchestra/` & `rover-kiwi/`, TODO/FIXME scan (0 hits).
- **Plan & history reports:** `plans/261209-0327-standby-power-service/{plan,phase-02-zenoh-link-and-health,phase-03-node-param-update-handlers}.md`, `plans/reports/evc-code-reviewer-261210-1112-standby-phase02-03-cycle2.md`, `evc-fullstack-developer-261210-1125-review-fixes-cycle2.md`, `evc-debugger-261210-1135-queryable-load-flake.md`, `evc-tester-261210-1201-standby-load-retest.md`.

---

## Validation Commands & Results

All cargo commands prefixed with `CARGO_TARGET_DIR`, `CARGO_BUILD_JOBS=8`, `ORT_STRATEGY=system`, `ORT_LIB_LOCATION`, `LD_LIBRARY_PATH`, `timeout 600`:

1. `cargo fmt -p power_service -p central_speech_recognizer -p kornia_capture -p edge_voice -p audio_capture -p audio_playback -p object_tracker -p reid_extractor -- --check` -> **PASS** (exit 0).
2. `cargo clippy --all-targets -p power_service -p central_speech_recognizer -p kornia_capture -p edge_voice -p audio_capture -p audio_playback -p object_tracker -p reid_extractor -- -D warnings` -> **PASS** (exit 0; pre-existing manifest warning `unused dependency pathfinding` in `object_tracker/Cargo.toml:17`).
3. `cargo test --no-fail-fast -p power_service -p central_speech_recognizer -p kornia_capture -p edge_voice -p audio_capture -p audio_playback` -> **PASS** (exit 0; 268 passed, 0 failed, 3 ignored):
   - `power_service`: 67 lib + 10 `service_integration` + 2 `shutdown_signal` = 79 passed
   - `central_speech_recognizer`: 39 lib + 0/3 ignored `model_loading`
   - `kornia_capture`: 38 bin
   - `edge_voice`: 38 lib
   - `audio_capture`: 34 bin
   - `audio_playback`: 39 bin + 1 `dataflow-queue-policy`
4. `cargo check --locked --workspace --all-targets` -> **PASS** (exit 0; pre-existing manifest warnings only in `object_tracker` and `web_bridge`).
5. `rg -n "TODO|FIXME|XXX"` across Phase 02/03 `src/` -> **0 matches**.

---

## Unresolved Questions

1. Should W2 (`MAX_ROVER_CLOCK_FUTURE_SKEW_MS`: 7 d -> 24 h) and W1 (reconciling strictly newer `Standby`/`LightSleep` from `Active` or receipt-timestamp gating) be fixed in a quick follow-up before committing, or deferred to Phase 06 hardening alongside `boot_id + state_seq`?
2. Confirm Phase 04 `web_bridge` will set its `/v1/power/cmd` HTTP client timeout ≥ 180 s to cover worst-case mid-cycle `Wake` (~168 s).
