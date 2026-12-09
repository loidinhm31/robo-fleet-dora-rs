# Phase 01: Stale Servo Timeout (F1)

## Context Links

- Overview: [plan.md](./plan.md)
- Brainstorm report: `plans/reports/brainstorm-261207-2334-deep-sleep-power-mode.md` (§15 SE1, §20.2)
- Simplify review: `plans/reports/agy-review-261208-2208-standby-design-simplify.md` (§3.2)
- Source evidence:
  - `rover-kiwi/rover_controller/src/main.rs` (lines 74, 103, 143–153, 168–277, 429–447)
  - `robo_rover_lib/src/types/arm_types.rs` (lines 44–50: `CommandPriority`: `Low=1`, `Normal=2`, `High=3`, `Emergency=4`, derives `PartialOrd`/`Ord`)
  - `rover-kiwi/visual_servo_controller/src/main.rs` (lines 214–231: emits `None` when `state != TrackingState::Tracking`)

## Overview

- **Priority**: P1 (Fixes sticky stale visual-servo command blocking manual drive/`Stop` and pre-stop commands)
- **Status**: Done — 2026-12-09 08:43:51 +07:00
- **Effort**: 1.5h (`rover-controller-safety`)
- **Goal**: Expire stale `servo_command` entries in `rover_controller` after `SERVO_COMMAND_TIMEOUT_MS` (default `500` ms) so manual drive/`Stop` commands take effect once visual servoing stops emitting or crashes, emit a best-effort `Stop` on `Event::Stop`, and cover arbitration with deterministic unit tests.

## Completion notes

- Evidence: tester report `plans/reports/evc-tester-261209-0510-phase-01-stale-servo-timeout.md` — 7/7 tests passed, fmt clean, scoped clippy (`--no-deps`) clean; reviewer report `plans/reports/evc-code-reviewer-261209-0500-phase-01-stale-servo-timeout.md` — 8/10, 0 critical, 4 warnings; merge-risk report `plans/reports/merge-risk-261209-phase-01-rover-command-safety.md` — medium risk.
- Accepted caveats: the literal clippy gate fails on 9 existing `robo_rover_lib` lints; a `Normal` Stop within 500 ms of the last servo command remains outranked and is not replayed.
- Deviation: unused `RoverController::new` was dropped; only `new_with_timeout` remains.
- Follow-ups: declare `SERVO_COMMAND_TIMEOUT_MS` in both rover dataflow YAMLs; add a shutdown-Stop unit test; settle the clippy gate wording. Runtime/smoke verification remains pending and is assigned to Phase 06; `Event::Stop` was verified by reading only.

## Key Insights

- `visual_servo_controller` emits no command once tracking stops (`state != Tracking`), leaving the last `High (3)` velocity command cached in `RoverController::servo_command` forever.
- `RoverController::select_command` (`main.rs:222–253`) picks `servo` whenever `servo.priority >= manual.priority`. Because nothing expires `servo_command`, a stale `High (3)` servo velocity beats every `Normal (2)` manual drive or `Stop` command indefinitely (including after a servo crash or lost message).
- Per validation (2026-12-09), sticky-servo mitigation is scoped to D1b timeout only; `web_bridge` (`create_metadata()` stays `Normal`), Zenoh bridges, and `visual_servo_controller` are unchanged.
- Per Dora 1.2.0 `stop_all` (`running_dataflow.rs:893–899`), `Event::Stop` broadcasts simultaneously and drains channels, so `Event::Stop` output is best-effort suspenders alongside pre-stop commands sent over the live graph.

## Requirements

- **D1b (Servo staleness timeout)**: Store receive `Instant` alongside `servo_command`; ignore and clear `servo_command` at arbitration time when `now.saturating_duration_since(received_at) >= servo_timeout`, where `servo_timeout` is read from `SERVO_COMMAND_TIMEOUT_MS` (default `500` ms; missing, unparseable, or `0` falls back to `500` ms with a warning).
- **D1c (`Event::Stop` best-effort Stop)**: On `Event::Stop(_)`, best-effort emit `RoverCommand::new_stop()` on `processed_rover_command`; log warning on send error and never fail shutdown.
- **D1d (Testable pure arbitration)**: Extract pure methods (`on_manual`, `on_servo`, `select_command(now)`) independent of `DoraNode`; add unit tests covering fresh vs stale arbitration, exact timeout boundary, resumption on next fresh servo command, and env timeout fallback.

## Architecture & Non-Goals

- **Wire format**: Preserve `RoverCommandWithMetadata` JSON wire layout; `rover_controller` keeps local `command: Option<RoverCommand>` deserialization compatibility.
- **Non-goals**: No changes to `common/web_bridge`, `visual_servo_controller`, `command_parser`, Zenoh bridges, `robo_rover_lib`, or `robo-control-app` TypeScript types.

## Related Code Files

- **Modify**: `rover-kiwi/rover_controller/src/main.rs` (owned by `rover-controller-safety`)

## Implementation Steps

### `rover-controller-safety`

1. Add `const DEFAULT_SERVO_COMMAND_TIMEOUT_MS: u64 = 500;` and pure helper `parse_servo_timeout_ms(raw: Option<&str>) -> Duration` (returns `Duration::from_millis(500)` on missing, unparseable, or `0`, logging a `warn!` on invalid non-empty input).
2. Read `SERVO_COMMAND_TIMEOUT_MS` in `main()` and pass `servo_timeout: Duration` into `RoverController::new_with_timeout(mecanum_config, servo_timeout)` (keep `RoverController::new(mecanum_config)` delegating with default `500` ms).
3. Replace `servo_command: Option<RoverCommandWithMetadata>` on `RoverController` with `servo_command: Option<TimedCommand>` where `struct TimedCommand { command: RoverCommandWithMetadata, received_at: Instant }`, and store `servo_timeout: Duration` on `RoverController`.
4. Implement pure arbitration methods on `RoverController` requiring no `DoraNode`:
   - `fn on_manual(&mut self, cmd: RoverCommandWithMetadata)`: set `self.manual_command = Some(cmd)`.
   - `fn on_servo(&mut self, cmd: RoverCommandWithMetadata, now: Instant)`: set `self.servo_command = Some(TimedCommand { command: cmd, received_at: now })`.
   - `fn select_command(&mut self, now: Instant) -> Option<&RoverCommandWithMetadata>`: if `self.servo_command` is `Some(ref timed)` and `now.saturating_duration_since(timed.received_at) >= self.servo_timeout`, log debug/info expiry and set `self.servo_command = None`; then arbitrate `(&self.manual_command, &self.servo_command)` with `servo.priority >= manual.priority` selecting servo and `manual.priority > servo.priority` selecting manual.
5. Update `main()` input handlers (`"rover_command" | "rover_command_voice" | "rover_command_zenoh"` and `"servo_command"`) to call `on_manual` / `on_servo(..., Instant::now())` and pass `Instant::now()` into `process_arbitrated_command(&mut node, &output_id, now)`.
6. Add helper `send_shutdown_stop(&mut self, node: &mut DoraNode, output_id: &DataId)` that builds a `RoverCommandWithMetadata` with `command: Some(RoverCommand::new_stop())`, serializes, and calls `node.send_output(...)`. Invoke it in `Event::Stop(_)` (`main.rs:143–153`), logging `warn!` on error and still breaking cleanly with `Ok(())`.
7. Add `#[cfg(test)] mod tests` in `rover-kiwi/rover_controller/src/main.rs` covering:
   - (a) fresh servo (`High`, `< 500 ms`) beats `Normal` manual command.
   - (b) stale servo (`>= 500 ms`) is cleared/ignored so manual drive and manual `Stop` (`Normal`) take effect (and yields `None` when no manual command is stored).
   - (c) exact boundary: `t0 + 499 ms` selects servo; `t0 + 500 ms` drops servo and selects manual.
   - (d) servo resumes beating manual `Normal` when a new fresh `on_servo` arrives after an earlier servo timed out.
   - (e) `parse_servo_timeout_ms` handles `None`, valid `"250"`, `"0"`, and non-numeric `"abc"` (falling back to `500` ms).

## Todo List

```evcrate-tasks
[
  {
    "id": "rover-controller-safety",
    "title": "Add stale servo timeout, pure arbitration tests, and Event::Stop Stop output in rover_controller",
    "blocked_by": [],
    "allowed_files": [
      "rover-kiwi/rover_controller/src/main.rs"
    ],
    "constraints": [
      "Keep RoverCommandWithMetadata wire JSON format compatible with existing senders.",
      "Do not modify common/web_bridge, visual_servo_controller, command_parser, Zenoh bridges, or robo_rover_lib.",
      "Event::Stop stop emission must be best-effort and never return Err or block shutdown.",
      "Approval-gated verification: do not run cargo commands without explicit user approval."
    ],
    "acceptance": [
      "Servo command aged >= SERVO_COMMAND_TIMEOUT_MS (default 500 ms; invalid/0 falls back to 500 ms with warning) is dropped at arbitration time so manual drive and manual Stop take effect.",
      "Fresh servo High command (< timeout) still beats manual Normal command (no regression) and resumes winning when a new fresh servo command arrives after expiry.",
      "Event::Stop attempts to emit RoverCommand::Stop and logs on send error without failing exit.",
      "Unit tests cover fresh servo vs manual Normal, stale servo expiry for manual drive and Stop, exact 499ms/500ms boundary, resumption on next fresh servo command, and invalid env fallback."
    ],
    "verification": [
      "Approval-gated: cargo test -p rover_controller",
      "Approval-gated: cargo clippy -p rover_controller --all-targets -- -D warnings",
      "Approval-gated: cargo fmt --all -- --check"
    ]
  }
]
```

- [x] <!-- evcrate-task:rover-controller-safety --> Add stale servo timeout, pure arbitration tests, and Event::Stop Stop output in rover_controller

## Success Criteria

- `rover-controller-safety` passes unit tests, clippy, and formatting checks once user approves execution.
- Stale visual-servo commands expire deterministically after `SERVO_COMMAND_TIMEOUT_MS` so manual commands and `Stop` regain control without waiting for process restart.

## Risk Assessment & Security Considerations

- **Clock safety**: Use `Instant::saturating_duration_since` to avoid panics under non-monotonic test clocks.
- **Cadence tuning**: Default `500` ms (~15 frames at 30 FPS) is overridable via `SERVO_COMMAND_TIMEOUT_MS` if slower rover ML inference needs a wider window.
- **Rollback**: Revert single commit; wire schema and other crates are untouched.

## Next Steps

- Unblocks Phase 06 (`docs-priority-and-log-pruning` and `runtime-acceptance-verification`).
