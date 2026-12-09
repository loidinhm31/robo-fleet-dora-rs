# QA report: Phase 01 Stale Servo Timeout (F1)

**Overall: FAIL** (plan gate `cargo clippy ... -D warnings` exit 101, caused by pre-existing lints in `robo_rover_lib`). Scoped `rover_controller` checks PASS: tests, clippy `--no-deps`, fmt.

## 1. Request / authority

- Operation: `run`. Scope: Phase 01 of `plans/261209-0239-standby-prereq-fixes/phase-01-rover-command-safety.md`.
- Workspace: `/home/loidinh/WS/robo-fleet-dora-rs`, branch `feat/standby-prereq-fixes`, HEAD `cc77c7a`.
- Change under test: uncommitted `rover-kiwi/rover_controller/src/main.rs` (`git diff --stat`: 290 lines, 267+/23-).
- Environment: Linux, bash, rustc/clippy `1.100.1` / `0.1.100`, `-j 4`. No runtime, dora, docker or make. No `.env` read.
- Edits: none. Only this report created. `target/` build output only.
- Skill resources loaded: `~/.claude/skills/test/references/test-principles.md`, `code-validation.md`. Phase plan read.

## 2. Risk map and selection

| Behavior / risk | Existing evidence | Gap | Layer |
|---|---|---|---|
| AC1: servo aged >= timeout dropped, manual drive/Stop win | `stale_servo_releases_manual_drive_and_stop`, `stale_servo_without_manual_selects_nothing` | none material | unit (pure `select_command`) |
| AC2: fresh servo High beats manual Normal; resumes after expiry | `fresh_servo_beats_normal_manual`, `fresh_servo_wins_again_after_expiry` | none | unit |
| AC3: `Event::Stop` emits `Stop`, no failed exit | none (no `DoraNode` harness) | **no automated test**; verified by reading only | code read |
| Boundary 499/500 ms | `servo_expires_exactly_at_timeout` | none | unit |
| Env parse fallback | `servo_timeout_parsing_falls_back_to_default` (None, "", "0", "-1", "abc", "250") | `main()` env wiring untested | unit |

Selection rationale: the phase's gates are commands 1–4 (plan gate = command 2). Command 3 added to isolate `rover_controller` lints from dependency lints. Runtime Dora/Zenoh surfaces not selected: out of scope per execution constraints.

## 3. Execution

| # | Command (workspace root) | Exit | Result |
|---|---|---|---|
| 1 | `cargo test -j 4 -p rover_controller` | 0 | **PASS**: 7 passed, 0 failed, 0 ignored |
| 2 | `cargo clippy -j 4 -p rover_controller --all-targets -- -D warnings` | 101 | **FAIL**: aborted in `robo_rover_lib` (lib), 9 errors; `rover_controller` never linted |
| 3 | `cargo clippy -j 4 -p rover_controller --all-targets --no-deps -- -D warnings` | 0 | **PASS**: `Checking rover_controller` finished, no diagnostics |
| 4 | `cargo fmt --all -- --check` | 0 | **PASS**: no output |
| 5 | `sha256sum` + `git status --short` | — | see §6 |

Test names (command 1), all passed:
- `tests::emergency_manual_beats_fresh_servo`
- `tests::fresh_servo_beats_normal_manual`
- `tests::servo_expires_exactly_at_timeout`
- `tests::fresh_servo_wins_again_after_expiry`
- `tests::servo_timeout_parsing_falls_back_to_default`
- `tests::stale_servo_without_manual_selects_nothing`
- `tests::stale_servo_releases_manual_drive_and_stop`

Failed names: none. Skipped: none. First failure: none (cmd 1, 3, 4). Retries: none.

### Command 2 detail (first and only attempt)

All 9 errors are in `robo_rover_lib`, which this change does not touch:

| Lint | Location |
|---|---|
| `Default` impl missing (ArmTelemetry) | `robo_rover_lib/src/types/arm_telemetry.rs:28` |
| `is_multiple_of` manual impl | `robo_rover_lib/src/types/audio_types.rs:93` |
| `Default` impl missing (RoverTelemetry) | `robo_rover_lib/src/types/rover_types.rs:128` |
| `Default` impl missing (CompleteJointState) | `robo_rover_lib/src/types/mod.rs:64` |
| `get(0)` | `robo_rover_lib/src/types/mod.rs:104` |
| assign-op ×2 | `robo_rover_lib/src/utils/kinematics.rs:38`, `:120` |
| `clone` on `Copy` | `robo_rover_lib/src/utils/mecanum_kinematics.rs:146` |
| `Result<_, ()>` | `robo_rover_lib/src/utils/metric_window.rs:121` |

Verification that these are pre-existing:
- `git diff --stat -- robo_rover_lib` → empty. `git diff -- robo_rover_lib | wc -l` → 0.
- Clippy stops at `robo_rover_lib` before `rover_controller` compiles, so the `-D warnings` gate cannot reach the changed crate. Command 3 shows the changed crate itself is clean.
- Caveat: several lints (`is_multiple_of`, `result_unit_err` wording) are from a clippy version newer than the project's tuned toolchain. Lint set is toolchain-dependent. Not verified against an older toolchain.

Coverage of the diff: no coverage tool configured in the plan; not measured.

## 4. Acceptance criteria assessment

- **AC1 (stale servo dropped at arbitration; manual drive and Stop take effect):** Covered. `select_command` expires with `>=` and the tests assert the exact selected `command_id` (independent oracle). Adequate.
- **AC2 (fresh servo High beats manual Normal; resumes after expiry):** Covered. Both directions tested. Adequate.
- **AC3 (`Event::Stop` emits `RoverCommand::Stop`, logs on error, never fails exit):** **Not covered by tests.** By reading:
  - `main.rs:173–184`: `Event::Stop` calls `send_shutdown_stop`, then `break`, then `Ok(())`. Not an `Err` return.
  - `main.rs:351–356`: sets `current_command = Stop`; `send_processed_command` errors are caught and `warn!`-logged.
  - `get_processed_command` (`main.rs:508–512`) serializes `current_command`, so the emitted payload is a `Stop` variant. Correct by inspection.
  - Not exercised at runtime. Send-error path is not tested.
- Other read findings: `saturating_duration_since` handles `now < received_at` (age 0, servo kept). Not tested. Manual Emergency beats fresh servo (extra test, correct).

## 5. Test gaps (ranked)

1. **AC3 untested.** No unit test that `send_shutdown_stop` yields a `Stop` payload, or that send failure does not propagate. A pure helper (e.g. `shutdown_stop_command() -> RoverCommandWithMetadata`) would make this testable without a `DoraNode`. Plan's D1d did not require it. Not authored (`run` scope).
2. Non-monotonic clock case (`now < received_at`) not tested. Low risk: `saturating_duration_since` covers it.
3. `main()` env read (`std::env::var` → `parse_servo_timeout_ms`) not exercised; helper is tested.
4. Runtime path (Dora `send_output`, real node with `SERVO_COMMAND_TIMEOUT_MS`) not exercised. Needs a dataflow run, not authorized here.

## 6. Artifacts and final state

- Logs (scratchpad): `/tmp/claude-1000/s/136670587569/scratchpad/cmd1-test.log`, `cmd2-clippy.log`, `cmd3-clippy-nodeps.log`, `cmd4-fmt.log`.
- Changes made: none. No tests, fixtures, CI, source, plans or docs edited.
- Cleanup: none needed (no runtime processes started).
- Final hash: `61e9db43b2b56434de63d28f7a842ada87b4f9e4cc66be133c605da4b96856f2  rover-kiwi/rover_controller/src/main.rs` — **unchanged** from the brief.
- `git status --short` after run: `M models/scripts/setup-models.sh`, `M rover-kiwi/rover_controller/src/main.rs`, plus the pre-existing untracked user files. No new entries from this run apart from this report.

## 7. Disposition

- Plan gate (command 2, `-D warnings` on `-p rover_controller` without `--no-deps`): **FAIL**, pre-existing `robo_rover_lib` lints. Not caused by this change. Needs either a lib lint fix (out of Phase 01 scope; `robo_rover_lib` is a non-goal) or the gate reworded to `--no-deps`. Decision belongs to the user/coordinator.
- Scoped `rover_controller` evidence: tests 7/7, clippy clean with `--no-deps`, fmt clean. **PASS for scope.**
- Acceptance: AC1, AC2 verified by unit tests. AC3 verified by reading only.
- Repair handoff (if desired): add a pure shutdown-Stop helper plus a unit test (`/evc-cmd-fix-x-test` or a maintenance task). Out of `run` authority.

## Unresolved questions

1. Should the Phase 01 gate be reworded to `--no-deps` (or the `robo_rover_lib` lints fixed in a separate change)? The plan lists the literal command, which can never pass while the lib has lints.
2. Is AC3 (`Event::Stop` best-effort Stop) acceptable on read-only verification, or does it need a unit test via a pure helper?
3. Are the clippy lints in `robo_rover_lib` expected under the project's pinned toolchain? Toolchain here is `1.100.1`; not checked against the project's pin.
