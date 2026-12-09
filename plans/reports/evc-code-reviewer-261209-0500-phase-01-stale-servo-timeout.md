# Code Review: Phase 01 — Stale Servo Timeout (F1)

**Score: 8/10** | **Critical: 0** | **Warnings: 4** | **Suggestions: 5**

## Scope & Reviewed Files
- Branch `feat/standby-prereq-fixes`, HEAD `cc77c7a`, read-only review (no edits to source/plans/docs; no build/runtime commands run).
- **Changed file reviewed**: `rover-kiwi/rover_controller/src/main.rs` (uncommitted diff `+267/-23`, 692 LOC total, sha256 `61e9db43b2b56434de63d28f7a842ada87b4f9e4cc66be133c605da4b96856f2` verified).
- **Context files inspected**:
  - `plans/261209-0239-standby-prereq-fixes/plan.md`, `phase-01-rover-command-safety.md`
  - `plans/reports/evc-tester-261209-0510-phase-01-stale-servo-timeout.md`
  - `rover-kiwi/rover-kiwi-dataflow.yml`, `rover-kiwi/rover-kiwi-direct-dataflow.yml`
  - `rover-kiwi/visual_servo_controller/src/main.rs`, `rover-kiwi/sim_interface/src/main.rs`, `rover-kiwi/zenoh_bridge/src/main.rs`, `rover-kiwi/rover_controller/Cargo.toml`
  - `robo_rover_lib/src/types/rover_types.rs`, `robo_rover_lib/src/types/arm_types.rs`
  - `common/web_bridge/src/main.rs` (`rover_command_processor`, `convert_web_command_to_rover_command`, `create_metadata`)
  - `docker/docker-compose.yml`, `docker/scripts/entrypoint-rover.sh`, `CLAUDE.md`, `docs/codebase-summary.md`
  - `dora-daemon-1.2.0/src/spawn/spawner.rs`, `dora-cli-1.2.0/src/command/start/mod.rs`, `dora-cli-1.2.0/src/env_overrides.rs`
- Unrelated `models/scripts/setup-models.sh` and untracked files excluded. No `.env` read.

## Overall Assessment
Focused, clean, idiomatic Rust implementation of Phase 01 (D1b–d): monotonic `Instant::saturating_duration_since` expiry, safe env parsing with `0`/invalid fallback, DRY `send_processed_command`, best-effort `Event::Stop` stop emission, and 7 deterministic unit tests. Wire format and non-goal crates untouched. No security flaws or regressions in fresh-servo arbitration. Main concerns: input-only arbitration drops one-shot `Normal` `Stop` within `< 500 ms` of last servo command while re-integrating the cached servo velocity; `SERVO_COMMAND_TIMEOUT_MS` omitted from dataflow YAMLs; AC3 untested; plan clippy gate hits pre-existing `robo_rover_lib` lints without `--no-deps`.

## Critical Issues
None.

## Warnings

1. **One-shot manual `Stop` / drive within `< 500 ms` of last `servo_command` is lost and replays cached servo velocity** (`rover-kiwi/rover_controller/src/main.rs:101-110, 275-318, 321-338, 413-437`)
   - **Scenario**: Visual servo sends `High` `Velocity(0.5)` at `t=0`, then stops emitting (tracking disabled or crash) at `t=50 ms`. Operator or standby pre-stop sends a single `Normal` `Stop` (`common/web_bridge/src/main.rs:4726, 6119`) at `t=150 ms`. `select_command(150 ms)` sees servo fresh (`150 < 500 ms`) and `High >= Normal`, returning `Some(servo)`. `process_arbitrated_command` then re-runs `process_command(servo)` — integrating another `0.05 s` forward wheel step (`current_wheel_positions += delta`) and emitting `JointPositions` in response to `Stop`. At `t=500 ms`, no timer wakes `rover_controller`, so stored `manual_command = Some(Stop)` is never emitted unless a second `rover_command` arrives at `t >= 500 ms`.
   - **Impact**: Directly affects standby pre-stop and operator `Stop` after Rev 2 dropped D2 (`Stop -> Emergency`). Pre-stop callers must wait `>= SERVO_COMMAND_TIMEOUT_MS` after disabling tracking (or repeat `Stop` / send `Emergency`), or `rover_controller` must avoid re-integrating already-processed servo commands and add a timer tick to drain pending manual/stop commands on expiry.

2. **No-input expiry emits nothing; `manual_command` never expires and replays on lower-priority `servo_command`** (`rover-kiwi/rover_controller/src/main.rs:70-190, 221-223, 275-318`)
   - **Scenario (a — servo silence)**: If `visual_servo_controller` crashes mid-motion and no manual command follows, `select_command` never runs and no `RoverCommand::Stop` is emitted. Safe today for `sim_interface` (position targets halt after last 50 ms increment) and current YAMLs (no consumer), but unsafe for a future velocity-controlled motor driver lacking its own deadman watchdog.
   - **Scenario (b — manual replay)**: With current producers (`visual_servo_controller` = `High`, `web_bridge` = `Normal`, `command_parser` = `Low`), stale `Normal`/`Low` manual commands do **not** replay on `servo_command` arrival (`on_servo` stamps `now`, age 0 < timeout, `High >= Normal`) nor on new `rover_command` arrival (`on_manual` overwrites first). However, an `Emergency` manual command persists forever and replays (plus emits two `info!` logs per frame at 30 Hz: `main.rs:298, 477`) on every `servo_command` until another `rover_command` overwrites it; any future `Low` servo command would similarly replay an indefinitely old `Normal` manual velocity.

3. **`SERVO_COMMAND_TIMEOUT_MS` undeclared in rover dataflow YAMLs breaks repo's native override convention** (`rover-kiwi/rover-kiwi-dataflow.yml:224-225`, `rover-kiwi/rover-kiwi-direct-dataflow.yml:180-181`, `docker/docker-compose.yml:135-188`)
   - **Reason**: Verified in `dora-cli-1.2.0/src/env_overrides.rs` and `dora-daemon-1.2.0/src/spawn/spawner.rs:758-770`: `dora start` spawns nodes from `dora-daemon`'s env, not the CLI shell. Without `SERVO_COMMAND_TIMEOUT_MS: "${SERVO_COMMAND_TIMEOUT_MS:-500}"` in YAML `env:`, the documented native override syntax (`SERVO_COMMAND_TIMEOUT_MS=1000 dora start ...`, `CLAUDE.md:38`) silently does nothing (`dora start --env SERVO_COMMAND_TIMEOUT_MS=1000` works natively; `dora run` in Docker inherits container env if forwarded in compose). Acceptable given Phase 01's single-file scope, but wire in YAML (or document `--env`) in a follow-up / Phase 06.

4. **Plan clippy gate fails without `--no-deps`; AC3 (`Event::Stop`) lacks automated test** (`plans/261209-0239-standby-prereq-fixes/phase-01-rover-command-safety.md:87`, `rover-kiwi/rover_controller/src/main.rs:181, 351-356`)
   - **Reason**: Literal plan command `cargo clippy -p rover_controller --all-targets -- -D warnings` aborts in untouched `robo_rover_lib` (9 pre-existing lints under rustc `1.100.1`), while `--no-deps` passes clean. Reword gate to `--no-deps` or fix `robo_rover_lib` lints separately.
   - `send_shutdown_stop` is verified by inspection only (sets `current_command = Some(RoverCommand::new_stop())`, logs `warn!` on error, exits `Ok(())`). Extracting a pure `shutdown_stop_command() -> RoverCommandWithMetadata` helper would let unit tests verify AC3 payload without `DoraNode`.

## Suggestions

1. **Rename sole constructor `new_with_timeout` -> `new`** (`rover-kiwi/rover_controller/src/main.rs:244`)
   - Dropping the plan's unused `RoverController::new` was the right YAGNI/clippy call (keeping it would fail `-D warnings` with `dead_code`). Since `new_with_timeout` is now the only constructor, naming it `new(mecanum_config, servo_timeout)` is simpler (KISS).
2. **Add whitespace-trim and `command: None` test cases** (`rover-kiwi/rover_controller/src/main.rs:19, 201, 329, 676-691`)
   - `parse_servo_timeout_ms` trims input (`str::trim`), so testing `" 250 "` and `"   "` locks that contract. Also note a `High` `servo_command` with `command: None` still shadows manual commands for 500 ms while emitting nothing (low risk; `robo_rover_lib::RoverCommandWithMetadata` requires non-optional `RoverCommand`).
3. **No active consumer of `processed_rover_command` — plan Phase 06 verification accordingly** (`rover-kiwi/rover-kiwi-dataflow.yml:222-238`, `rover-kiwi/rover-kiwi-direct-dataflow.yml:178-179`)
   - Verified `sim-interface` is commented out in `rover-kiwi-dataflow.yml` and absent in `rover-kiwi-direct-dataflow.yml`. Does not break Dora at runtime, but Phase 06 live checks can only verify `rover-controller` logs unless a consumer or `sim-interface` is attached.
4. **Pre-existing `UNIX_EPOCH` `.unwrap()` in `get_processed_command`** (`rover-kiwi/rover_controller/src/main.rs:518-521`)
   - Untouched by diff, but on a rover SBC with clock `< 1970` before NTP sync, `send_shutdown_stop` would panic on `Event::Stop` instead of exiting cleanly (same `.unwrap()` exists in `robo_rover_lib::RoverCommand::new_stop`). Use `.unwrap_or_default()` when next modified.
5. **File length** (`rover-kiwi/rover_controller/src/main.rs`, 692 LOC)
   - Exceeds 200-LOC guideline (`development-rules.md:8`), pre-existing at 448 LOC and constrained to single-file edits in Phase 01. Consider splitting arbitration/kinematics into submodules on next refactor.

## Coordinator Checkpoints Verified
- **Unconsumed `processed_rover_command`**: Verified true in both rover YAMLs. Non-breaking for Phase 01; affects Phase 06 observability only (Suggestion #3).
- **`SERVO_COMMAND_TIMEOUT_MS` missing from YAML `env:`**: Verified true. Matters for native `VAR=val dora start` discoverability/overrides; `--env` and default `500 ms` still work (Warning #3).
- **Dropped `RoverController::new`**: Verified true. Good YAGNI/clippy decision; zero functional impact (Suggestion #1).
- **Input-only arbitration / rover-moving / manual-replay paths**: Verified — creates real `< 500 ms` lost-`Stop` + servo re-integration hazard (Warning #1) and no-stop-on-crash / persistent-`Emergency`-replay edge cases (Warning #2).

## Positive Observations
- Pure `on_manual`/`on_servo`/`select_command(now)` separation cleanly decouples arbitration from `DoraNode`.
- `on_servo` and `process_arbitrated_command` share one `Instant::now()` capture (`main.rs:132-137`), preventing spurious immediate expiry under preemption.
- `saturating_duration_since` avoids non-monotonic clock panics; expiry log fires once per transition (no log spam).
- `send_processed_command` eliminates serialization duplication between normal and shutdown paths (DRY).
- Deterministic unit tests cover exact `499 ms` / `500 ms` boundary, expiry clearing, resumption, `Emergency` override, and invalid env fallbacks.

## Validation Commands & Results Relied On
From `plans/reports/evc-tester-261209-0510-phase-01-stale-servo-timeout.md` (not re-run per read-only / no-cargo constraints; file hash re-verified unchanged):
- `cargo test -j 4 -p rover_controller` -> exit 0 (**PASS**: 7/7 passed, 0 failed)
- `cargo clippy -j 4 -p rover_controller --all-targets --no-deps -- -D warnings` -> exit 0 (**PASS**: 0 diagnostics)
- `cargo fmt --all -- --check` -> exit 0 (**PASS**)
- `cargo clippy -j 4 -p rover_controller --all-targets -- -D warnings` -> exit 101 (**FAIL**: 9 pre-existing lints in untouched `robo_rover_lib`)

## Unresolved Questions
1. For standby pre-stop (downstream `power-service` plan): will pre-stop wait `>= SERVO_COMMAND_TIMEOUT_MS` after `TrackingCommand::Disable` / send `Emergency` `Stop`, or should `rover_controller` add a Dora timer tick + deduplicate already-processed servo commands so a one-shot `Normal` `Stop` within `< 500 ms` is not dropped?
2. Should `SERVO_COMMAND_TIMEOUT_MS: "${SERVO_COMMAND_TIMEOUT_MS:-500}"` be added to `rover-kiwi-dataflow.yml` and `rover-kiwi-direct-dataflow.yml` (and `docker-compose.yml`) in Phase 06 or a follow-up commit?
3. Should Phase 01's clippy verification gate be amended to `--no-deps`, or will the 9 pre-existing `robo_rover_lib` lints be fixed separately?
