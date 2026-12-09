# Merge Risk: Phase 01 Stale Servo Timeout

## Diff scope

Working tree vs merge base `cc77c7a` (`origin/main`, same as `HEAD`), branch `feat/standby-prereq-fixes`. Assess-only; nothing edited.

- Assessed: `rover-kiwi/rover_controller/src/main.rs` (sha256 `61e9db43…`, +267/-23).
- Excluded: `models/scripts/setup-models.sh` (user's mode change, not part of commit). Untracked plans, reports, scripts and `zenoh_config.local.json5` are unrelated and not inspected as diff evidence.

## Visual

```mermaid
flowchart LR
    S[servo_command] -->|stamp Instant| C{age >= timeout?}
    C -->|yes| D[drop servo]
    C -->|no| P{servo prio >= manual?}
    M[rover_command] --> P
    D --> U[manual wins]
    P -->|yes| V[servo wins]
    P -->|no| U
    E[Event::Stop] -->|best effort| O[processed_rover_command = Stop]
```

## Risk card

**Merge risk: medium**

**Alignment:** good ✅
- D1b–d implemented in the one allowed file (`main.rs:15-33`, `:286-300`, `:351-356`).
- Deviations: unused `new()` dropped; one older clippy closure lint fixed.

**Impact:** medium 👀
- Motion arbitration path; one node, no wire or schema change.
- No consumer of `processed_rover_command` today (`rover-kiwi/rover-kiwi-dataflow.yml:233` commented out).
- Residual: one-shot `Normal` Stop within 500 ms of last servo command is still outranked and not replayed (`main.rs:275-318`). Before this change it was outranked indefinitely.

**Verification:** decent 👀
- `cargo test -j 4 -p rover_controller` exit 0, 7/7; fmt exit 0; clippy `--no-deps` exit 0.
- Plan's clippy command exit 101: 9 lints in untouched `robo_rover_lib`.
- `Event::Stop` path verified by reading only; no runtime run.

**Rollback cost:** low ✅
- Single-file revert; `RoverCommandWithMetadata` layout unchanged (`main.rs:199-203`).

**Error detection:** decent 👀
- Expiry logged at `info!`, failed shutdown send at `warn!` (`main.rs:353-355`).
- A Stop outranked inside the window shows only as the ordinary "Using servo command" log.

## Evidence

| Claim | Source |
|---|---|
| Tests, fmt, clippy results | `plans/reports/evc-tester-261209-0510-phase-01-stale-servo-timeout.md` |
| Review 8/10, 0 critical | `plans/reports/evc-code-reviewer-261209-0500-phase-01-stale-servo-timeout.md` |
| Downstream pre-stop re-sends Stop after 600 ms settle | `plans/261209-0327-standby-power-service/phase-04-web-bridge-and-ui.md:63-64` |

## Unresolved questions

1. Accept `--no-deps` as the clippy gate, or fix `robo_rover_lib` lints separately?
2. Add `SERVO_COMMAND_TIMEOUT_MS` to the rover dataflow YAMLs (outside Phase 01 file scope)?
3. Does 500 ms fit the live visual-servo cadence? Not measured.
