# Merge risk: standby prerequisite fixes

## Scope

- Working tree vs merge base `cc77c7a` (`origin/main`). HEAD `1ba8d03`, 8 commits (phase 01-05 + prune fix), plus uncommitted `CLAUDE.md`.
- Plan context: `plans/261209-0239-standby-prereq-fixes/plan.md`.
- Also in working tree, not part of this work: `models/scripts/setup-models.sh` mode 100644 -> 100755. Unrelated untracked files not inspected.

## Visual

```mermaid
flowchart LR
  subgraph Orchestra
    UI[Socket.IO input] -->|notify_one, was 5/10ms poll| L[web_bridge consumer loops]
    L --> D[Dora outputs]
    T[60s power_keepalive timer, new] --> WB[web_bridge main loop, now recv_async]
  end
  subgraph Rover
    A[audio_capture] -->|fault: drop stream, backoff rebuild| A
    S[visual servo] -->|expires after 500ms, checked on arrival| RC[rover_controller]
  end
  OP[operator] -->|make prune-dora-logs, new| OUT[(out/uuid logs)]
```

## Card

**Merge risk: high**

**Alignment:** decent 👀
- Changes map to phases 01-06; extra fix `1ba8d03` came from testing.
- Plan gate `clippy -D warnings` not met (exit 101, pre-existing lints, 0 new). Phase 06 runtime checks not run.

**Impact:** large ⚠️
- All web UI command delivery and the main event loop changed (`common/web_bridge/src/main.rs:255`, `:3361`).
- Motion arbitration (`rover-kiwi/rover_controller/src/main.rs`), dataflow config (`orchestra/orchestra-dataflow.yml:312`), a script that deletes directories (`scripts/prune-dora-out.sh`).

**Verification:** poor ⚠️
- `cargo test`: rover_controller 7/7, audio_capture 24/24, web_bridge 128/128 (exit 0); prune self-test 8/8 (exit 0).
- No profiling although the change is about idle wakeups and CPU spin; no live dataflow or mic fault run.
- Recording/schedule wake tests drive copies of the loops, not production code.

**Rollback cost:** low ✅
- Code/config/docs only, no migration or persisted format change seen; revert commits (`git log cc77c7a..1ba8d03`).
- Logs removed by an operator's prune run cannot be restored.

**Error detection:** decent 👀
- Audio faults now logged with rate limit and retries (`rover-kiwi/audio_capture/src/main.rs:143-144`).
- Schedule command/query can be dropped silently (pre-existing, `common/web_bridge/src/main.rs` schedule processor, same at `88101e6`). No metrics or alerts added.

## Evidence

| Claim | Source |
|---|---|
| Tests, clippy attribution | `plans/reports/evc-tester-261209-standby-prereq-phase-02-05.md` (Rust at `4a6ed6c`; only scripts changed after) |
| Prune retest | evc-tester dispatch `ctx_a264dabc202d`, 8/8 exit 0 |
| Review 8/10, 0 critical | `plans/reports/evc-code-reviewer-261209-0927-standby-prereq-impl-review.md` |
| Rover output has no motor consumer | `rover-kiwi/rover-kiwi-dataflow.yml:233` commented out |

## Unresolved questions

1. Fix the pre-existing schedule request drop here or separately?
2. Waive or fix pre-existing clippy debt?
3. Run live checks before or after merge?
4. Who owns the stop-on-silence watchdog for a future motor node?
