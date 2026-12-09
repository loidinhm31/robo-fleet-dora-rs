# Merge risk (cycle 2): standby prerequisite fixes

## Scope

- Working tree vs merge base `cc77c7a` (`origin/main`). HEAD `9d595fb`, 11 commits + uncommitted `CLAUDE.md`.
- Plan: `plans/261209-0239-standby-prereq-fixes/plan.md`.
- Not part of this work: `models/scripts/setup-models.sh` mode change. Unrelated untracked files not inspected.

## Visual

```mermaid
flowchart LR
  UI[Socket.IO input] -->|notify, was polling| L[web_bridge loops]
  L -->|recording + schedule loops now in own module| D[Dora outputs]
  A[audio_capture] -->|fault: drop, backoff rebuild| A
  S[visual servo] -->|500ms expiry, checked on arrival| RC[rover_controller]
  OP[operator] --> P[prune-dora-logs] --> OUT[(out/uuid logs)]
```

## Card

**Merge risk: high**

**Alignment:** decent 👀
- Changes map to phases 01-06 plus six review fixes (`1ba8d03..9d595fb`).
- Plan gate `clippy -D warnings` not met (pre-existing lints; none on changed lines). Phase 06 runtime checks not run.

**Impact:** large ⚠️
- All web UI command delivery and main event loop (`common/web_bridge/src/main.rs`, `recording-processor-loops.rs`).
- Motion arbitration, dataflow config (`orchestra/orchestra-dataflow.yml:312`), directory-deleting script.

**Verification:** poor ⚠️
- `cargo test`: web_bridge 132/132 (31 runs), audio_capture 25/25, rover_controller 7/7, exit 0; `cargo fmt --all -- --check` exit 0; prune self-test 8/8.
- No profiling, live dataflow or mic fault run. Mongo spool integration test skipped (no test URI).

**Rollback cost:** low ✅
- Code/config/docs only; revert commits (`git log cc77c7a..9d595fb`). Pruned logs not recoverable.

**Error detection:** decent 👀
- Silent schedule-request drop closed (`recording-processor-loops.rs:172-185`).
- No metrics/alerts; `send_dora_json_output` reports success on send error (`common/web_bridge/src/main.rs:288-290`).

## Evidence

| Claim | Source |
|---|---|
| Retest | evc-tester dispatch `ctx_86368bde0583` (result message, no report file) |
| Review 9/10, 0 critical, 0 warnings | `plans/reports/evc-code-reviewer-261209-1010-standby-prereq-review-cycle-2.md` |
| Prune retest | evc-tester dispatch `ctx_a264dabc202d` |

## Unresolved questions

1. Waive pre-existing clippy debt for this branch?
2. Live checks before or after merge?
3. Who owns the stop-on-silence watchdog for a future motor node?
