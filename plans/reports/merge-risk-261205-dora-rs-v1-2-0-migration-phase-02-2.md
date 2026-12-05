# Merge risk — dora-rs v1.2.0 migration, Phase 02 (review cycle 2)

Mode: `--assess-only`. Supersedes `merge-risk-261205-dora-rs-v1-2-0-migration-phase-02.md` after rustfmt fix.

## Diff scope
- Working tree vs merge base `36628416391286eab1a3ffcadc02c7f10684c4e6` (`origin/main`), HEAD `bb43b92`, branch `feat/dora-1-2-0-migration`.
- `git diff --stat <base> --`: 68 files, +3691/−1370 (incl. committed `860b90d`, `7a6d04f`, `bb43b92`).
- Uncommitted Phase 02: 32 files, +207/−110 (R1–R5 port + rustfmt of changed lines).
- Untracked: 4 Phase 02 reports + prior merge-risk report (docs only, inspected).
- Alignment context: `plans/261204-2125-dora-rs-v1-2-0-migration/phase-02-port-rust-node-sources.md`.

## Visual

```mermaid
flowchart LR
  E["Event::Input { data: DoraArray }"] --> A["data.as_array() : &ArrayRef"]
  A --> B["as_any().downcast_ref::<T>()"]
  A --> C["as_ref() : &dyn Array → parse_*"]
  Z["BRIDGE_ZENOH_CONFIG"] --> ZB["orchestra + rover zenoh_bridge"]
```

```diff
- use dora_node_api::arrow::...      + use dora_node_api::arrow_v59::...
- data.as_any() / &*data / data.0   + data.as_array().as_any() / .as_ref()
- env "ZENOH_CONFIG"                 + env "BRIDGE_ZENOH_CONFIG"
+ .map_err(eyre::Report::from)
+ rustfmt applied to the 46 changed-line hunks only
```

## Risk card

**Merge risk: high**

**Alignment:** decent 👀
- Phase 02 edits limited to R1–R5 + rustfmt; cycle-1 fmt warning resolved: 17 remaining hunks all pre-existing, 0 on changed lines (`evc-tester-261205-1535-phase-02-fmt-fix-reverification.md`; reviewer cycle 2 9.5/10, 0 critical/0 warnings, `evc-code-reviewer-261205-1555-phase-02-review-cycle-2.md`).
- Gap: branch scope vs `origin/main` still carries unrelated `860b90d` media_recorder deadlock fix (`orchestra/media_recorder/src/ffmpeg-session.rs`, `session-manager.rs`).

**Impact:** large ⚠️
- Dependency/runtime bump touching every Rust node (32 files) on top of `dora-node-api` 0.5→1.2 (`Cargo.toml`, `Cargo.lock`); lockstep across both machines (`plan.md` Overview).
- Config surface rename `BRIDGE_ZENOH_CONFIG` (`orchestra/zenoh_bridge/src/main.rs:314`, `rover-kiwi/zenoh_bridge/src/main.rs:34`, dataflow YAMLs); compose still sets `ZENOH_CONFIG` (`docker/docker-compose.yml:47,141`) until Phase 03.

**Verification:** poor ⚠️
- Static/unit evidence good: `cargo check --workspace --all-targets` exit 0; `cargo test --workspace --no-fail-fast` exit 0, 392/0/3 over 42 targets = baseline, 0 per-target diffs; clippy exit 0 (tester cycle-2 report).
- Gap: no dataflow runtime run on dora 1.2, no latency profiling for Arrow receive path (Phase 04) — required perf evidence missing.
- Gap: mongo-integration tests no-op (`SCHEDULER_TEST_MONGODB_URI` unset); media_recorder paced A/V test flaked once earlier under load (passed in both gate runs).

**Rollback cost:** medium 👀
- Uncommitted/branch-only, no data migration (`plan.md` Rollback).
- Once deployed, rollback is lockstep dora-cli 0.5 reinstall + rebuild on both machines.

**Error detection:** decent 👀
- R4 wraps preserve `eyre::Result` paths (`orchestra/central_speech_recognizer/src/decoder.rs:151`, `status.rs:26`).
- Gap: `NodeError::Internal` displays "internal error" so `%error` logging (`decoder.rs:154`) drops cause chain (backlogged).
- Gap: bridge silently defaults config path when `BRIDGE_ZENOH_CONFIG` unset (`orchestra/zenoh_bridge/src/main.rs:314-315`).

## Evidence table
| Evidence | Source | Result |
|---|---|---|
| rustfmt | tester cycle-2 | exit 1, 17 pre-existing hunks, 0 changed-line overlaps |
| Workspace check/tests | tester cycle-2 | exit 0; 392/0/3, 42 targets = baseline |
| Clippy | tester cycle-2 | exit 0, 0 changed-line findings |
| Semantic-equivalence of reformat | reviewer cycle-2 | token deltas only R1–R5 or rustfmt artifacts |
| Compose ZENOH_CONFIG | `docker/docker-compose.yml:47,141` | still set (Phase 03) |
| Runtime / perf | — | not run (Phase 04) |

## Unresolved questions
- Accept Verification ⚠️ given runtime + latency evidence planned in Phase 04?
- Keep `860b90d` on this branch or split for PR?
