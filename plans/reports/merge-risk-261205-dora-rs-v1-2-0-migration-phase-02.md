# Merge risk — dora-rs v1.2.0 migration, Phase 02 (port Rust node sources)

Mode: `--assess-only` (no mitigations proposed/applied).

## Diff scope
- Scope: working tree (staged + unstaged + untracked) vs merge base.
- Base: `origin/HEAD` → `origin/main` = `3662841`; merge base = `36628416391286eab1a3ffcadc02c7f10684c4e6`.
- Source: working tree on `feat/dora-1-2-0-migration` (HEAD `bb43b92`) + 32 uncommitted Phase 02 files.
- `git diff --stat <base> --`: 68 files, +3594/−1364. Includes committed `860b90d` (media_recorder deadlock fix), `7a6d04f` (plan docs/defaults), `bb43b92` (Phase 01 manifests), plus uncommitted Phase 02 (32 files, +110/−104).
- Untracked: 2 Phase 02 reports under `plans/261204-2125-dora-rs-v1-2-0-migration/reports/` (inspected; docs only).
- Alignment context: `plans/261204-2125-dora-rs-v1-2-0-migration/phase-02-port-rust-node-sources.md`.

## Visual

```mermaid
flowchart LR
  E["Event::Input { data: DoraArray }"] --> A["data.as_array() : &ArrayRef (borrow)"]
  A --> B["as_any().downcast_ref::<BinaryArray/Float32Array/UInt8Array>"]
  A --> C["as_ref() : &dyn Array → parse_* helpers"]
  A --> D["as_binary_opt / as_string_opt / as_bytes_opt"]
  Z["BRIDGE_ZENOH_CONFIG (YAML key) "] --> ZB["orchestra + rover zenoh_bridge"]
```

```diff
- use dora_node_api::arrow::array::BinaryArray;
+ use dora_node_api::arrow_v59::array::BinaryArray;
- data.as_any().downcast_ref::<BinaryArray>()
+ data.as_array().as_any().downcast_ref::<BinaryArray>()
- &*data / data.as_ref() / data.0
+ data.as_array().as_ref() / data.as_array()
- std::env::var("ZENOH_CONFIG")        # + YAML key ZENOH_CONFIG:
+ std::env::var("BRIDGE_ZENOH_CONFIG") # + YAML key BRIDGE_ZENOH_CONFIG:
+ .map_err(eyre::Report::from)         # decoder.rs:151, status.rs:26
```

## Risk card

**Merge risk: high**

**Alignment:** decent 👀
- Phase 02 edits match R1–R5 only, all inside `allowed_files`; manifests untouched (`git diff --name-only | rg 'Cargo\.(toml|lock)|rust-toolchain'` exit 1; reviewer report `plans/261204-2125-dora-rs-v1-2-0-migration/reports/evc-code-reviewer-261205-1515-phase-02-review.md`).
- Gap: 46 new rustfmt hunks on changed lines (reviewer `cargo fmt --all --check` exit 1; 63 = 46 new + 17 pre-existing), e.g. `common/web_bridge/src/main.rs:2885`.
- Gap: scope vs `origin/main` also carries `860b90d` media_recorder deadlock fix (`orchestra/media_recorder/src/ffmpeg-session.rs`, `session-manager.rs`), not part of this plan.

**Impact:** large ⚠️
- Dependency/runtime bump touching every Rust node (32 files across orchestra, rover-kiwi, common) on top of Phase 01 `dora-node-api` 0.5→1.2 (`Cargo.toml`, `Cargo.lock`); wire protocol is lockstep across both machines (`plan.md` Overview).
- Config surface change: bridge env var renamed (`orchestra/zenoh_bridge/src/main.rs:314`, `rover-kiwi/zenoh_bridge/src/main.rs:34`, `orchestra/orchestra-dataflow.yml:92`, `rover-kiwi/rover-kiwi-dataflow.yml:279`); compose still sets `ZENOH_CONFIG` (`docker/docker-compose.yml:47,141`) until Phase 03.

**Verification:** poor ⚠️
- Good static/unit evidence: `cargo check --workspace --all-targets` exit 0; `cargo test --workspace --no-fail-fast` exit 0, 392/0/3 over 42 binaries = baseline; clippy exit 0, 0 findings on changed lines (`plans/261204-2125-dora-rs-v1-2-0-migration/reports/evc-tester-261205-1510-phase-02-workspace-compile-gate.md`).
- Gap: no dataflow/runtime run of any node on dora 1.2 (deferred to Phase 04); no latency profiling despite the known Arrow IPC receive-side cost (#2366, phase-02 Risks), so required perf evidence is missing.
- Gap: 3 `mongo-integration` tests returned early (`SCHEDULER_TEST_MONGODB_URI` unset); `media_recorder` paced A/V test flaked once under load (worker report), passed in gate run.

**Rollback cost:** medium 👀
- Code is a two-way door: uncommitted diff/branch, no data migration (`plan.md` Rollback: `~/.dora/coordinator.redb` inert for 0.5).
- Cost: once deployed, rollback is lockstep — reinstall dora-cli 0.5.0 and rebuild nodes/images on both machines (`plan.md` Rollback steps 1–3).

**Error detection:** decent 👀
- R4 wraps keep `eyre::Result` paths and existing logging (`orchestra/central_speech_recognizer/src/decoder.rs:151`, `status.rs:26`).
- Gap: under 1.2, `NodeError::Internal` displays as "internal error", so `tracing::error!(%error, …)` (`decoder.rs:154`) drops the cause chain (reviewer, `dora-node-api-1.2.0/src/error.rs:16-17`).
- Gap: bridge falls back silently to the default config path if `BRIDGE_ZENOH_CONFIG` is unset (`orchestra/zenoh_bridge/src/main.rs:314-315` `unwrap_or_else`) — pre-existing pattern, but the rename makes a mis-set env easier to miss.

## Evidence table
| Evidence | Source | Result |
|---|---|---|
| Workspace check | evc-tester gate report | exit 0, rustc 1.100.1 |
| Workspace tests | evc-tester gate report | 392/0/3, 42 binaries = baseline |
| Clippy | evc-tester gate report | exit 0, 0 errors, 0 changed-line findings |
| Leftover API / ZENOH_CONFIG greps | evc-tester + reviewer | empty |
| rustfmt | reviewer `cargo fmt --all --check` | exit 1, 46 new hunks |
| CI fmt toolchain | `.github/workflows/rust-format.yml:17,19` | `cargo +1.88.0 fmt --all -- --check` (Phase 03 to bump) |
| Compose ZENOH_CONFIG | `docker/docker-compose.yml:47,141` | still set (Phase 03) |
| Zero-copy semantics | reviewer, `dora-arrow-convert-1.2.0/src/lib.rs:133,188` | `as_array()` returns `&self.0` |
| Runtime / perf | — | not run (Phase 04) |

## Unresolved questions
- Fix fmt drift now (hand-wrap changed lines vs `cargo fmt -p` on touched crates, which also rewrites 17 pre-existing hunks)?
- Accept Verification ⚠️ for this phase given runtime + latency evidence is planned in Phase 04?
- Should `860b90d` be split from the migration PR or is it accepted on this branch?
