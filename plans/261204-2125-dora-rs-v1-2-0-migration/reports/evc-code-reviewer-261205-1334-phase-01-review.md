# Code Review: Phase 01 (Toolchain and manifests)

- Plan: `plans/261204-2125-dora-rs-v1-2-0-migration/plan.md` (D1–D10), `phase-01-toolchain-and-manifests.md`
- Branch `feat/dora-1-2-0-migration`, HEAD `7a6d04f`, uncommitted diff. Linux x86_64, rustc 1.100.1. 2026-12-05.
- Mode: read-only. No cargo update, build or test. Plan file **not** updated (execution constraint overrides the actor default).
- **Score: 8.5/10.** Manifests are minimal and correct, the lock is clean (crates.io only, every checksum present), and all Phase 01 acceptance checks reproduce. Points off: an inherited lz4_flex advisory became unfixable through semver, one baseline acceptance item deviates (documented), and the impl report has a small inaccuracy.

## Scope
- Files: `rust-toolchain.toml`, `Cargo.toml`, `Cargo.lock`, and 9 member `Cargo.toml` (`common/web_bridge`, `orchestra/{command_parser,zenoh_bridge}`, `rover-kiwi/{arm_controller,dispatcher_keyboard,rover_controller,sim_interface,visual_servo_controller,zenoh_bridge}`).
- Evidence read: impl report, tester report, `baseline-0-5/{README.txt,tests.txt}`.
- Upstream source inspected: `dora-node-api-1.2.0` (`Cargo.toml`, `src/lib.rs:92-136`), `zenoh-transport-{1.6.2,1.10.2}`, `lz4_flex-0.10.0`.
- Size: manifests about 14 lines changed; lock +862/−1125 (860 → 842 packages, 169 name-level deltas).

## Acceptance (re-run independently)
| Criterion | Result |
|---|---|
| `cargo metadata --format-version 1 --locked` | exit 0 |
| `cargo tree --locked -i dora-node-api` | only v1.2.0 |
| `cargo tree --locked -i arrow-array` | only v59.3.3; no arrow 53/54 left in lock |
| `git grep 'dora-core\|^arrow = ' -- '*Cargo.toml' ':!docker'` | no match |
| toolchain | `1.100.1` active via rust-toolchain.toml; clippy and rustfmt kept |
| zenoh | 1.6.2 → 1.10.2 (recorded in impl report) |
| Changed files ⊆ allowed_files | yes (12 tracked + plan reports) |
| Baseline | `tests.txt` 42 lines; sum 392 passed / 0 failed / 3 ignored, matches README |
| Baseline README "dora CLI version 0.5.0" | **deviation**: records "not installed (user decision)". See W2. |

## Critical issues
None.

## Warnings
- **W1: supply chain. `lz4_flex` 0.10.0 is in the RUSTSEC-2026-0041 / CVE-2026-32829 range** (`Cargo.lock:3437`). The bug is block decompression of malformed input exposing memory contents.
  - Not new: HEAD had 0.11.5, also affected.
  - Pulled by `zenoh-transport 1.10.2`, which pins `lz4_flex = "0.10.0"` (it was `"0.11.3"` in 1.6.2). That is upstream-forced, not a bad resolution. No 0.10.x fix exists; the fixed releases are 0.11.6 and 0.12.1. HEAD could have fixed this with `cargo update -p lz4_flex --precise 0.11.6`; the new lock cannot.
  - Reachability: `zenoh` default feature `transport_compression` is on. `zenoh-transport-1.10.2/src/common/batch.rs:457` calls `lz4_flex::block::decompress_into` on received batches, but only when a link negotiates compression.
  - Mitigation: lz4_flex default features, including `safe-decode`, are enabled (`cargo tree -e features`). Per Snyk that mitigates the issue. Confidence medium; not verified against the RustSec text.
  - Action: not a Phase 01 blocker.
    - Record it in the Phase 01 report and plan Risks.
    - Phase 04: confirm zenoh compression stays off in both bridge configs and the dora daemon config.
    - Backlog: track a zenoh release with a patched lz4_flex.
    - Add `cargo audit` or `cargo deny` with a documented ignore.
- **W2: baseline acceptance item not literally met** (`reports/baseline-0-5/README.txt:7`). The acceptance asks for "dora CLI version 0.5.0"; the README records "not installed" by user decision. HEAD sha, cargo exit 0 and the test counts are present. Have the coordinator or PM accept the waiver explicitly, or reword the acceptance text, before marking the task done.
- **W3: transient breakage window across phases** (state, not a code defect).
  - Docker subset manifests (`docker/Cargo.*.toml`, still 0.5.0) share this root `Cargo.lock` and build without `--locked`. Any image build before Phase 03 re-resolves against a 1.2 lock and fails or diverges.
  - CI `.github/workflows/rust-format.yml:17,19` still uses 1.88.0, so fmt results can drift from the local 1.100.1 rustfmt.
  - Both are Phase 03 scope. Don't build images or merge before Phases 02 and 03 land.

## Suggestions (low)
- **S1** `Cargo.toml:51-52`: `zenoh = "1.0"` / `zenoh-config = "1.0"` resolve to 1.10.2 only because dora requires `~1.10`.
  - Consider `"~1.10"` so the bridge/dora zenoh coupling (lockstep per plan Risks) is explicit and a future dora bump that moves zenoh fails loudly.
  - Optional; KISS argues it can wait.
- **S2** impl report `phase-01-bump-toolchain-and-manifests-report.md:155` says reqwest "existing `0.12.22`"; the lock has `0.12.24` (`Cargo.lock:5156`). Fix the text.
- **S3** Lock churn is almost all forced. Floors found in the new crates:
  - tokio ≥1.52 (dora), uuid ≥1.23, serde_json ≥1.0.150, log ≥0.4.33, futures ≥0.3.32, chrono ≥0.4.45 (dora-arrow-convert), bytes ≥1.11 (zenoh).
  - `libc` 0.2.177 → 0.2.191 went past the forced floor (0.2.175) because cargo unlocked it along the changed path. Patch-level and benign; no action, just noting it is not strictly forced.
- **S4** Duplicate majors added: `flume` 0.11 (bridges and zenoh) + 0.12 (dora); `reqwest` 0.12 (sim_interface) + 0.13 (opentelemetry-http via dora-metrics); `syn` 1/2/3. These mean compile time and binary size only. Possible later trim: `dora-node-api` `default-features = false` drops tracing/metrics/otlp/reqwest 0.13.
  - YAGNI applies: defaults are unchanged from 0.5 (`tracing`, `metrics`), and dropping them changes telemetry behaviour. Do not do it in this migration.

## Phase 02 inputs (not defects)
- dora-node-api 1.2 has **no bare `arrow` re-export** (`src/lib.rs:98-103`, only `arrow_v59`), so every `dora_node_api::arrow::` import must become `arrow_v59` (about 30 sites, `git grep 'arrow::array' -- '*.rs'`). Phase 02 already covers this.
- `orchestra/command_parser/src/main.rs:2,639` uses the external `arrow` crate directly. Its direct dep is now removed, so it needs `use dora_node_api::arrow_v59 as arrow;` (Phase 02 R1, already planned).
- `dora_core` usage is only `dora_node_api::dora_core::config::DataId` (20 sites), and that path is still exported in 1.2 (`src/lib.rs:130-136`). D3 holds; no manifest re-add needed.
- `flume` is still used only by both zenoh_bridges `src/main.rs`; keeping `flume = "0.11"` is correct and matches zenoh's own flume.
- Compile checks need `ORT_STRATEGY=system ORT_LIB_LOCATION=$PWD/models/.runtime/onnxruntime-linux-x64-1.16.3`, otherwise the `ort` build script fails first and hides migration errors (tester check 10).

## Positive observations
- Single dora pin at workspace level; members keep `{ workspace = true }` (DRY).
- No stray edits: no `.rs` or `docker/` changes; the orphaned `# Arrow` comment in command_parser was removed.
- Lock: 819/819 sources are `registry+crates.io`; no git or path sources added; every registry package has a checksum; lock format v4 unchanged.
- Arrow reduced from two majors (53, 54) to one (59); package count fell 860 → 842.
- Baseline captured with `--no-fail-fast` and totals reproducible from `tests.txt`.

## Security / performance / architecture summary
- Security: crates.io only, checksums complete. W1 is the only advisory checked; a full `cargo audit` was not run because the tool is not installed.
- Performance: no runtime code changes. Dora default features unchanged. Per-node zenoh sessions (dora 1.2) are D9/Phase 04 scope.
- Architecture: matches D1–D4. Toolchain 1.100.1 ≥ dora MSRV 1.95.0 (`dora-node-api-1.2.0/Cargo.toml:14`).

## Validation commands
| Command | Result |
|---|---|
| `git diff --stat`, `git diff -- . ':!Cargo.lock'` | 12 files, manifest-only |
| `grep '^source = ' Cargo.lock \| sort \| uniq -c` | 819 crates.io (HEAD 837) |
| awk check for registry packages missing a checksum | none |
| `cargo metadata --format-version 1 --locked` | exit 0 |
| `cargo tree --locked -i dora-node-api --depth 0` / `-i arrow-array --depth 0` | 1.2.0 / 59.3.3 |
| `cargo tree --locked -i lz4_flex -e normal`, `-e features` | 0.10.0 via zenoh-transport; default features (safe-decode) on |
| `git grep 'dora-core\|^arrow = ' -- '*Cargo.toml' ':!docker'` | exit 1 (no match) |
| awk sum over `baseline-0-5/tests.txt` | 392 / 0 / 3, 42 lines |
| Lock name/version delta (HEAD vs working) | 169 deltas; non-dora bumps traced to dora/zenoh/arrow floors |
| Not run (by constraint/expected) | `cargo build/check/test` (workspace doesn't compile until Phase 02), `cargo audit` (not installed) |

## Recommended actions
1. Accept Phase 01 once W2 is waived explicitly. Tick the 2 phase checkboxes and plan progress (coordinator/PM; this review stays read-only).
2. Add W1 to the plan Risks and the Phase 04 checks (zenoh compression off); add a backlog item for `cargo audit`/`deny` in CI.
3. Fix the S2 text. Optional: S1.
4. Proceed to Phase 02 with the ORT env vars set.

## Unresolved questions
- Does either bridge's zenoh JSON5 config or the dora daemon config enable `transport.unicast.compression`? If not, the W1 path is unreachable in practice.
- Does `safe-decode` fully mitigate RUSTSEC-2026-0041? Snyk says yes; the RustSec text was not verified. Run `cargo audit` once it is installed.
- Who signs off the W2 waiver (dora 0.5 CLI not recorded)?
