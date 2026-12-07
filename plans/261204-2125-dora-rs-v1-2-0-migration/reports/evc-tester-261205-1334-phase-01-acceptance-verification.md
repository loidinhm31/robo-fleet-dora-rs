# Phase 01 acceptance verification

- **Operation/scope:** `run`; read-only verification of both Phase 01 task acceptance lists and requested checks 1–10.
- **Authority:** No source, test, manifest, lockfile, or CI edits. Authorized report only. `cargo test` was not run. No retries.
- **Environment:** `feat/dora-1-2-0-migration`, HEAD `7a6d04f1d52dc662fdf09dd83bfb835b004b1833`; Linux x86_64; rustc/cargo 1.100.1.
- **Policy/procedure loaded:** `/home/loidinh/.claude/skills/test/references/test-principles.md` and `code-validation.md`; repo development rules loaded from `/home/loidinh/.omp/agent/evcrate/workflows/development-rules.md`.
- **Risk map:** Toolchain/manifest changes can leave a stale lock, duplicate Dora/Arrow versions, direct legacy dependencies, or unrelated lock bumps. Cargo metadata/tree, manifest scans, and lock comparison are the lowest reliable checks; Phase 01 requirements are the oracle. Baseline test artifact was inspected, not rerun. Workspace compilation is intentionally expected to fail; no build-success gate was applied.

## Checks

| # | Status | Command/evidence |
|---|---|---|
| 1 | PASS | `rustup show active-toolchain` — exit 0; `1.100.1-x86_64-unknown-linux-gnu`. `rust-toolchain.toml` pins `1.100.1`, components `clippy`, `rustfmt`. |
| 2 | PASS | `cargo metadata --format-version 1 --locked >/dev/null` — exit 0. |
| 3 | PASS | `cargo tree -i dora-node-api --locked` — exit 0; only `dora-node-api v1.2.0`. Root `Cargo.toml:38` enables `features = ["arrow-v59"]`. |
| 4 | PASS | `cargo tree -i arrow-array --locked` — exit 0; only `arrow-array v59.3.3`. `grep -E '^name = "arrow' -A1 Cargo.lock` — exit 0; every listed Arrow package is `59.3.3`, no 53/54. |
| 5 | PASS | `grep -rn 'dora-core\|^arrow = ' --include=Cargo.toml . \| grep -v '^./docker/'` — no output, exit 1 from the no-match filter. No workspace manifest references `dora-core`; lock contains `dora-core v1.2.0` transitively under `dora-node-api` (`cargo tree -i dora-core --locked`, exit 0). |
| 6 | PASS | `grep -A1 '^name = "zenoh"$' Cargo.lock` — exit 0, `1.10.2`; `git show HEAD:Cargo.lock` confirms previous `1.6.2`. |
| 7 | PASS | `git status --short` and `git diff --name-only` — exit 0. Tracked changes are exactly the 12 allowed toolchain/root/member manifest files. Untracked items are only Phase 01 report/baseline artifacts under the plan reports directory. No `.rs` or `docker/` changes. |
| 8 | PASS | `cargo tree -p dora-node-api --locked -e normal --prefix none` — exit 0. Comparing HEAD and working lock packages by name/source, cancelling identical versions, yielded **39 added, 57 removed, 95 changed**. **0 changed-version pairs** are outside this current normal dependency subtree; no suspicious unrelated version bump found. Added/removed entries may include optional/target-specific or removed-graph packages and were not classified as unrelated version changes. |
| 9 | PASS | Baseline `README.txt` records expected HEAD, dora CLI note (not installed; user decision says not needed), and Cargo exit 0. `grep -c 'test result: ok' .../tests.txt` reports **42**. Artifact records 392 passed, 0 failed, 3 ignored across 42 test binaries; baseline tests were not rerun. |
| 10 | PARTIAL | Requested `cargo check --workspace --locked 2>&1 \| grep -E '^error' \| sort \| uniq -c \| head -20` surfaced `1 error: failed to run custom build command for ort v1.16.3`. Pipeline statuses `(cargo,grep,sort,uniq,head) = 101,0,0,0,0` (pipeline exit 0). This is the only surfaced category; no migration API/compiler diagnostics were observed. `ORT_STRATEGY` and `ORT_LIB_LOCATION` were unset; the baseline library path exists. The filtered command did not retain the detailed build-script diagnostic, so causation is unconfirmed. The expected compile failure is not counted as a Phase 01 acceptance failure. |

## Selection and disposition

Manifest/lock resolver checks directly reject the plausible defects in scope: stale locked resolution, wrong Dora/Arrow major, leftover direct dependencies, and out-of-subtree version churn. No new tests were needed or authorized; the baseline artifact is the only test evidence. Tests, runtime, performance, and full compile success were not claimed. **Overall: PARTIAL** — checks 1–9 pass; check 10 ran, but its ORT custom-build stop prevents observing the migration-related compiler categories Phase 02 may need.

## Unresolved questions

- Should Phase 02 rerun the compile check with the documented baseline `ORT_STRATEGY=system` and `ORT_LIB_LOCATION` settings to get beyond the `ort` custom-build failure and expose migration diagnostics?
