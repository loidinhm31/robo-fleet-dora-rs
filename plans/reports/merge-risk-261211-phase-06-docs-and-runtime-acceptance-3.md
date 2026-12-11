# Merge Risk Assessment (Cycle 2): Phase 06 Option B+C Fixes, Full-Workspace Clippy & Task 2 Acceptance

- **Date**: `2026-12-11` (`261211`)
- **Mode**: `--assess-only` (working tree)
- **Base Ref / Merge Base**: `feat/standby-power-service` (`eb33006e01d0cd2a242a0b1a17fde75e8af79e3d`)
- **Source**: `standby-phase06-acceptance` working tree (`HEAD` = `6816ca4`)
- **Plan Context**: `plans/261209-0327-standby-power-service/phase-06-docs-and-runtime-acceptance.md`
- **Diff Summary**: 52 files changed, +2,716 / -901 lines across 8 commits (`41f673b`, `8223b51`, `bf6e396`, `881cf6e`, `dfdae20`, `c278122`, `2eea6a2`, `6816ca4`)

## Visual Summary

```mermaid
flowchart LR
    B["Option B Infra (41f673b)\ncompose --max-time 5, rover fallback,\nMakefile guards + LF"] --> G["Full-Workspace Gate & Live Task 2\n622 tests, clippy -D warnings 0 errors,\n7/7 native+Docker scenarios"]
    C1["Option C1 web_bridge (8223b51)\nFIFO send, still_starting guard,\naccepted-only broadcast, warn!, insert-before-spawn"] --> G
    C2["Option C2 power_service (bf6e396)\nW3/S1/S2/W2 FSM, per-rover actor lanes,\n127.0.0.1:7449 loopback + non-loopback warn!"] --> G
    SE8["Live SE8 Fix (dfdae20)\nbounded post-wake media replay"] --> G
    CL["Cycle 2 Clippy Cleanup (2eea6a2)\n18 .rs files in 10 untouched crates\n(zero behavior change)"] --> G
    G --> E["Evidence & Docs (881cf6e, c278122, 6816ca4)\nacceptance report, README, CLAUDE.md"]
```

## Risk Card

**Merge risk: low**

**Alignment:** good ✅
- All 8 commits (`41f673b..6816ca4`) directly fulfill `phase-06-docs-and-runtime-acceptance.md` (Option B #1–#5, Option C1 5 Rust items, Option C2 6 `power_service` items, live SE8 fix `dfdae20`, owner-requested full-workspace Rust 1.100 clippy cleanup `2eea6a2`, and Task 2 evidence).
- Owner-deferred 4 Cycle 1 Medium suggestions remain untouched; Task 2 `[ ]` checkbox stays held for Step 5 owner approval (`phase-06-docs-and-runtime-acceptance.md:147`).

**Impact:** medium 👀
- Touches runtime orchestration/concurrency paths in `common/power_service/` (per-rover actor/scheduler/subscriber lane isolation, FSM reconciliation, loopback `127.0.0.1:7449` default), `common/web_bridge/` (concurrency/SE8), Docker/Makefile infra, plus 18 `.rs` files in 10 non-standby crates (`2eea6a2`, verified strictly behavior-preserving).
- Tightens `PowerConfig` default `POWER_ZENOH_LISTEN` to `127.0.0.1:7449` (`common/power_service/src/config.rs:16`) while preserving base Compose `0.0.0.0:7449` and workstation `127.0.0.1:7449` overrides; zero schema or wire-breaking changes.

**Verification:** good ✅
- Independent `evc-tester` (`ctx_22634f605b22`, `claude` / `claude-haiku-5-5`) verified at `2eea6a2`: `cargo clippy --workspace --all-targets -- -D warnings` exit `0` (0 compiler/clippy diagnostics), `cargo test --workspace` exit `0` (622 passed, 0 failed, 3 ignored; `power_service` 100, `web_bridge` 159), `cargo fmt --all -- --check` exit `0`.
- Full 7-scenario live workstation acceptance suite (native + Docker restart, `lsof`, `ffprobe`, `ss -tlnp`, `/health`, Phase 05 #6 `dora list --format json` exit `0`) passed (`plans/reports/acceptance-261211-standby-power-service.md`); `2eea6a2` touched zero standby crates and changed zero runtime behavior.
- Independent Cycle 2 `evc-code-reviewer` (`ctx_257d32517373`, `antigravity` / `gemini-4-neon-high`) scored **`9.5/10` (APPROVED)** with `0` Critical, `0` High, `0` Medium, `1` Low.

**Rollback cost:** low ✅
- Pure two-way door across 8 atomic conventional commits (`41f673b..6816ca4`) with zero DB migrations, zero `power-state.json` v1 breaks, and zero protocol v1 breaks; reversible via `git revert`.

**Error detection:** good ✅
- Non-loopback Zenoh listen emits startup `warn!` (`common/power_service/src/zenoh_link.rs:217-240`); `web_bridge` logs `tracing::warn!` on `admit_internal` failure (`common/web_bridge/src/main.rs:5687`); Compose healthchecks bound curl via `--max-time 5` (`docker/docker-compose.yml:114,214`); Makefile binary guard prints stderr build hint (`Makefile`).

## Evidence Table

| Category | Evidence | Result |
|---|---|---|
| Full-workspace clippy | `evc-tester` (`ctx_22634f605b22`): `cargo clippy --workspace --all-targets -- -D warnings` at `2eea6a2` | PASS (exit 0, 0 diagnostics) |
| Full-workspace tests | `evc-tester` (`ctx_22634f605b22`): `cargo test --workspace` at `2eea6a2` (`power_service` 100, `web_bridge` 159) | PASS (622 passed, 0 failed, 3 ignored) |
| Formatting | `evc-tester` (`ctx_22634f605b22`): `cargo fmt --all -- --check` at `2eea6a2` | PASS (exit 0) |
| Release build & infra | `cargo build --release --workspace`; `file` (0 CRLF), `bash -n`, `make help`, `docker compose config -q` | PASS (exit 0) |
| Live Task 2 acceptance | `plans/reports/acceptance-261211-standby-power-service.md` (Scenarios 1–7 native + Docker) | PASS (7/7 scenarios) |
| Cycle 2 code review | `evc-code-reviewer` (`task_e7b8e510629f` / `ctx_257d32517373`, `gemini-4-neon-high`) | `9.5/10` APPROVED (0C / 0H / 0M / 1L) |

## Unresolved Questions

- None. Ready for owner approval to execute Step 5 (`evc-project-manager` plan closure, commit, local merge into `/home/loidinh/WS/robo-fleet-dora-rs` `feat/standby-power-service` preserving uncommitted user files, worker release, and child worktree cleanup).
