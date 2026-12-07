# Merge risk — dora-rs 1.2.0 migration, Phase 04, review cycle 3 (final, assess-only)

## Scope
- Working tree vs merge base `3662841` (origin/main); source HEAD `67c1411` + uncommitted Phase 04 + fix cycles 1-2.
- Plan: `plans/261204-2125-dora-rs-v1-2-0-migration/phase-04-runtime-cutover-validation-and-docs.md`.

## Visual
```
P01-03 (committed): toolchain 1.100.1 · dora-node-api 1.2.0 · zenoh 1.10.2
P04 (uncommitted): Docker-only workstation overlay · docs + native prereqs · make status (ps -a)
                   · BACKLOGS DORA-009..011 (append) · reports
```

## Risk card
**Merge risk: high**

**Alignment:** decent 👀
- Docs tasks met; review cycle 3 9/10 (`reports/evc-code-reviewer-261206-0405-phase-04-review-cycle-3.md`).
- Scope exceptions: compose overlay (user-authorized) and BACKLOGS append (outside docs allowed_files); servo acceptance unproven (`reports/runtime-cutover-report.md:13`).

**Impact:** large ⚠️
- Dependency bumps `Cargo.toml:38`, `rust-toolchain.toml:2`; lockstep zenoh wire change both machines.
- Pre-existing exposure `orchestra/orchestra-dataflow.yml:350,359` now tracked as DORA-009 (P1), not fixed.

**Verification:** decent 👀
- Re-test 67/70 (`reports/evc-tester-261206-0350-phase-04-reverification-2.md`); its 1 docs fail fixed and re-grepped (exit 1, no match); compose config rc=0, dora validate ×3 rc=0 (cycle-3 review).
- Gaps: servo output unobserved; no fresh tracked benchmark (DORA-010); no real-rig/ARM E2E.

**Rollback cost:** medium 👀
- Lockstep revert both machines (`plan.md:60-63`); no data migration.

**Error detection:** decent 👀
- Container healthchecks `docker/docker-compose.yml:15,99-103`; servo silence / latency not monitored.

## Unresolved questions
- Rover endpoint 100.91.26.60:7447 intended?
- Accept phase close without servo proof and real-rig run?
- S5: cutover report row 5 still credits `--env` for overrides (shell env actually applied) — fix in Step 5 docs pass?
- S7: record RUSTSEC-2026-0041 / compression-off rule in BACKLOGS?
