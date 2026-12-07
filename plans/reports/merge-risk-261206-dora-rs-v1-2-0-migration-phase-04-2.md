# Merge risk — dora-rs 1.2.0 migration, Phase 04, review cycle 2 (assess-only)

## Scope
- Working tree vs merge base `3662841` (origin/main); source HEAD `67c1411` + uncommitted Phase 04 + cycle-1 fixes.
- Plan: `plans/261204-2125-dora-rs-v1-2-0-migration/phase-04-runtime-cutover-validation-and-docs.md`.

## Visual
```
P01-03 (committed): toolchain 1.100.1 · dora-node-api 1.2.0 · zenoh 1.10.2
P04 (uncommitted): workstation overlay (Docker-only, no group_add) · docs + native prereqs · make status (ps -a) · reports
```

## Risk card
**Merge risk: high**

**Alignment:** decent 👀
- Phase 04 docs tasks done; cutover rows 6–8 PARTIAL (`reports/runtime-cutover-report.md:13-15`).
- Phase Risks require backlog items (web_bridge hardening, vision latency) — absent (cycle-2 review W3).

**Impact:** large ⚠️
- Dependency bumps `Cargo.toml:38`, `rust-toolchain.toml:2`; lockstep zenoh wire change.
- Pre-existing exposure: `orchestra/orchestra-dataflow.yml:350,359` (0.0.0.0 + default creds true); now documented in CLAUDE.md.

**Verification:** decent 👀
- Re-test 46/49, 0 failed command assertions (`reports/evc-tester-261206-0335-phase-04-reverification.md:12`); compose config exit 0, dora validate ×3.
- Gaps: servo output unobserved, no fresh benchmark, no real two-machine run; new CLAUDE.md `--env` advice wrong per `dora start --help` (node-level env wins) — cycle-2 W1.

**Rollback cost:** medium 👀
- Lockstep revert both machines (`plan.md:60-63`); no data migration.

**Error detection:** decent 👀
- Container healthchecks `docker/docker-compose.yml:15,99-103`; silent servo/latency failure unmonitored.

## Evidence
| Claim | Evidence |
|---|---|
| Review | `reports/evc-code-reviewer-261206-0340-phase-04-review-cycle-2.md` 8/10, 0 critical |
| Tests | re-verification report 46/49 (3 = known acceptance deviations) |
| W1 | `dora start --help`: "node-level `env:` entries still win on conflict" |

## Unresolved questions
- Rover endpoint 100.91.26.60 intended?
- Accept close without servo proof / real rig run?
- BACKLOGS.md entries: add in Step 5 by project manager?
