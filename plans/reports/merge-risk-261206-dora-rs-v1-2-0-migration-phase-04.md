# Merge risk — dora-rs 1.2.0 migration, Phase 04 (assess-only)

## Scope
- Mode: working tree. Base `origin/main` → merge base `3662841`. Source: HEAD `67c1411` + uncommitted Phase 04 changes.
- Diff: 98 files, +4780/−1441 (Phases 01–04 cumulative). Phase 04 delta: workstation compose overlay, 4 docs + Makefile status, reports.
- Alignment context: `plans/261204-2125-dora-rs-v1-2-0-migration/phase-04-runtime-cutover-validation-and-docs.md`.
- Evidence gap: untracked report TSVs only skimmed, not inspected line-by-line.

## Visual
```
feat/dora-1-2-0-migration (vs origin/main 3662841)
├─ P01-03 (committed) toolchain 1.100.1, dora-node-api 1.2.0, zenoh 1.10.2, node ports, Docker/CI
└─ P04 (uncommitted)
   ├─ docker-compose.workstation.yml  keep-id/keep-groups → Docker Engine UID 1:1 + group_add GIDs
   ├─ CLAUDE/ARCHITECTURE/SETUP/docker README  1.2 CLI forms, DORA_ZENOH_MULTICAST=off, nasm
   ├─ Makefile status  dora list → docker ps per container
   └─ reports/  cutover (steps 1-10, 6-8 PARTIAL), tester 40/40, review 7/10
```

## Risk card
**Merge risk: high**

**Alignment:** decent 👀
- Phase 04 tasks delivered; overlay edit = user-authorized scope exception (`docker/docker-compose.workstation.yml:5`).
- Acceptance partial: cutover rows 6–8 PARTIAL (`reports/runtime-cutover-report.md:13-15`); servo output unproven, no fresh benchmark TSV.

**Impact:** large ⚠️
- Dependency bumps: `Cargo.toml:38` dora-node-api 1.2.0, `rust-toolchain.toml:2` 1.100.1; zenoh wire change forces lockstep on both machines.
- Infra/config: compose group/user changes (`docker/docker-compose.workstation.yml:36-37`).
- Pre-existing exposure surfaced: web_bridge `BIND_ADDRESS "0.0.0.0"` + `ALLOW_DEFAULT_CREDENTIALS` default true (`orchestra/orchestra-dataflow.yml:350,359`); CLAUDE.md claims default false.

**Verification:** decent 👀
- evc-tester 40/40 PASS (`reports/evc-tester-261206-0240-phase-04-verification.md:12`): compose config, dora validate ×3, docs grep, make status, EOL integrity.
- Native E2E: 164 video frames / 201 tracked detections, rover stop logged; 0 `Ignoring output`; only 2 bridge PIDs on :7447 with multicast off (`runtime-cutover-report.md:12-14`).
- Gaps: servo output after orchestra stop unobserved; Docker in-container :7447 isolation not checked; ARM64 rover not built; real two-machine rig (100.91.26.60) not exercised.

**Rollback cost:** medium 👀
- Two-way door but lockstep: `dora down` both machines, reinstall 0.5 CLI, rebuild nodes + images (`plan.md:60-63`). No data migrations.

**Error detection:** decent 👀
- Container healthchecks check process presence (`docker/docker-compose.yml:15,99-103`).
- Silent-failure gap: servo controller emitting nothing is not alarmed; tracking latency 99 ms p50 vs <5 ms budget not monitored.

## Evidence table
| Claim | Evidence |
|---|---|
| Tests | tester report 40/40, exit codes in report |
| Review | `reports/evc-code-reviewer-261206-0305-phase-04-review.md` 7/10, 0 critical |
| Runtime | `reports/runtime-cutover-report.md` rows 1–10 |
| Rollback | `plan.md:60-63` |
| Exposure | `orchestra/orchestra-dataflow.yml:350,359` |

## Unresolved questions
- Is `100.91.26.60:7447` the intended rover endpoint for the real rig?
- Accept phase close without servo output proof and without a real two-machine run?
- Who owns web_bridge 0.0.0.0 + default-credentials hardening (backlog)?
- Docker-only overlay accepted (Podman support dropped)?
