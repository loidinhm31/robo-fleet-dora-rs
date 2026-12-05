# Phase 04 status update — dora-rs v1.2.0 migration

- Date: 2026-12-06 04:16 +07
- Branch: `feat/dora-1-2-0-migration` (HEAD `67c1411` + uncommitted Phase 04 work)
- Role: `evc-project-manager`
- Gate decision: User approved Phase 04 with "Approve with noted issues" after 3 review cycles (7 → 8 → 9/10, 0 critical).

## Status updates applied
- `plans/261204-2125-dora-rs-v1-2-0-migration/plan.md`:
  - Frontmatter `status`: `in-progress` → `completed` (4/4 phases DONE).
  - Phase table row 04: `pending` → `DONE (2026-12-06 04:16 +07)`.
  - Progress block: `Tasks: 7/10 completed; remaining: 3.` → `Tasks: 10/10 completed; remaining: 0.`.
  - Added `## Phase 04 accepted deviations` section with deviations, approved scope exceptions, multicast lever note, and evidence links.
- `plans/261204-2125-dora-rs-v1-2-0-migration/phase-04-runtime-cutover-validation-and-docs.md`:
  - Added header `**Status:** DONE (2026-12-06 04:16 +07)`.
  - Checked off `runtime-cutover-validation` and `update-dora-docs`.
  - Added `## Completion` section linking evidence reports and `plan.md#phase-04-accepted-deviations`.
- Roadmap: `docs/project-roadmap.md` does not exist (`docs/` contains only `codebase-summary.md`); not created per scope constraint.

## Accepted deviations & scope exceptions
- Servo output after Orchestra stop unobserved (cutover row 6; `gst-camera` capture/vision continued, `visual-servo-controller` had 0 telemetry/command log lines).
- No fresh tracked benchmark TSV (`v4l2-ctl` unavailable); vision worker p50 99.2 ms vs <5 ms budget (tracked as `DORA-010`).
- `web_bridge` `0.0.0.0:3030` bind + default credentials tracked as `DORA-009` (P1), unfixed here.
- No real two-machine rig or ARM64 run (workstation amd64 only).
- Rover zenoh endpoint `100.91.26.60:7447` intent unconfirmed (localhost override used on single host).
- Approved scope exceptions: workstation compose overlay Docker-Engine fix (`docker/docker-compose.workstation.yml`) and `BACKLOGS.md` append (`DORA-009`..`DORA-011`).
- `DORA_ZENOH_MULTICAST=off` lever applied (step 5b; pre-approved at validation).

## Evidence reviewed
- [runtime-cutover-report.md](runtime-cutover-report.md)
- [evc-tester-261206-0350-phase-04-reverification-2.md](evc-tester-261206-0350-phase-04-reverification-2.md)
- [evc-code-reviewer-261206-0405-phase-04-review-cycle-3.md](evc-code-reviewer-261206-0405-phase-04-review-cycle-3.md)
- [merge-risk-261206-dora-rs-v1-2-0-migration-phase-04-3.md](../../reports/merge-risk-261206-dora-rs-v1-2-0-migration-phase-04-3.md)

## Next steps
1. Complete parallel docs/wrap-up pass and commit/merge `feat/dora-1-2-0-migration` (lockstep cutover on real orchestra + rover machines when deploying).
2. Prioritize `DORA-009` (P1: restrict `web_bridge` bind/default credentials) before any non-local runtime exposure.
3. Follow up on `DORA-010` (vision latency vs <5 ms budget), real-rig servo autonomy proof, ARM64 ONNX Runtime staging, and rebase paused overlapping plans onto dora 1.2.0.

## Unresolved questions
1. Is rover's configured `100.91.26.60:7447` zenoh endpoint intentional for the real remote rig?
2. Should `DORA-012` be appended to `BACKLOGS.md` to record RUSTSEC-2026-0041 (`lz4_flex` 0.10.0 via `zenoh-transport` 1.10.2) and the zenoh compression-OFF rule (cycle-3 review S7)?
3. Should `reports/runtime-cutover-report.md` stay untouched as historical evidence or get a one-line clarification on CLI-side `${}` shell expansion vs `--env` (cycle-3 review S5)?
4. Should `docs/project-roadmap.md` be initialized in a dedicated docs task?
