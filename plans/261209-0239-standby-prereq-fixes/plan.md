---
title: "Standby Prerequisite Fixes (Step 0)"
description: "Six prerequisite safety, reliability, keepalive, log-pruning, and idle-CPU fixes required before the Rev 9 standby power-service plan."
status: in-progress
priority: P1
effort: 10.5h
branch: feat/standby-prereq-fixes
tags: [bugfix, backend, infra, tech-debt]
created: 2026-12-09
---

# Standby Prerequisite Fixes (Step 0)

## Overview

Prerequisite fix plan for the approved Rev 9 standby power design (`plans/reports/brainstorm-261207-2334-deep-sleep-power-mode.md` §12.1, §12.2, §15, §20; `plans/reports/agy-review-261208-2208-standby-design-simplify.md`). Implement on a dedicated feature branch off `main`; do not touch unrelated uncommitted `models/scripts/setup-models.sh` or `.env` files. **Rev 1**: red-team fixes F-1–F-8, OQ1–OQ3 (`evc-code-reviewer-261209-0251-standby-prereq-plan-review.md`). **Rev 2**: validation reduced Phase 01 to D1b–d stale-servo timeout only.

<!-- evcrate-progress:start -->
Tasks: 8/9 completed; remaining: 1.
<!-- evcrate-progress:end -->

## Phases

| # | Phase | Scope | Status | Effort | Link |
|---|---|---|---|---|---|
| 1 | Stale Servo Timeout | F1 (D1b–d): Stale servo timeout (`SERVO_COMMAND_TIMEOUT_MS`); `Event::Stop` best-effort Stop; unit tests | Done | 1.5h | [phase-01](./phase-01-rover-command-safety.md) |
| 2 | Audio Capture Recovery | F2: Bound ALSA POLLERR spin (<=50ms), rate-limit logs, drop/rebuild backoff | Done | 2h | [phase-02](./phase-02-audio-capture-recovery.md) |
| 3 | Orchestra Keepalive | F3: 60s Dora timer input on `web-bridge` + explicit match arm | Done | 0.5h | [phase-03](./phase-03-orchestra-keepalive.md) |
| 4 | Dora Out Log Pruning | F4: `scripts/prune-dora-out.sh`, fixture self-test, Makefile target | Done | 1.5h | [phase-04](./phase-04-dora-out-log-pruning.md) |
| 5 | Web-Bridge Event-Driven Loops | F6: Replace 11 idle sleep-poll loops with `Notify` + `events.recv_async()` | Done | 3.5h | [phase-05](./phase-05-web-bridge-event-driven-loops.md) |
| 6 | Docs & Runtime Verification | F5 + F4 docs in `CLAUDE.md`; approval-gated runtime acceptance | In progress | 1.5h | [phase-06](./phase-06-docs-and-verification.md) |

## Ownership & Sequencing

- **`common/web_bridge/src/main.rs` strict serial chain**: `orchestra-keepalive-timer` -> `web-bridge-notify-command-queues` -> `web-bridge-notify-media-recording-loops` -> `web-bridge-event-loop-recv-async`.
- **`CLAUDE.md` single writer**: `docs-priority-and-log-pruning` only.
- **Parallelizable disjoint tracks**: `rover-controller-safety`, `audio-capture-recovery`, `dora-out-log-pruning`, and the `web_bridge` serial chain share no writable files.
- **Verification policy**: Host machine is busy — NO `cargo`, `dora`, `docker`, `make`, or runtime execution without explicit user approval at implementation time. Each task lists exact commands to run once approved.

## Related Plans & Handoffs

| Plan | Relation | Handling |
|---|---|---|
| `plans/260326-0157-web-bridge-auth-improvements` | **Writable overlap** (in_progress; phase-02 touches `web_bridge/src/main.rs`) | Serialize — do not run concurrently with Phases 3/5 |
| `plans/260916-1358-recording-duration-limit-deadlock-fix` | **Writable overlap** (pending; may touch `web_bridge`/recording files) | Serialize — do not run concurrently with Phase 5 |
| `plans/260718-2303-recorder-queue-and-elapsed-timer-fix` | Informational (phases checked) | Reference only; preserve `main.rs:5874` durable manual stop retry |
| `plans/260717-0856-rover-media-recording-control` | Informational (pending verification) | Reference only |
| `plans/261208-0748-power-lifecycle-measurement` | Superseded (no measurement needed) | Reference only |
| Standby `power-service` plan (downstream, not yet written) | **Blocked by this plan** | Consumes D1b stale-servo timeout, F3 keepalive, F4 pruning before each `dora start`, F6 idle CPU |

## Key Risks & Unresolved Questions

- **Risks**: Pruning deletion safety (UUID-only + `[ -d ] && [ ! -L ]` + `realpath -e` containment + `LC_ALL=C` sort + dry-run); `Notify` lost wakeup/starvation/MutexGuard-across-await (mitigated by drain-before-park invariant, `notify_one` permit, bounded batch + `yield_now`, lock drop before `.await`); audio open-then-POLLERR flapping (mitigated by 5 s healthy-capture backoff reset). **Residual (pre-existing, untouched)**: `apply_scheduled_effects` / `persist_blocking` / `main.rs:5874` `std::thread::sleep(10ms)` run synchronously on the main Tokio task inside the `recv_async` loop (not worsened; keep `5874` durable stop retry untouched). Rollback = `git revert` per task commit.
- **Future motor-node safety**: A stop-on-silence watchdog is needed for any future velocity-driven motor node.
- **Branch overlap**: `feat/fleet-resources-monitoring` edits overlapping files; expect merge conflicts.
- **Secrets**: Never read/print `.env`; no `set -x` in bash scripts.
- **Unresolved**: (1) Confirm live `dora list --status running -q` output on target host when runtime checks are approved (verified in `dora-cli-1.2.0` source). (2) Confirm `SERVO_COMMAND_TIMEOUT_MS` default `500` ms fits live visual-servo cadence (20–30 Hz).

## Validation Summary

**Validated:** 2026-12-09 · **Questions asked:** 5 · **Status:** validated; revision 2 applied (Phase 01 = stale-servo timeout only) — ready
**Plan status:** 2026-12-09 · in-progress; implementation review cycle 2 approved (9/10).
**Acceptance:** `runtime-acceptance-verification` was not run; `clippy -D warnings` is unmet (pre-existing lints in `robo_rover_lib`, `web_bridge`, and `audio_capture`; no new diagnostics on changed lines).

### Confirmed Decisions
- Emergency latch (D1a): **removed** from scope.
- UI rover Stop -> Emergency mapping (D2): **removed**; `create_metadata()` stays Normal.
- Stale servo fix: **D1b timeout only**, `SERVO_COMMAND_TIMEOUT_MS` default 500 ms (also covers servo crash/lost msg).
- Log pruning: keep N=10; Docker wiring deferred to main power-service plan.

### Action Items
- [x] Planner: drop D1a/D2 + task `web-bridge-stop-emergency`; re-head web_bridge serial chain at `orchestra-keepalive-timer`; update handoff row, effort, risks.
