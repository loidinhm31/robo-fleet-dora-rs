---
title: "Standby Power Service (Rev 9, Variant a-alt)"
description: "Always-on Rust power_service managing rover Standby/LightSleep/CycleClip, Orchestra STT unload, web-bridge/UI controls, and Docker/native lifecycle."
status: completed
priority: P1
effort: 36h
branch: main
tags: [feature, backend, frontend, infra, power]
created: 2026-12-09
---

# Standby Power Service (Rev 9, Variant a-alt)

## Overview

Implements approved Rev 9 variant **a-alt** (`plans/reports/brainstorm-261207-2334-deep-sleep-power-mode.md` §20; `plans/reports/agy-review-261208-2208-standby-design-simplify.md`): always-on `power_service` (`POWER_ROLE=orchestra|rover`) drives Dora solely via CLI (`DoraCtl`), stops `rover-kiwi` dataflow in Standby while keeping `orchestra` up (Socket.IO `:3030` single UI endpoint, STT unloaded via `dora param set` or `--env POWER_BOOT_MODE=standby`), idles 4 heavy rover nodes in Light Sleep via `Event::ParamUpdate`, runs periodic 10 s `cycle_clip` recordings, and enforces a 30-min partition auto-wake. No `:3031` browser endpoint, no wake ticket, no Emergency latch, no power measurement, no OS deep sleep (deferred). **Red-team triage (Rev 1)**: all findings F1–F11 and OQ1–OQ2 from `plans/reports/evc-code-reviewer-261209-0339-standby-power-service-plan-review.md` accepted and propagated across Phases 01–06; OQ3–OQ4 resolved in validation. Implement on a feature branch off `main`; never touch `.env` or uncommitted `models/scripts/setup-models.sh`.

<!-- evcrate-progress:start -->
Tasks: 15/15 completed; remaining: 0.
<!-- evcrate-progress:end -->

## Phases

| # | Phase | Scope | Status | Effort | Link |
|---|---|---|---|---|---|
| 1 | Shared Types & Core FSM | `robo_rover_lib` power types + `SttState::Standby`; `common/power_service` `DoraCtl` (`--env`, retries, NDJSON `"Running"`), FSM (incl. partition reconcile & active `SetCycleInterval`), atomic store, pruner, unit tests | Done (2026-12-10) | 7.5h | [phase-01](./phase-01-shared-types-and-power-core.md) |
| 2 | Zenoh Link & Health | Zenoh `:7449` (`power/{entity}/cmd,state`), loopback HTTP/SSE (`:3031`/`:3032`), cycle timer (SSE after rover accept), `POWER_BOOT_MODE=standby` restore, partition reconcile, integration tests | Done (2026-12-10) | 6h | [phase-02](./phase-02-zenoh-link-and-health.md) |
| 3 | Node ParamUpdate Handlers | Parallel `Event::ParamUpdate` (`power_mode`) + `cycle_clip`/`standby` boot on 4 rover heavy nodes (F2 `stream_wanted`) + `central-speech-recognizer` (single in-flight loader) | Done (2026-12-10) | 7.5h | [phase-03](./phase-03-node-param-update-handlers.md) |
| 4 | Web-Bridge & UI Controls | Loopback HTTP+SSE client, `pre_stopping` + post-settle Stop re-send + recording stop before Standby, `not_selected_rover` guard, local `clip_seconds` timer + first-frame wait, `voice_status`-driven TTS replay, scheduler feedback, UI contract | Done (2026-12-10) | 8h | [phase-04](./phase-04-web-bridge-and-ui.md) |
| 5 | Docker/Native Wrapper & Spike | Entrypoints `exec /app/bin/power_service`, `init: true`, `/health`, `DORA_COORDINATOR_PORT=6014`, workstation `POWER_ZENOH_*=127.0.0.1:7449`, state volumes, `prune-dora-out.sh`, dual-daemon spike | Done (2026-12-10) | 4h | [phase-05](./phase-05-docker-native-wrapper-and-spike.md) |
| 6 | Docs & Runtime Acceptance | `CLAUDE.md`, `docs/codebase-summary.md`, `common/power_service/README.md`, `docker/README.md`; approval-gated workstation acceptance suite | Done (2026-12-11) | 3h | [phase-06](./phase-06-docs-and-runtime-acceptance.md) |

## Ownership & Sequencing

- **`common/web_bridge/src/main.rs` strict serial chain**: `web-bridge-power-client-and-gating` → `web-bridge-cycle-clip-and-wake-resync`.
- **Parallel disjoint tracks (Phase 03)**: `param-update-gst-camera`, `param-update-audio-capture`, `param-update-audio-playback`, `param-update-edge-voice`, and `param-update-central-stt` run in parallel after `power-shared-types` (and Step 0 blocker).
- **Single-writer files**: `Cargo.toml` (`power-service-core-fsm`), `Makefile` (`docker-power-service-integration`), `CLAUDE.md` (`docs-power-service-and-runbooks`).
- **Verification policy**: Host busy — NO `cargo`, `dora`, `docker`, `make`, or `pnpm` commands without explicit user approval.

## Related Plans & Blockers

| Plan | Relation | Handling |
|---|---|---|
| `plans/261209-0239-standby-prereq-fixes` | **BLOCKER** (Step 0: D1b 500ms stale-servo timeout + D1c Stop on `Event::Stop`, F2 audio `stream_wanted`/`rebuild_backoff`, F3 keepalive, F4 `scripts/prune-dora-out.sh`, F6 `web_bridge` Notify) | Must complete before Phases 03/04/05 |
| `plans/260326-0157-web-bridge-auth-improvements` | **Writable overlap** (`in_progress`; `web_bridge/src/main.rs`) | Serialize — never run concurrently with Phase 04 |
| `plans/260916-1358-recording-duration-limit-deadlock-fix` | **Writable overlap** (`pending`; `recording_types.rs`, `media_recorder`, `recording-socket.rs`) | Serialize with Phase 04; 10 s cycle clips stay below 28 s ceiling |
| `plans/260718-2303-recorder-queue-and-elapsed-timer-fix` | Informational (`in-progress`, Phase 3 blocked) | Preserve `main.rs:5874` durable manual-stop retry |
| `plans/260717-0856-rover-media-recording-control` | Informational (`pending` two-rover check) | Reuse `RecordingSessionAction` & `MediaDemandRegistry` unchanged |
| `plans/261208-0748-power-lifecycle-measurement` | **Superseded** | No power measurement in scope |

## Key Risks & Unresolved Questions

- **Risks**: (1) `network_mode: host` dual-daemon `:53291` dynamic-node port (warning-only for static dataflows, gated by Phase 05 spike + `--local-listen-port` fallback). (2) Single-selected-rover limit (OQ1): power commands for non-selected entities rejected `not_selected_rover` until `orchestra/zenoh_bridge` supports per-command routing. (3) Pre-stop without Emergency latch mitigated by `pre_stopping` gate + active-recording stop + `DisableDetection`/Stop + 600ms settle + post-settle Stop re-send + 100ms flush + D1c `Event::Stop`. (4) `Dockerfile.*` add `curl` and `dora:dora` ownership on `/var/lib/robo-fleet`. Rollback = `git revert` per commit.
- **Phase 04 closure:** On 2026-12-10, closed the `/v1/power/cmd` client timeout floor at 185 s (`>= 180 s`) and completed Review Cycle 2 (9/10, 0 critical, 0 warnings); `evc-tester` verified 154 backend + 241 UI tests (395/395).
- **Review follow-ups:** Final review W1 (lost-reply/equal-timestamp reconciliation race) and W2 (7-day future-clock skew) were addressed; clock rollback, shared-actor blocking, and Zenoh transport-auth findings are documented in Phase 06. Phase 06 runtime acceptance is complete; four Medium and one Low review items remain owner-deferred.
- **Phase 04 non-blocking follow-ups (tracked for Phase 06 / post-Phase-04 cleanup):**
  - **Cycle 2 Suggestion 1** (`common/web_bridge/src/power_client.rs:155-196`): Clone `Option<UnboundedSender>` before acquiring `states.write()` and send before dropping the guard for strict FIFO ordering under microsecond HTTP/SSE races.
  - **Cycle 2 Suggestion 2** (`common/web_bridge/src/cycle_clip.rs:334-345`): Mirror the `still_stopping` re-check from `enqueue_cycle_stop` in `on_video_frame` after `admit_internal(&request_id)` so concurrent shutdown releases `request_id` immediately instead of at the 15 s sweep.
  - **Deferred S1** (`common/web_bridge/src/main.rs:1565-1567`): Broadcast `reply.snapshot` to all sockets only when `reply.accepted` is `true`.
  - **Deferred S2** (`common/web_bridge/src/main.rs:5687`): Log a warning when `admit_internal` fails instead of ignoring the error (`cycle_clip.rs` already logs `warn!`).
  - **Deferred S3** (`robo-control-app/src/components/pages/RoboRoverControl.tsx:1226` and `TranscriptionDisplay.tsx:102`): Allow stopping already-active audio in `TranscriptionDisplay` during Light Sleep / Standby.
  - **Deferred S5** (`common/web_bridge/src/cycle_clip.rs:220-271`): Insert `ActiveCycle` into `cycles` before spawning the first-frame replay task.
- **Secrets**: Never read/print `.env`; no `set -x` or env dumps in scripts.
- **Phase 06 closure (2026-12-11):** Task 1 documentation and Task 2 runtime acceptance are complete. Task 2 and Cycle 2 closure evidence, including Option B + C1 + C2, the live SE8 fix, workspace clippy cleanup, and review outcomes, is recorded below and in [the acceptance report](../reports/acceptance-261211-standby-power-service.md) and [the Cycle 2 merge-risk assessment](../reports/merge-risk-261211-phase-06-docs-and-runtime-acceptance-3.md). Four Medium and one Low post-Phase-06 review items are owner-deferred; details are in [Phase 06](./phase-06-docs-and-runtime-acceptance.md).
- **Phase 05 closure:** Completed 2026-12-10 across commits `253b4b8`, `fb0f9b8`, and `ba21c08`; Owner Decision #1 selected `POWER_MANAGED_ROVERS`. Step 3a config checks passed (6/6); Step 3b workstation dual-daemon spike passed with clean teardown and no Fallback A/B needed. Review Cycle 2 scored 9.5/10 (0 critical, 0 warnings).
- **Phase 05 non-blocking follow-ups (tracked for Phase 06):**
  1. `docker/docker-compose.yml:114,214`: add `--max-time 5` to `curl -fsS` healthcheck probes.
  2. `docker/scripts/entrypoint-rover.sh:292`: fall back `POWER_DATAFLOW_NAME` to `${ENTITY_ID:-rover-kiwi}`.
  3. `Makefile:295,308`: optionally check for `./target/release/power_service` before execution and provide a build hint.
  4. `Makefile`, `docker/Cargo.orchestra.toml`, `docker/Dockerfile.orchestra`, `docker/Dockerfile.rover-kiwi`: normalize pre-existing mixed CRLF/LF line endings.
  5. `Makefile:49-52`: document the `POWER_STATE_FILE` override in `make help` and Phase 06 runbooks.
  6. **Resolved (2026-12-11):** Runtime acceptance explicitly asserted exit code `0` for `docker exec robo-rover-kiwi env DORA_COORDINATOR_PORT=6014 dora list --format json` during Standby both before and after `docker restart robo-rover-kiwi robo-orchestra` (acceptance report).

## Validation Summary

**Validated:** 261209 · **Questions asked:** 4 (prompt mode)
- OQ3 loopback `127.0.0.1:3031` power API: no auth (single-operator host trust).
- OQ4 external UI legacy power files: replace with new contract.
- `PRE_STOP_SETTLE_MS`: 600 ms default. Cycle clips: `RECORDING_ROOT/standby-cycles/`.
- Phase 02/03 cycle-three review completed 2026-12-10; its two warnings and two suggestions remain open as follow-ups in Phases 04/06.
- Phase 04 completed 2026-12-10: timeout floor 185 s (`>= 180 s`), Review Cycle 2 9/10 (0 critical, 0 warnings), and `evc-tester` 395/395 backend + UI tests. Six non-blocking Phase 04 follow-ups are tracked in the Phase 04 plan and below.
- Phase 05 completed 2026-12-10: Step 3a config checks passed (6/6); Step 3b workstation dual-daemon spike passed with clean teardown and no Fallback A/B needed; Review Cycle 2 scored 9.5/10 (0 critical, 0 warnings).
- Phase 06 Task 2 + Cycle 2 closure (2026-12-11): Option B + C1 + C2 + live SE8 fix + Cycle 2 workspace clippy cleanup (`41f673b..6816ca4`); `evc-tester` PASS (622 passed, 0 failed, 3 ignored; `cargo clippy --workspace --all-targets -- -D warnings` 0 diagnostics; `cargo fmt --all -- --check` PASS); 7/7 live native + Docker acceptance ([acceptance report](../reports/acceptance-261211-standby-power-service.md)); Cycle 2 `evc-code-reviewer` 9.5/10 APPROVED; Merge Risk low ([assessment](../reports/merge-risk-261211-phase-06-docs-and-runtime-acceptance-3.md)).

- **Owner-deferred post-Phase-06 items:** Four Medium findings and one Low note remain deferred by the owner; see Phase 06 for exact files, locations, and details.
