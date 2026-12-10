---
title: "Standby Power Service (Rev 9, Variant a-alt)"
description: "Always-on Rust power_service managing rover Standby/LightSleep/CycleClip, Orchestra STT unload, web-bridge/UI controls, and Docker/native lifecycle."
status: in-progress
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
Tasks: 8/15 completed; remaining: 7.
<!-- evcrate-progress:end -->

## Phases

| # | Phase | Scope | Status | Effort | Link |
|---|---|---|---|---|---|
| 1 | Shared Types & Core FSM | `robo_rover_lib` power types + `SttState::Standby`; `common/power_service` `DoraCtl` (`--env`, retries, NDJSON `"Running"`), FSM (incl. partition reconcile & active `SetCycleInterval`), atomic store, pruner, unit tests | Done (2026-12-10) | 7.5h | [phase-01](./phase-01-shared-types-and-power-core.md) |
| 2 | Zenoh Link & Health | Zenoh `:7449` (`power/{entity}/cmd,state`), loopback HTTP/SSE (`:3031`/`:3032`), cycle timer (SSE after rover accept), `POWER_BOOT_MODE=standby` restore, partition reconcile, integration tests | Done (2026-12-10) | 6h | [phase-02](./phase-02-zenoh-link-and-health.md) |
| 3 | Node ParamUpdate Handlers | Parallel `Event::ParamUpdate` (`power_mode`) + `cycle_clip`/`standby` boot on 4 rover heavy nodes (F2 `stream_wanted`) + `central-speech-recognizer` (single in-flight loader) | Done (2026-12-10) | 7.5h | [phase-03](./phase-03-node-param-update-handlers.md) |
| 4 | Web-Bridge & UI Controls | Loopback HTTP+SSE client, `pre_stopping` + post-settle Stop re-send + recording stop before Standby, `not_selected_rover` guard, local `clip_seconds` timer + first-frame wait, `voice_status`-driven TTS replay, scheduler feedback, UI contract | Pending | 8h | [phase-04](./phase-04-web-bridge-and-ui.md) |
| 5 | Docker/Native Wrapper & Spike | Entrypoints `exec /app/bin/power_service`, `init: true`, `/health`, `DORA_COORDINATOR_PORT=6014`, workstation `POWER_ZENOH_*=127.0.0.1:7449`, state volumes, `prune-dora-out.sh`, dual-daemon spike | Pending | 4h | [phase-05](./phase-05-docker-native-wrapper-and-spike.md) |
| 6 | Docs & Runtime Acceptance | `CLAUDE.md`, `docs/codebase-summary.md`, `common/power_service/README.md`, `docker/README.md`; approval-gated workstation acceptance suite | Pending | 3h | [phase-06](./phase-06-docs-and-runtime-acceptance.md) |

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
- **Review follow-ups:** Final review W1 (lost-reply/equal-timestamp reconciliation race) and W2 (7-day future-clock skew) are tracked in Phase 06; Phase 04 owns the `/v1/power/cmd` client timeout floor (≥180 s). Phase 06 also tracks clock rollback, shared-actor blocking, Zenoh transport auth, and runtime verification gaps.
- **Secrets**: Never read/print `.env`; no `set -x` or env dumps in scripts.
- **Unresolved:** These follow-ups remain open; Phases 04–06 remain pending.

## Validation Summary

**Validated:** 261209 · **Questions asked:** 4 (prompt mode)
- OQ3 loopback `127.0.0.1:3031` power API: no auth (single-operator host trust).
- OQ4 external UI legacy power files: replace with new contract.
- `PRE_STOP_SETTLE_MS`: 600 ms default. Cycle clips: `RECORDING_ROOT/standby-cycles/`.
- Phase 02/03 cycle-three review completed 2026-12-10; its two warnings and two suggestions remain open as follow-ups in Phases 04/06.
