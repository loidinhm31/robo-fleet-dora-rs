---
title: "Migrate robo-fleet to dora-rs v1.2.0"
description: "Move all Rust nodes, toolchain, Docker images, CLI usage and docs from dora 0.5.0 to dora 1.2.0 per upstream migration-from-0.x guide; lockstep cutover on both machines."
status: completed
priority: P2
effort: 12h
branch: feat/dora-1-2-0-migration
tags: [dependency-upgrade, dora, rust, docker, toolchain, zenoh]
created: 2026-12-04
---

# Migrate robo-fleet to dora-rs v1.2.0

## Overview
The repo pins `dora-node-api`/`dora-core` 0.5.0 (`Cargo.toml:38-39`, `docker/Cargo.*.toml`), Rust 1.88.0, and `dora-cli` 0.5.0 in both Dockerfiles. dora 1.x speaks a different wire protocol (postcard plus a WebSocket control plane), so the upgrade must be **big-bang and lockstep**: rebuild the CLI, the daemon and every node on both orchestra and rover.

dora 1.2 also adds two behaviours this repo trips over:
- every node opens its own **zenoh** data-plane session;
- `dora run` **builds before it runs**.

Upstream guide: https://github.com/dora-rs/dora/blob/main/docs/migration-from-0.x.md. Evidence: [reports/research-dora-1-2-0-migration-evidence.md](reports/research-dora-1-2-0-migration-evidence.md). Review: [reports/red-team-review.md](reports/red-team-review.md).

## Key decisions
| # | Decision | Why |
|---|---|---|
| D1 | Use `dora-node-api = { version = "1.2.0", features = ["arrow-v59"] }`; code imports `dora_node_api::arrow_v59` | Native Arrow. Existing `BinaryArray`/`StringArray` sends keep working. The probe resolved arrow 59.3.3. |
| D2 | Drop every direct `arrow = "53"/"54"` dependency | Arrays from another Arrow major are not `IntoArrow`, and arrow 53 no longer compiles. |
| D3 | Drop `dora-core` from the workspace and the 5 member manifests | Upstream says it is unsupported as a direct dependency. Only `dora_node_api::dora_core::config::DataId` is used, and it still exists. |
| D4 | Rust 1.100.1 in the toolchain file, CI and `rust:1.100.1-bookworm` | User's current stable (validation); dora's MSRV is 1.95. |
| D5 | Read inputs via `data.as_array()` | `DoraArray` has no `Deref`. |
| D6 | Keep `eyre::Result` signatures | Smallest diff. Fix only the sites the compiler rejects. |
| D7 | Leave YAML unchanged except D9, unless `dora validate` fails | Survey found no removed keys and all ids are valid. |
| D8 | `pybullet_sim` (disabled): bump metadata only | It needs Python ≥3.11 and `dora-rs>=1.2,<2`. |
| D9 | Bridges read **`BRIDGE_ZENOH_CONFIG`**, not `ZENOH_CONFIG`. Remove `ZENOH_CONFIG` from compose. | zenoh/dora 1.2 read `ZENOH_CONFIG` for every node's own session and the daemon. The daemon refuses it in a descriptor `env:`. The orchestra config listens on `:7447`, so there would be a port clash with the bridge, and the rover's dora data plane would route over the WAN. |
| D10 | Docker entrypoints strip `build:` lines before `dora run` | 1.2 `dora run` runs every `build:` first, and the runtime image has no cargo. |

## Phases
| Phase | Name | Status | Depends |
|---|---|---|---|
| 01 | [Toolchain and manifests](phase-01-toolchain-and-manifests.md) | done (2026-12-05) | – |
| 02 | [Port Rust node sources](phase-02-port-rust-node-sources.md) | DONE (2026-12-05 15:58 +07) | 01 |
| 03 | [Docker, CI and Python packaging](phase-03-docker-ci-and-python-packaging.md) | DONE (2026-12-05 23:05 +07) | 02 |
| 04 | [Runtime cutover, validation and docs](phase-04-runtime-cutover-validation-and-docs.md) | DONE (2026-12-06 04:16 +07) | 03 |

<!-- evcrate-progress:start -->
Tasks: 10/10 completed; remaining: 0.
<!-- evcrate-progress:end -->

## Preconditions / related plans
- **Uncommitted work:** `main` (HEAD 860b90d) has 3 real edits: the `gleanOak`→`gleanHub` DB name in `Makefile`, `docker/docker-compose.yml` and `rover-kiwi/rover-kiwi-direct-dataflow.yml`. Phases 03 and 04 edit two of these files. The user commits them on `main`, staging only those 3 paths (not `-a` or `-A`, because restoring the 353 exec bits brings back mode-only diffs). Then they branch `feat/dora-1-2-0-migration` before Phase 01. The plan never commits.
- **Host:** ALSA and GStreamer dev are installed; the user runs `sudo apt install -y nasm` before Phase 01.
- **Writable overlap (serialize):**
  - `plans/260916-1358-recording-duration-limit-deadlock-fix/` (media_recorder).
  - `plans/260326-0157-web-bridge-auth-improvements/` and `plans/260718-2303-recorder-queue-and-elapsed-timer-fix/` (web_bridge, media_recorder).
  - Decided: pause them, land this migration first, then rebase them onto the 1.2 API.
- **Pre-existing, out of scope:**
  - 17 rustfmt diffs (identical on 1.88 and 1.97).
  - New 1.2 `Event` variants (`NodeFailed`, …) are ignored by the existing `_ =>` arms. Follow-up backlog.

## Rollback
1. With the **1.2 CLI** still installed, run `dora down` on both machines, then `pgrep -a dora` (must be empty).
2. `git checkout main` and `cargo install dora-cli --version 0.5.0 --locked`.
3. Rebuild nodes and images on **both** machines. Zenoh moves with dora, so rollback is lockstep too.

`~/.dora/coordinator.redb` is inert for 0.5. No data migration is needed.

## Status
- Red-team review: 13 findings (2 critical, 2 high, 5 medium, 4 low), all accepted and propagated; see [triage](reports/red-team-review-triage.md). No follow-up review: validation changes (gate removal, toolchain pin, nasm, sequencing) add no new trust or runtime risk. Validation: done, see below.

## Validation Summary
**Validated:** 2026-12-05, two rounds · **Questions asked:** 9 (all answered)
- Latency: no regression gate and no 0.5 benchmark. Goal is to leave 0.x. 1.2 numbers are recorded for information (Phase 01 and 04 revised).
- Test rig: workstation + USB camera; two-machine link simulated through the compose loopback ports.
- Pending gleanHub edits: the user commits them on `main` before branching.
- ARM64: amd64 workstation only; the ARM build is a follow-up (Phase 03 revised).
- Toolchain: pin 1.100.1 (D4). Host: nasm installed, so the native gate has no exclusions.
- Overlapping plans: migrate first, rebase them after.
- dora daemon multicast: default; turned off only if the Phase 04 check shows it linked to a bridge (pre-approved).
- Reviewer `chmod a-x` on 353 files: not intended. The user restores +x using [reports/reviewer-chmod-353-files.txt](reports/reviewer-chmod-353-files.txt).

## Phase 02 carried-over risks
- Compose's container-wide `ZENOH_CONFIG` was removed in Phase 03; this risk is resolved.
- dora 1.2 runtime and Arrow receive-latency verification remain in Phase 04.
- `eyre {:#}` cause-chain logging remains deferred; the backlog note now tracks the remaining `LD_LIBRARY_PATH` path remediation.
- Mongo integration tests were not exercised because `SCHEDULER_TEST_MONGODB_URI` was unset.
- The `media_recorder` paced A/V test flaked once under load; it passed in both subsequent workspace gate runs.

## Phase 03 carried-over risks
- The zenoh SHM provider falls back to heap buffering on OS error 12; Docker's default `/dev/shm` is 64 MB, and `mem_limit` may also contribute. Phase 04 should check latency impact.
- The workstation overlay is Podman-only (`userns_mode: keep-id`, `group_add: keep-groups`); Docker Engine needs a compatible overlay before Phase 04 runs on Docker.
- The ARM64 rover image is blocked until an aarch64 ONNX Runtime bundle is staged.
- CI fmt on Rust 1.100.1 still reports 17 pre-existing rustfmt hunks.

## Phase 04 accepted deviations
Approved at final review gate ("Approve with noted issues", 3 review cycles: 7 → 8 → 9/10, 0 critical).
- Servo output after Orchestra stop unobserved (cutover row 6: `gst-camera` capture/vision continued, `visual-servo-controller` emitted 0 telemetry/command log lines).
- No fresh tracked benchmark TSV (`v4l2-ctl` unavailable); vision worker p50 99.2 ms vs <5 ms tracking budget (tracked in `BACKLOGS.md` as DORA-010).
- `web_bridge` `0.0.0.0:3030` bind + default credentials tracked as DORA-009 (P1), not fixed in this migration.
- No real two-machine rig or ARM64 run (workstation amd64 only).
- Rover zenoh endpoint `100.91.26.60:7447` intent unconfirmed (single-host localhost override used).
- Scope exceptions approved: workstation compose overlay Docker-Engine fix (`docker/docker-compose.workstation.yml`) and `BACKLOGS.md` append (DORA-009..011).
- `DORA_ZENOH_MULTICAST=off` lever applied (plan step 5b; pre-approved at validation).
- Evidence: [runtime-cutover-report.md](reports/runtime-cutover-report.md), [evc-tester-261206-0350-phase-04-reverification-2.md](reports/evc-tester-261206-0350-phase-04-reverification-2.md), [evc-code-reviewer-261206-0405-phase-04-review-cycle-3.md](reports/evc-code-reviewer-261206-0405-phase-04-review-cycle-3.md), [merge-risk-261206-dora-rs-v1-2-0-migration-phase-04-3.md](../reports/merge-risk-261206-dora-rs-v1-2-0-migration-phase-04-3.md).
