# Phase 06: Documentation & Approval-Gated Runtime Acceptance

## Context Links

- Overview: [plan.md](./plan.md)
- Phase 01–05: [phase-01](./phase-01-shared-types-and-power-core.md), [phase-02](./phase-02-zenoh-link-and-health.md), [phase-03](./phase-03-node-param-update-handlers.md), [phase-04](./phase-04-web-bridge-and-ui.md), [phase-05](./phase-05-docker-native-wrapper-and-spike.md)
- Brainstorm acceptance criteria: `plans/reports/brainstorm-261207-2334-deep-sleep-power-mode.md` (§9, §20.2)
- Red-team review (Rev 1): `plans/reports/evc-code-reviewer-261209-0339-standby-power-service-plan-review.md` (F1, F3, F4, F5, F6, F8, OQ1, OQ2)
- Blocker plan (Step 0): `plans/261209-0239-standby-prereq-fixes/phase-06-docs-and-verification.md`
- Source evidence:
  - `CLAUDE.md` (run instructions, architecture, env vars, Socket.IO events)
  - `docs/codebase-summary.md` (only existing file under `docs/`)
  - `docker/README.md` (container deployment runbook)

## Overview

- **Priority**: P2 (Finalizes operator/developer docs and proves end-to-end runtime behavior on this workstation once user approves execution)
- **Status**: Done (2026-12-11)
- **Effort**: 3h (`docs-power-service-and-runbooks`: 1h, `runtime-acceptance-standby-suite`: 2h)
- **Goal**: Document native and Docker `power_service` run instructions, port plan, env vars (`--env POWER_BOOT_MODE=awake|cycle_clip|standby`), single-selected-rover limit (OQ1), and architecture in `CLAUDE.md`, `docs/codebase-summary.md`, `common/power_service/README.md`, and `docker/README.md`, then execute the approval-gated end-to-end workstation acceptance suite covering Light Sleep, Standby/Wake (including post-settle Stop with active servo and non-wedged `media_recorder`), 10 s Cycle Clip, Partition Auto-Wake + Orchestra reconciliation, Native Restart during Standby (`POWER_BOOT_MODE=standby`), Docker Restart keeping Standby, and `out/` Log Pruning (keep 10).

## Key Insights

- `docs/` currently contains ONLY `docs/codebase-summary.md`; update `CLAUDE.md`, `docs/codebase-summary.md`, `docker/README.md`, and add `common/power_service/README.md`.
- All runtime acceptance runs happen on this single x86_64 workstation (Orchestra + Rover) with **no power measurement** and **no OS deep sleep**. Time-dependent flows (15-min cycle interval and 30-min partition wake) are verified deterministically via short one-shot env overrides while confirming production defaults (`900 s` / `1800 s`) and `min 300 s` validation.

## Requirements

### Task 1 (`docs-power-service-and-runbooks`)
1. **`CLAUDE.md`** (coordinate after Step 0 Phase 06 `docs-priority-and-log-pruning`):
   - Native `power_service` run order (`DORA_ZENOH_MULTICAST=off dora up` once; Orchestra `POWER_ROLE=orchestra POWER_MANAGE_DAEMON=true`, Rover `POWER_ROLE=rover POWER_MANAGE_DAEMON=false`; each owns only its dataflow name; never `dora down` on Standby).
   - Rev 9 variant `a-alt` overview, port map (`:3030`, `127.0.0.1:3031`, `127.0.0.1:3032`, `:6013`, `:6014`, `:7447`/`:7448`, `:7449`), `POWER_*` env vars (including `POWER_BOOT_MODE=awake|cycle_clip|standby` via `dora start --env`), `power_*` Socket.IO events, single-selected-rover limit (`not_selected_rover`, OQ1), and corrected external UI checkout path (`/home/loidinh/WS/glean-hub/embed-app/robo-control-app`).
2. **`common/power_service/README.md`**:
   - Architecture diagram (ASCII), state transition table (including `RoverStateReported(Active)` reconciliation & `SetCycleInterval` in `Active`/`LightSleep`), env var reference, native dual-role runbook, Docker deployment & `/health` semantics, single-selected-rover limit (OQ1), troubleshooting (`dora list`, `power-state.json`, `:53291` warning note).
3. **`docs/codebase-summary.md`** (`<= 800` LOC):
   - Add `common/power_service`, `robo_rover_lib/src/types/power_types.rs`, node `Event::ParamUpdate` + `POWER_BOOT_MODE` support, and `web_bridge` power/cycle-clip modules.
4. **`docker/README.md`**:
   - Update entrypoints (`exec /app/bin/power_service`), `init: true`, `DORA_COORDINATOR_PORT=6014`, workstation `127.0.0.1:7449` overrides (F4), `/health` checks staying healthy in Standby, named state volumes (`orchestra-power-state`, `rover-power-state`), and `prune-dora-out.sh` keep 10.

### Task 2 (`runtime-acceptance-standby-suite` — approval-gated)
Verify all 7 end-to-end scenarios on this workstation and record exact command outputs/evidence:
1. **Light Sleep**: Send `SetLightSleep` -> within 5 s: `fuser /dev/video0` empty, ALSA PCM capture/playback closed, `edge-voice` & `gst-camera` RSS drops, Rover stays `"Running"` in `dora list`, rover control commands (incl. `voice_command_audio`) rejected with `rover_in_light_sleep`; send `Wake` -> active within 3 s, video/audio/TTS resume with unchanged PIDs.
2. **Standby & Instant Wake (Variant a-alt, F1 + F3 + F8 + OQ1)**:
   - Confirm non-selected entity `SetStandby` returns `not_selected_rover` (OQ1).
   - With visual servoing active AND an active manual recording running: send `SetStandby` -> verify `pre_stopping` blocks concurrent drive commands, active recording finalizes cleanly (`Completed`), `rover_controller` emits the post-600ms-settle `Stop` (F3), within 20 s `rover-kiwi` leaves `dora list` (zero rover PIDs), `orchestra` stays running, Socket.IO `:3030` never drops, `central-speech-recognizer` reports `SttState::Standby` and drops ~200 MiB RSS, clip library remains browsable, rover commands rejected `rover_in_standby`.
   - Send `Wake` -> `rover-kiwi` starts (`--env POWER_BOOT_MODE=awake`), STT reloads `Ready`, open viewer resumes automatically (SE8), custom TTS config replays when `voice_status` arrives (`applied_revision == desired_revision`, F8), and starting a new manual recording succeeds with **no `AlreadyRecording` wedge** (F1).
3. **Standby Cycle Clip & Wake-During-Clip (F1 + F2 + F6)**:
   - Confirm `< 300 s` interval rejected; trigger cycle tick -> Rover starts with `--env POWER_BOOT_MODE=cycle_clip` (verify `edge-voice` stays `Unavailable` with no Supertonic load, `audio-playback` stays silent), `CycleClipManager` waits for first `video_frame` then records a 10 s (±1 s) playable H.264/AAC MP4 under `RECORDING_ROOT/standby-cycles/` (verified with `ffprobe`), waits for terminal status before stopping Rover back to `Standby`, and leaves `media_recorder` un-wedged (subsequent clip or manual recording succeeds with no `AlreadyRecording`, F1).
   - Trigger UI `Wake` mid-`CycleClip`: partial clip finalized on disk (`ffprobe` valid), Rover restarts `--env POWER_BOOT_MODE=awake`, Orchestra STT reloads `Ready`, state settles `Active`.
4. **Partition Auto-Wake & Orchestra Reconciliation (F5)**: Set `POWER_PARTITION_WAKE_SECS=30` on Rover `power_service`, enter `Standby`, stop Orchestra `power_service` -> after ~30 s Rover autonomously wakes `rover-kiwi` to `Active` (`PartitionAutoWake`); restart Orchestra `power_service` (holding persisted `Standby`) -> Orchestra receives Rover's `Active` heartbeat, cancels cycle timer, reloads STT `"active"`, persists `Active`, and unblocks UI controls.
5. **Native Restart During Standby (OQ2)**: Enter `Standby`, kill and restart both `power_service` processes (stopping `orchestra` first to test cold start) -> Rover stays stopped (`Standby`), Orchestra starts with `--env POWER_BOOT_MODE=standby` so `central-speech-recognizer` enters `SttState::Standby` directly with zero ~200 MiB Sherpa load spike, `/health` returns `200 OK`, cycle timer re-armed.
6. **Docker Container Restart Keeps Standby (F4 + OQ2)**: Verify `ss -tlnp` confirms `:3031`, `:3032`, and workstation `:7449` bind `127.0.0.1` only (F4); enter `Standby`, run `docker restart robo-rover-kiwi robo-orchestra` -> both containers return `healthy`, named volumes keep `Standby` (Rover stays stopped, Orchestra STT boots in `standby`), UI Wake subsequently wakes Rover cleanly.
7. **Log Pruning Keep 10**: Run repeated start cycles (or seed >10 dummy UUID dirs in `out/`) -> confirm `prune-dora-out.sh --keep 10` runs before each `dora start` in native & Docker and `out/` has `<= 10` UUID directories.

## Architecture & Non-Goals

- **Non-goals**: No hardware power measurement (Wh/W); no OS suspend/halt/Pi RTC alarm; no hardware power button; no ARM64 Docker build.

## Related Code Files

- **Modify (`docs-power-service-and-runbooks`)**:
  - `CLAUDE.md`
  - `docs/codebase-summary.md`
  - `docker/README.md`
- **Create (`docs-power-service-and-runbooks`)**:
  - `common/power_service/README.md`
- **Verification-only (`runtime-acceptance-standby-suite`)**:
  - `allowed_files: []`

## Implementation Steps

### `docs-power-service-and-runbooks`
1. Update `CLAUDE.md` with native `power_service` run order, Rev 9 variant `a-alt` overview, port map, `POWER_*` / `POWER_BOOT_MODE` env vars, `power_*` Socket.IO events, single-selected-rover limit (OQ1), and external UI checkout path.
2. Create `common/power_service/README.md` documenting FSM (including F5 partition reconcile & F9 active interval updates), CLI `--env` contract, Zenoh `:7449`, loopback HTTP `:3031`/`:3032`, OQ1 limit, and troubleshooting.
3. Update `docs/codebase-summary.md` (`<= 800` LOC).
4. Update `docker/README.md` with entrypoints, `init: true`, `DORA_COORDINATOR_PORT=6014`, workstation `127.0.0.1:7449` (F4), `/health` checks, named volumes, and `prune-dora-out.sh` keep 10.

### `runtime-acceptance-standby-suite`
1. Obtain explicit user approval to build release binaries and execute live native + Docker acceptance checks.
2. Run full workspace test + lint gate (`cargo test --workspace`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo fmt --all -- --check`).
3. Execute acceptance scenarios 1–5 and 7 natively; record exact command outputs, PIDs, `rover_controller` post-settle Stop log, `fuser`, `ffprobe`, and `/health` responses.
4. Execute acceptance scenarios 6 and 7 in workstation Docker compose (`docker-compose.yml` + `docker-compose.workstation.yml`); verify `ss -tlnp` loopback bindings (`127.0.0.1:3031/3032/7449`), `docker restart` preserving `Standby`, and `healthy` status.
5. Clean up test processes/containers (`dora down` / `make down`) without printing `.env` values.

## Todo List

```evcrate-tasks
[
  {
    "id": "docs-power-service-and-runbooks",
    "title": "Document power_service architecture, native/Docker runbooks, ports, single-selected-rover limit, and env vars",
    "blocked_by": [
      "docker-power-service-integration"
    ],
    "allowed_files": [
      "CLAUDE.md",
      "docs/codebase-summary.md",
      "common/power_service/README.md",
      "docker/README.md"
    ],
    "constraints": [
      "Coordinate CLAUDE.md edits after Step 0 Phase 06 (docs-priority-and-log-pruning).",
      "Keep docs/codebase-summary.md under 800 lines.",
      "Document native dual-role dora up ownership, OQ1 single-selected-rover limit (not_selected_rover), --env POWER_BOOT_MODE=awake|cycle_clip|standby, and workstation 127.0.0.1:7449 bind.",
      "Never include real .env secrets or credentials in documentation."
    ],
    "acceptance": [
      "CLAUDE.md covers native and Docker power_service run order, port map, POWER_* env vars, power_* Socket.IO events, OQ1 single-selected-rover limit, and accurate external UI checkout location.",
      "common/power_service/README.md documents FSM (including partition reconcile & active interval changes), CLI --env contract, Zenoh :7449, loopback HTTP :3031/:3032, and troubleshooting.",
      "docs/codebase-summary.md and docker/README.md reflect power_service, ParamUpdate nodes, /health checks, named state volumes, workstation loopback Zenoh, and keep-10 log pruning."
    ],
    "verification": [
      "Approval-gated: wc -l docs/codebase-summary.md (confirm <= 800 lines) and review git diff across all 4 doc files"
    ]
  },
  {
    "id": "runtime-acceptance-standby-suite",
    "title": "Run approval-gated end-to-end workstation acceptance suite (light sleep, standby/wake, cycle clip, partition reconcile, restart, Docker)",
    "blocked_by": [
      "docker-dual-daemon-coexistence-spike",
      "ui-power-controls-and-contract",
      "docs-power-service-and-runbooks"
    ],
    "allowed_files": [],
    "constraints": [
      "Approval-gated: MUST NOT run cargo build/test, dora, docker, or pnpm without explicit user approval on this busy workstation.",
      "Never read or print .env or secret env values during verification or in output logs.",
      "Leave uncommitted models/scripts/setup-models.sh untouched and restore clean idle state (stop test dataflows/containers) after verification."
    ],
    "acceptance": [
      "Full workspace cargo test, clippy (-D warnings), and fmt --check pass.",
      "Light sleep releases camera/mic/speaker/ML/TTS and resumes cleanly with unchanged PIDs.",
      "Standby with active servo + active recording proves rover_controller emits post-600ms-settle Stop (F3), active recording finalizes cleanly, rover-kiwi stops while Orchestra :3030 stays up with SttState::Standby, non-selected entity returns not_selected_rover (OQ1), and Wake restores media + voice_status TTS config replay (F8) with zero media_recorder AlreadyRecording wedge (F1).",
      "Standby cycle records a valid 10s H.264/AAC MP4 (ffprobe) in --env POWER_BOOT_MODE=cycle_clip mode without loading TTS/speaker, returns to Standby without wedging media_recorder, and mid-clip UI Wake saves partial clip and restarts awake.",
      "Partition auto-wake wakes Rover autonomously and Orchestra reconciles back to Active on reconnect (F5); native and Docker restarts during Standby preserve Standby with Orchestra --env POWER_BOOT_MODE=standby (OQ2), ss -tlnp confirms 127.0.0.1 bind for :3031/:3032/workstation :7449 (F4), and out/ pruning keeps <= 10 UUID dirs."
    ],
    "verification": [
      "Approval-gated: cargo test --workspace && cargo clippy --workspace --all-targets -- -D warnings && cargo fmt --all -- --check",
      "Approval-gated: Native acceptance run covering LightSleep, Standby+Wake (with active servo + active recording + TTS config replay + no AlreadyRecording), CycleClip (ffprobe 10s MP4 + wake-mid-clip), PartitionAutoWake + Orchestra reconcile (POWER_PARTITION_WAKE_SECS=30), cold restart in Standby (POWER_BOOT_MODE=standby), and out/ <= 10 dirs",
      "Approval-gated: Docker acceptance run (make up-workstation, ss -tlnp verify 127.0.0.1:3031/3032/7449, enter Standby, docker restart robo-rover-kiwi robo-orchestra, verify healthy + Standby preserved, then UI Wake)"
    ]
  }
]
```

- [x] <!-- evcrate-task:docs-power-service-and-runbooks --> Document power_service architecture, native/Docker runbooks, ports, single-selected-rover limit, and env vars *(Completed 2026-12-11; commits `784c29c..056e3e1`, Review Cycle 3 10/10, `evc-tester` Cycle 4 PASS, Merge Risk low)*
- [x] <!-- evcrate-task:runtime-acceptance-standby-suite --> Run approval-gated end-to-end workstation acceptance suite (light sleep, standby/wake, cycle clip, partition reconcile, restart, Docker) *(Completed 2026-12-11; commits `41f673b..6816ca4`, 7/7 live native + Docker scenarios PASS in `plans/reports/acceptance-261211-standby-power-service.md`, `evc-tester` full-workspace PASS 622/622 + `clippy -D warnings` 0 diagnostics, Cycle 2 `evc-code-reviewer` 9.5/10 APPROVED, Merge Risk low)*

## Success Criteria

- All 4 documentation files are accurate, concise, and free of secrets.
- Every runtime acceptance check (including F1, F3, F4, F5, F6, F8, OQ1, OQ2 proofs) passed with recorded observable evidence in `plans/reports/acceptance-261211-standby-power-service.md`.

## Open Follow-ups and Deferred Acceptance (2026-12-11)

- **Resolved — reconciliation race (review W1/S3):** Orchestra adopts `Standby` from `Active`/`LightSleep`/`Unreachable` and re-adopts it when only the cycle interval differs. For a positive timestamp with a same-boot watermark, reports must be newer, except equal timestamps are accepted in `Unreachable` or `Error`.
- **Resolved — interval reconciliation (review W1):** Reconciled `Active`, `LightSleep`, and `Standby` reports adopt the Rover interval; `SetStandby` without an interval and cycle finish prefer the interval in the Rover reply.
- **Resolved — retired boots (review W2):** Reports from retired `boot_id`s are ignored; Orchestra keeps up to 16 per rover in memory. Any Rover command reply carrying a `Rover` snapshot for that `entity_id` and `boot_id` removes it from the retired list (accepted and `Error` replies also update the watermark; rejected non-`Error` replies un-retire without updating the watermark so the next heartbeat reconciles Orchestra).
- **Resolved — Standby interval update (review W3):** An interval-only reconciliation in `Standby` no longer calls the STT power command.
- **Resolved — `boot_id` validation (review W4):** When present, `boot_id` must be a UUID; invalid snapshots are rejected.
- **Resolved — future clock skew (review W2):** `MAX_ROVER_CLOCK_FUTURE_SKEW_MS` is now 24 hours.
- **Resolved — clock rollback across Rover restarts:** Snapshots carry an optional `boot_id`; timestamps are only ordered within one `boot_id`, and a restarting Rover clamps a saved future `updated_at_ms` to now. Phase 04 TypeScript types should include `boot_id?: string`.
- **Remaining clock limitation:** If a Rover clock more than 24 hours ahead is corrected while its power service keeps running, reports stay ignored until that service restarts and generates a new `boot_id`.
- **Resolved — Standby STT recovery (review W3):** Orchestra in `Error` now recovers cleanly from a later healthy `Standby` report (adopting interval, computing `next_cycle_at_ms`, clearing `last_error`, and confirming STT `"standby"` once all managed rovers are in `Standby`).
- **Resolved — Standby-to-LightSleep reconciliation (review S1):** Orchestra holding stale `Standby` now adopts a Rover's `LightSleep` report, cancels any standby cycle timer (`next_cycle_at_ms = None`), adopts the interval, and restores STT `"active"`.
- **Resolved — Rover clock correction `next_cycle_at_ms` (review S2):** On Rover restart after clock rollback, far-future `next_cycle_at_ms` is clamped/reset alongside `updated_at_ms`.
- **Resolved — delayed report from an unknown boot (review W2):** When Orchestra tracks an active `boot_id`, an unretired report from a different `boot_id` retires the active boot only if its `updated_at_ms` is strictly newer, Orchestra is `Unreachable`, or the active boot has had no heartbeat/reply for `>= ACTIVE_BOOT_STALE_MS` (65 s). Delayed packets from older unseen `boot_id`s are rejected while the live boot is active; genuine Rover restarts and direct command replies still reconcile/reclaim cleanly.
- **Resolved — Per-rover actor isolation:** Per-rover command/scheduler/subscriber lanes in `common/power_service` isolate managed rovers so one slow or hung Rover command cannot block commands, heartbeats, or reconciliation for other managed rovers while preserving per-rover serialization.
- **Resolved — Zenoh loopback default & trust boundary:** `POWER_ZENOH_LISTEN` defaults to loopback `tcp/127.0.0.1:7449` and emits a startup `warn!` when configured on a non-loopback address (`0.0.0.0` or LAN IP) reminding operators that Zenoh `:7449` has no built-in transport authentication; configure TLS/auth via `POWER_ZENOH_CONFIG` before exposing beyond a trusted LAN/VPN.
- **Verified (2026-12-11) — x86_64 workstation native & Docker acceptance:** Live Dora `ParamUpdate`, real camera/ALSA behavior via `lsof`, model-memory release, wake latency, OS signal behavior, Docker workstation restart, and loopback bind are verified in `plans/reports/acceptance-261211-standby-power-service.md`. ARM64/Pi 5 hardware acceptance remains deferred out of scope.

- **Resolved — Cycle 2 Suggestion 1:** `common/web_bridge/src/power_client.rs` clones `Option<UnboundedSender>` before acquiring `states.write()` and sends while holding the guard for strict FIFO ordering.
- **Resolved — Cycle 2 Suggestion 2:** `common/web_bridge/src/cycle_clip.rs` mirrors the `still_starting` re-check in `on_video_frame` after `admit_internal(&request_id)`, releasing `request_id` immediately on concurrent shutdown.
- **Resolved — Deferred S1:** `common/web_bridge/src/main.rs` broadcasts `reply.snapshot` to all sockets only when `reply.accepted` is `true`.
- **Resolved — Deferred S2:** `common/web_bridge/src/main.rs` logs `tracing::warn!` on `admit_internal` failure instead of ignoring it.
- **External Repo (Item #13) — Deferred S3:** `robo-control-app/src/components/pages/RoboRoverControl.tsx:1226` and `TranscriptionDisplay.tsx:102` handled in external repo `robo-control-app`.
- **Resolved — Deferred S5:** `common/web_bridge/src/cycle_clip.rs` inserts `ActiveCycle` into `cycles` before spawning the first-frame replay task.

### Phase 05 Non-Blocking Follow-Ups (Tracked for Phase 06)

1. **Resolved:** `docker/docker-compose.yml:114,214`: added `--max-time 5` to both `curl -fsS` healthcheck probes.
2. **Resolved:** `docker/scripts/entrypoint-rover.sh:292`: fell back `POWER_DATAFLOW_NAME` to `${ENTITY_ID:-rover-kiwi}`.
3. **Resolved:** `Makefile:295,308`: added executable check for `./target/release/power_service` with build hint before execution.
4. **Resolved:** `Makefile`, `docker/Cargo.orchestra.toml`, `docker/Dockerfile.orchestra`, `docker/Dockerfile.rover-kiwi`: normalized mixed CRLF/LF line endings to LF.
5. **Resolved:** `Makefile:49-52`: documented `POWER_STATE_FILE` override in `make help` and Phase 06 runbooks.
6. **Resolved (2026-12-11):** Runtime acceptance explicitly asserted exit code `0` for `docker exec robo-rover-kiwi env DORA_COORDINATOR_PORT=6014 dora list --format json` during Standby both before and after `docker restart robo-rover-kiwi robo-orchestra` (`plans/reports/acceptance-261211-standby-power-service.md`).

### Owner-Deferred Post-Phase-06 Follow-Ups (Cycle 1/2 Review)

- **Medium — `common/power_service/src/state_machine/orchestra_cycle.rs:203-235`:** Multi-rover `finish_cycle` returning the last active/clip rover to `Standby` does not check `all_other_rovers_in_standby` before unloading STT to `"standby"`.
- **Medium — `common/power_service/src/zenoh_link.rs:217-240`:** `warn_non_loopback_listeners` inspects array-valued `listen.endpoints` in `POWER_ZENOH_CONFIG` but skips Zenoh 1.x mode-keyed maps such as `listen.endpoints.peer`.
- **Medium — `common/web_bridge/src/main.rs:5953-6034`:** SE8 wake media resync lacks per-entity wake-generation cancellation across rapid `<11.5 s` `Wake -> Standby -> Wake` flips; a late pre-wake buffered frame could terminate resync early.
- **Medium — `common/power_service/src/zenoh_link/pubsub.rs:377-400`:** The per-entity bounded forwarder (`cap=64`) drops the newest snapshot when full (approximately 32-minute stall).
- **Low — `common/power_service/src/zenoh_link/pubsub.rs:382-384,395-400`:** `TrySendError::Closed(snap)` already carries `snap.entity_id`, making `entity_id_from_key` redundant but functionally identical.

## Risk Assessment

- **Workstation hardware contention during live tests**: Confirm `/dev/video0` and audio device availability before Light Sleep / Cycle Clip runs.
- **Test-only short intervals left in defaults**: Pass short overrides via one-shot shell env only, keeping checked-in defaults (`900 s` / `1800 s`).
- **Rollback**: Revert `docs-power-service-and-runbooks` commit; runtime acceptance modifies no tracked files.

## Security Considerations

- Acceptance logs must never dump `.env`, `JWT_SECRET`, or `MONGODB_URI`.
- Confirm via `ss -tlnp` that `127.0.0.1:3031`, `127.0.0.1:3032`, and workstation `127.0.0.1:7449` are NOT bound on `0.0.0.0`.

## Next Steps

- Phase 06 completed (2026-12-11); the Rev 9 variant `a-alt` standby power-service implementation is ready for merge/PR (only upon separate explicit user Git authorization).
- Future deferred follow-up (real rover hardware): Pi 5 OS Deep Sleep (R1 halt + RTC / suspend-to-RAM), Feetech STS3215 UART safe-stop, multi-rover per-command Zenoh bridge routing, and ARM64 ORT bundle.
