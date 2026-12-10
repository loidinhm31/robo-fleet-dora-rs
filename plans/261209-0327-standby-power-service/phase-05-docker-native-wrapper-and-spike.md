# Phase 05: Docker & Native Wrapper Integration + Dual-Daemon Coexistence Spike

## Context Links

- Overview: [plan.md](./plan.md)
- Phase 02: [phase-02-zenoh-link-and-health.md](./phase-02-zenoh-link-and-health.md) (`power_service` binary, `/health`, Zenoh `:7449`)
- Phase 03: [phase-03-node-param-update-handlers.md](./phase-03-node-param-update-handlers.md) (node `ParamUpdate` + `cycle_clip`/`standby` boot)
- Phase 04: [phase-04-web-bridge-and-ui.md](./phase-04-web-bridge-and-ui.md) (`web_bridge` loopback client + cycle clip)
- Blocker plan (Step 0): `plans/261209-0239-standby-prereq-fixes/phase-04-dora-out-log-pruning.md` (`scripts/prune-dora-out.sh`, Docker handoff)
- Red-team review (Rev 1): `plans/reports/evc-code-reviewer-261209-0339-standby-power-service-plan-review.md` (F4)
- Brainstorm design: `plans/reports/brainstorm-261207-2334-deep-sleep-power-mode.md` (§17.3, §20.2)
- Simplification review: `plans/reports/agy-review-261208-2208-standby-design-simplify.md` (§7)
- Source evidence:
  - `docker/scripts/entrypoint-orchestra.sh:63-125` (`exec dora run /tmp/orchestra-dataflow.yml` at line 125; `EXIT` trap at line 64)
  - `docker/scripts/entrypoint-rover.sh:217-290` (`exec dora run "$DATAFLOW_TMP"` at line 290)
  - `docker/docker-compose.yml:26-109,113-202` (`network_mode: host`, `restart: unless-stopped`, `/proc/*/cmdline` healthchecks)
  - `docker/docker-compose.workstation.yml:1-41` (`:7448` workstation dataflow Zenoh override)
  - `docker/Cargo.orchestra.toml`, `docker/Cargo.rover.toml`
  - `docker/Dockerfile.orchestra:59-115` (`USER dora` UID 1000; NO `curl` currently installed)
  - `docker/Dockerfile.rover-kiwi:54-124,144-216` (dummy stub cache layer; runs as root; NO `curl` currently installed)
  - `dora-cli-1.2.0/src/command/up.rs:93-95,123-184,950-971`, `daemon.rs:73-80,134-135`, `dora-daemon-1.2.0/src/local_listener.rs:31-37`, `dataflow_lifecycle.rs:162-175`

## Overview

- **Priority**: P1 (Enables Docker and native deployment of `power_service` on this single workstation and proves dual-daemon coexistence)
- **Status**: Done (2026-12-10)
- **Effort**: 4h (`docker-power-service-integration`: 3h, `docker-dual-daemon-coexistence-spike`: 1h)
- **Goal**: Package `power_service` and `scripts/prune-dora-out.sh` into both Docker images, replace `exec dora run` with `exec /app/bin/power_service` in both entrypoints, add `init: true`, named state volumes, `/health` healthchecks, rover `DORA_COORDINATOR_PORT=6014`, direct `POWER_ZENOH_LISTEN`/`POWER_ZENOH_CONNECT` `127.0.0.1:7449` overrides in `docker-compose.workstation.yml` (F4), native `Makefile` helpers, and execute an approval-gated spike confirming two coordinator+daemon pairs coexist cleanly on `network_mode: host`.

## Key Insights

- **F4 (Workstation Zenoh loopback override)**: Docker Compose resolves `${VAR:-default}` from host env/`.env` BEFORE merging override files. Setting `ORCHESTRA_POWER_LISTEN` / `ROVER_POWER_ENDPOINT` inside `docker-compose.workstation.yml` does NOT feed back into `POWER_ZENOH_LISTEN` / `POWER_ZENOH_CONNECT` in `docker-compose.yml` — it would leave Orchestra bound publicly on `tcp/0.0.0.0:7449` under `network_mode: host`! Therefore `docker-compose.workstation.yml` MUST override **`POWER_ZENOH_LISTEN`** and **`POWER_ZENOH_CONNECT`** directly with `tcp/127.0.0.1:7449` defaults, verified via `docker compose ... config`.
- **Missing `curl` & volume ownership**: Neither runtime Dockerfile installs `curl`; add `curl` to `apt-get install` in both. Pre-create `/var/lib/robo-fleet` owned by `dora:dora` (UID 1000) in `Dockerfile.orchestra` BEFORE `USER dora`. Use distinct named volumes (`orchestra-power-state`, `rover-power-state`) so Orchestra and Rover state files never collide.
- **Entrypoint trap cleanup**: In `entrypoint-orchestra.sh:64`, remove `$required_files` explicitly and `trap - EXIT` before `exec /app/bin/power_service` so `/tmp/orchestra-zenoh_config.json5` survives.
- **Known Gap — Two coordinator+daemon pairs on `network_mode: host`**:
  - `DORA_COORDINATOR_PORT=6013` (orchestra) vs `6014` (rover), distinct container filesystems (no redb lock clash), ephemeral daemon Zenoh ports (`DORA_ZENOH_MULTICAST=off`), and `:53291` dynamic-node listener `AddrInUse` verified warning-only for static dataflows (`local_listener.rs:31-37`, `dataflow_lifecycle.rs:162-175`).
  - Verified live by approval-gated `docker-dual-daemon-coexistence-spike` with **Fallback A** (spawn `dora coordinator --port 6014` + `dora daemon --coordinator-port 6014 --local-listen-port 53292` directly in `DoraCliCtl::up()`) and **Fallback B** (native shared single daemon `:6013` on workstation; Docker 1-container-per-host in production).

## Requirements

### Task 1 (`docker-power-service-integration`)
1. **Docker workspace manifests**: Add `"common/power_service"` to `docker/Cargo.orchestra.toml` and `docker/Cargo.rover.toml`.
2. **`docker/Dockerfile.orchestra`**: Copy `common/power_service/Cargo.toml`, build `-p power_service`, install `curl` in runtime stage, copy `power_service` binary + `scripts/prune-dora-out.sh` (`chmod +x`), `mkdir -p /var/lib/robo-fleet && chown dora:dora /var/lib/robo-fleet` before `USER dora`, `EXPOSE 3030 7447 7449`.
3. **`docker/Dockerfile.rover-kiwi`**: Copy `common/power_service/Cargo.toml` + dummy `lib.rs`/`main.rs` cache stub, build `-p power_service`, install `curl` in runtime stage, copy `power_service` binary + `scripts/prune-dora-out.sh` (`chmod +x`), `mkdir -p /var/lib/robo-fleet`.
4. **Entrypoints**:
   - `docker/scripts/entrypoint-orchestra.sh`: preserve all preflight/model/Zenoh/YAML prep; delete `$required_files` & `trap - EXIT`; export `DORA_ZENOH_MULTICAST=off`, `POWER_ROLE="${POWER_ROLE:-orchestra}"`, `POWER_DATAFLOW_NAME="${POWER_DATAFLOW_NAME:-orchestra}"`, `POWER_DATAFLOW_YAML="/tmp/orchestra-dataflow.yml"`, `POWER_PRUNE_SCRIPT="/app/scripts/prune-dora-out.sh"`, `POWER_DORA_OUT_DIR="/tmp/out"`, `POWER_STOP_ON_EXIT="${POWER_STOP_ON_EXIT:-true}"`; `cd /tmp`; replace `exec dora run /tmp/orchestra-dataflow.yml` with `exec /app/bin/power_service`. Never add `set -x` or print secrets.
   - `docker/scripts/entrypoint-rover.sh`: preserve all hardware/ALSA/model/ORT/Zenoh/YAML prep; export `DORA_ZENOH_MULTICAST=off`, `POWER_ROLE="${POWER_ROLE:-rover}"`, `POWER_DATAFLOW_NAME="${POWER_DATAFLOW_NAME:-rover-kiwi}"`, `POWER_DATAFLOW_YAML="$DATAFLOW_TMP"`, `POWER_PRUNE_SCRIPT="/app/scripts/prune-dora-out.sh"`, `POWER_DORA_OUT_DIR="/tmp/out"`, `POWER_STOP_ON_EXIT="${POWER_STOP_ON_EXIT:-true}"`; `cd /tmp`; replace `exec dora run "$DATAFLOW_TMP"` with `exec /app/bin/power_service`. Never add `set -x` or print secrets.
5. **`docker/docker-compose.yml` & `docker/docker-compose.workstation.yml` (F4)**:
   - Add `init: true`, keep `restart: unless-stopped`, mount named volumes `orchestra-power-state:/var/lib/robo-fleet` and `rover-power-state:/var/lib/robo-fleet`.
   - `docker/docker-compose.yml` env:
     - Orchestra: `DORA_COORDINATOR_PORT: "6013"`, `POWER_ROLE: orchestra`, `POWER_HTTP_PORT: "3031"`, `POWER_ZENOH_LISTEN: "${ORCHESTRA_POWER_LISTEN:-tcp/0.0.0.0:7449}"`, `POWER_STATE_FILE: /var/lib/robo-fleet/power-state.json`, `POWER_PRUNE_KEEP: "10"`, `POWER_MANAGE_DAEMON: "true"`, `POWER_SERVICE_URL: "http://127.0.0.1:3031"`.
     - Rover: `DORA_COORDINATOR_PORT: "6014"`, `POWER_ROLE: rover`, `POWER_HTTP_PORT: "3032"`, `POWER_ZENOH_CONNECT: "${ROVER_POWER_ENDPOINT:-tcp/127.0.0.1:7449}"`, `POWER_STATE_FILE: /var/lib/robo-fleet/power-state.json`, `POWER_PRUNE_KEEP: "10"`, `POWER_MANAGE_DAEMON: "true"`.
   - `docker/docker-compose.workstation.yml` env **(F4 — direct override!)**:
     - Orchestra: `POWER_ZENOH_LISTEN: "${WORKSTATION_ORCHESTRA_POWER_LISTEN:-tcp/127.0.0.1:7449}"`
     - Rover: `POWER_ZENOH_CONNECT: "${WORKSTATION_ROVER_POWER_ENDPOINT:-tcp/127.0.0.1:7449}"`
   - Healthchecks:
     - Orchestra: keep `/recordings` mount/writable check + replace `/proc/*/cmdline` greps with `curl -fsS http://127.0.0.1:3031/health >/dev/null`.
     - Rover: replace `/proc/*/cmdline` greps with `curl -fsS http://127.0.0.1:3032/health >/dev/null`.
6. **`Makefile`**: Add `run-power-orchestra` / `run-power-rover` native targets (shared `:6013` daemon: Orchestra `POWER_MANAGE_DAEMON=true`, Rover `POWER_MANAGE_DAEMON=false` & `POWER_STOP_ON_EXIT=false`).

### Task 2 (`docker-dual-daemon-coexistence-spike` — approval-gated)
1. Validate merged workstation config (`docker compose ... config`) confirming `POWER_ZENOH_LISTEN: tcp/127.0.0.1:7449` and `POWER_ZENOH_CONNECT: tcp/127.0.0.1:7449` (F4).
2. Build and start both containers on this single workstation (`mongodb`, `orchestra`, `rover-kiwi`).
3. Verify both `/health` (`:3031`, `:3032`) return `200 OK`, `dora list --format json` inside each container shows only its own `"Running"` dataflow (`:6013` vs `:6014`), `:53291` is warning-only, and stopping `rover-kiwi` leaves `orchestra` healthy. Record evidence or escalate Fallback A/B.

## Architecture & Non-Goals

- **Port map (single workstation)**: `:3030` UI Socket.IO; `127.0.0.1:3031` Orchestra `/health` + internal API/SSE; `127.0.0.1:3032` Rover `/health`; `:6013` Orchestra / native shared Dora coordinator; `:6014` Rover Docker Dora coordinator; `:7447`/`:7448` dataflow Zenoh bridges; `127.0.0.1:7449` workstation `power_service` Zenoh (multicast disabled).
- **Non-goals**: ARM64 ORT bundle; Pi systemd unit installation; editing `.env` or `models/scripts/setup-models.sh`.

## Related Code Files

- **Modify (`docker-power-service-integration`)**:
  - `docker/Cargo.orchestra.toml`
  - `docker/Cargo.rover.toml`
  - `docker/Dockerfile.orchestra`
  - `docker/Dockerfile.rover-kiwi`
  - `docker/scripts/entrypoint-orchestra.sh`
  - `docker/scripts/entrypoint-rover.sh`
  - `docker/docker-compose.yml`
  - `docker/docker-compose.workstation.yml`
  - `Makefile`
- **Verification-only (`docker-dual-daemon-coexistence-spike`)**:
  - `allowed_files: []`

## Implementation Steps

### `docker-power-service-integration`
1. Add `"common/power_service"` to `docker/Cargo.orchestra.toml` and `docker/Cargo.rover.toml`.
2. Update `docker/Dockerfile.orchestra` and `docker/Dockerfile.rover-kiwi` (build/copy `power_service`, install `curl`, copy `scripts/prune-dora-out.sh`, pre-create `/var/lib/robo-fleet` with `dora:dora` ownership on orchestra).
3. Update `docker/scripts/entrypoint-orchestra.sh` and `docker/scripts/entrypoint-rover.sh` to export `DORA_ZENOH_MULTICAST=off` + `POWER_*`, clean `$required_files` safely, `cd /tmp`, and `exec /app/bin/power_service`.
4. Update `docker/docker-compose.yml` (`init: true`, named volumes, rover `DORA_COORDINATOR_PORT=6014`, `/health` checks) and `docker/docker-compose.workstation.yml` (direct `POWER_ZENOH_LISTEN` & `POWER_ZENOH_CONNECT` `tcp/127.0.0.1:7449` overrides per F4).
5. Add `run-power-orchestra` / `run-power-rover` native targets to `Makefile`.

### `docker-dual-daemon-coexistence-spike`
1. Request explicit user approval before running any Docker command.
2. Run `make validate-compose && make validate-workstation-compose` and confirm `docker compose ... config` resolves `POWER_ZENOH_LISTEN: tcp/127.0.0.1:7449` and `POWER_ZENOH_CONNECT: tcp/127.0.0.1:7449` (F4).
3. Build and launch workstation compose stack; probe `:3031/health`, `:3032/health`, `dora list --format json` on `:6013`/`:6014`, daemon logs for `:53291` warning-only behavior, and rover stop isolation.
4. Confirm pass or escalate Fallback A/B.

## Todo List

```evcrate-tasks
[
  {
    "id": "docker-power-service-integration",
    "title": "Wire power_service, prune-dora-out.sh, /health checks, state volumes, DORA_COORDINATOR_PORT=6014, and workstation 127.0.0.1:7449 overrides into Docker and Makefile",
    "blocked_by": [
      "power-service-zenoh-and-http",
      "param-update-gst-camera",
      "param-update-audio-capture",
      "param-update-audio-playback",
      "param-update-edge-voice",
      "param-update-central-stt",
      "web-bridge-cycle-clip-and-wake-resync"
    ],
    "allowed_files": [
      "docker/Cargo.orchestra.toml",
      "docker/Cargo.rover.toml",
      "docker/Dockerfile.orchestra",
      "docker/Dockerfile.rover-kiwi",
      "docker/scripts/entrypoint-orchestra.sh",
      "docker/scripts/entrypoint-rover.sh",
      "docker/docker-compose.yml",
      "docker/docker-compose.workstation.yml",
      "Makefile"
    ],
    "constraints": [
      "Requires Step 0 Phase 04 (scripts/prune-dora-out.sh) completed first.",
      "In docker/docker-compose.workstation.yml, override POWER_ZENOH_LISTEN and POWER_ZENOH_CONNECT directly with tcp/127.0.0.1:7449 defaults (F4; do NOT rely on ORCHESTRA_POWER_LISTEN/ROVER_POWER_ENDPOINT indirection).",
      "Preserve all existing recording readiness, Sherpa/YOLO/ReID/ORT checks, ALSA/PulseAudio setup, and YAML path rewrites in both entrypoints.",
      "Never add set -x or print .env / secret variables in entrypoints or Makefile.",
      "Ensure /var/lib/robo-fleet is owned by dora:dora (UID 1000) in Dockerfile.orchestra and install curl in both runtime images.",
      "Keep restart: unless-stopped and add init: true on both orchestra and rover-kiwi services.",
      "Approval-gated verification: do not run docker or make commands without explicit user approval."
    ],
    "acceptance": [
      "Both Dockerfiles build and copy power_service to /app/bin/power_service, install curl, copy scripts/prune-dora-out.sh, and create /var/lib/robo-fleet with proper ownership.",
      "Both entrypoints end with exec /app/bin/power_service (no exec dora run) and export DORA_ZENOH_MULTICAST=off and POWER_* configuration.",
      "docker-compose.yml sets init: true, distinct named state volumes, rover DORA_COORDINATOR_PORT=6014, and power_service /health healthchecks.",
      "Merged docker compose -f docker/docker-compose.yml -f docker/docker-compose.workstation.yml --profile mongodb --profile orchestra --profile rover-kiwi config outputs POWER_ZENOH_LISTEN: tcp/127.0.0.1:7449 and POWER_ZENOH_CONNECT: tcp/127.0.0.1:7449 (F4)."
    ],
    "verification": [
      "Approval-gated: bash -n docker/scripts/entrypoint-orchestra.sh docker/scripts/entrypoint-rover.sh",
      "Approval-gated: make validate-compose && make validate-workstation-compose",
      "Approval-gated: docker compose -f docker/docker-compose.yml -f docker/docker-compose.workstation.yml --profile mongodb --profile orchestra --profile rover-kiwi config | grep -E 'POWER_ZENOH_(LISTEN|CONNECT):'"
    ]
  },
  {
    "id": "docker-dual-daemon-coexistence-spike",
    "title": "Run approval-gated spike verifying two coordinator+daemon pairs coexist on network_mode: host (:6013 vs :6014)",
    "blocked_by": [
      "docker-power-service-integration"
    ],
    "allowed_files": [],
    "constraints": [
      "Approval-gated: MUST NOT build or start Docker containers without explicit user go-ahead on this busy workstation.",
      "Read-only verification spike; if a :53291 or Zenoh collision breaks static dataflows, report blocker and escalate Fallback A (direct dora coordinator + dora daemon --local-listen-port) or Fallback B before editing code.",
      "Never print .env or secret env values in spike logs."
    ],
    "acceptance": [
      "Both robo-orchestra (:6013) and robo-rover-kiwi (:6014) containers reach healthy state concurrently under network_mode: host with workstation Zenoh bound to 127.0.0.1:7449.",
      "Each container's dora list shows only its own Running dataflow, and :53291 AddrInUse is confirmed warning-only for static dataflows.",
      "Stopping rover-kiwi via power_service leaves both containers healthy and orchestra running."
    ],
    "verification": [
      "Approval-gated: docker compose -f docker/docker-compose.yml -f docker/docker-compose.workstation.yml --profile mongodb --profile orchestra --profile rover-kiwi up -d --build",
      "Approval-gated: curl -fsS http://127.0.0.1:3031/health && curl -fsS http://127.0.0.1:3032/health",
      "Approval-gated: docker exec robo-orchestra env DORA_COORDINATOR_PORT=6013 dora list --format json && docker exec robo-rover-kiwi env DORA_COORDINATOR_PORT=6014 dora list --format json"
    ]
  }
]
```

- [x] <!-- evcrate-task:docker-power-service-integration --> Wire power_service, prune-dora-out.sh, /health checks, state volumes, DORA_COORDINATOR_PORT=6014, and workstation 127.0.0.1:7449 overrides into Docker and Makefile
- [x] <!-- evcrate-task:docker-dual-daemon-coexistence-spike --> Run approval-gated spike verifying two coordinator+daemon pairs coexist on network_mode: host (:6013 vs :6014)

## Completion / Closure (2026-12-10)

Phase 05 completed across commits `253b4b8`, `fb0f9b8`, and `ba21c08`. Owner Decision #1 selected `POWER_MANAGED_ROVERS`; Step 3a config checks passed (6/6), and the Step 3b workstation dual-daemon spike passed with clean teardown and no Fallback A/B needed. Review Cycle 2 scored 9.5/10 (0 critical, 0 warnings); six non-blocking follow-ups are tracked in Phase 06.

## Success Criteria

- Compose configs validate with zero errors and show `127.0.0.1:7449` for workstation `POWER_ZENOH_LISTEN`/`POWER_ZENOH_CONNECT` (F4).
- Approval-gated spike confirms dual-daemon `network_mode: host` coexistence on this workstation (or triggers Fallback A/B decision).

## Risk Assessment

- **Workstation Zenoh bound on `0.0.0.0:7449` (F4)**: Eliminated by direct `POWER_ZENOH_LISTEN`/`POWER_ZENOH_CONNECT` overrides + `docker compose config` verification.
- **Zombie children under PID 1**: Mitigated by `init: true`.
- **Volume permission error in `robo-orchestra`**: Mitigated by `chown dora:dora /var/lib/robo-fleet` before `USER dora`.
- **Two `dora daemon` instances on `:53291`**: Gated by spike with Fallback A/B.
- **Rollback**: Revert Phase 05 commit to restore `exec dora run` and `/proc` healthchecks.

## Security Considerations

- Workstation compose binds Orchestra Zenoh `:7449` strictly to `127.0.0.1` (`F4`); loopback HTTP ports (`127.0.0.1:3031`, `127.0.0.1:3032`) stay non-routable off-host even under `network_mode: host`.
- Entrypoints never use `set -x` or print secrets.

## Next Steps

- `docker-power-service-integration` unblocks Phase 06 (`docs-power-service-and-runbooks`).
- `docker-dual-daemon-coexistence-spike` unblocks Phase 06 (`runtime-acceptance-standby-suite`).
