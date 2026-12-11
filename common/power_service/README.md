# Standby Power Service

`power_service` is an always-on process beside Dora, not a Dora node. It drives only its configured dataflow through the `DoraCtl` CLI and keeps the state machine, persistence, loopback HTTP/SSE, and Zenoh links alive when the Rover dataflow is stopped.

The deployed design is Rev 9 variant `a-alt`: Standby stops the Rover dataflow while the Orchestra dataflow remains up on Socket.IO `:3030`; the central speech recognizer enters `SttState::Standby` and unloads its models. Light Sleep keeps the dataflow running and sends Dora `Event::ParamUpdate` power modes to selected nodes. Standby is software/dataflow standby—not OS deep sleep, a measured power mode, or a hardware power cut. There is no power Emergency latch or wake ticket. The browser talks to `web_bridge` on `:3030`; `:3031` is loopback-only and is not a browser endpoint.

## Architecture

```text
External UI checkout
/home/loidinh/WS/glean-hub/embed-app/robo-control-app
        | authenticated Socket.IO: power_command, power_state, power_command_result (:3030)
        v
web_bridge in the Orchestra Dora dataflow
        | HTTP + SSE to 127.0.0.1:3031
        v
Orchestra power_service (always on) ---- Zenoh TCP :7449 ----> Rover power_service (always on)
        | DoraCtl CLI                                             | DoraCtl CLI
        v                                                         v
Dora coordinator :6013 (native shared / Docker Orchestra)    Dora coordinator :6013 native
Orchestra dataflow; STT switches to Standby                   or :6014 in Docker
                                                              Rover dataflow; stopped in Standby
                                                              loopback /health: 127.0.0.1:3032
```

Both HTTP servers bind to `127.0.0.1`. The Orchestra service exposes the control API and SSE; the Rover service exposes only `/health`. Native `make run-power-orchestra` and `make run-power-rover` share coordinator `:6013`. Docker assigns `:6013` to Orchestra and `:6014` to Rover because each host-networked container owns its own Dora daemon. The existing bridge Zenoh uses `:7447` by default and `:7448` in the workstation override; the power-service Zenoh link uses `:7449`.

| Address | Owner / use |
|---|---|
| `:3030` | Orchestra `web_bridge` Socket.IO; external UI entry point. |
| `127.0.0.1:3031` | Orchestra power-service HTTP/SSE. |
| `127.0.0.1:3032` | Rover power-service `/health` only. |
| `:6013` | Native shared Dora coordinator; also Docker Orchestra coordinator. |
| `:6014` | Docker Rover coordinator. |
| `:7447` | Existing Zenoh bridge TCP fallback. |
| `:7448` | Existing bridge TCP endpoint in the workstation Compose override. |
| `:7449` | Power-service Zenoh; Orchestra listens, Rover connects. |

The service defaults Orchestra Zenoh listen to `tcp/127.0.0.1:7449` (loopback-only); Rover connects to `tcp/127.0.0.1:7449`. Use the workstation override for same-host Docker. For separate machines, set Orchestra `POWER_ZENOH_LISTEN` to a trusted LAN/VPN interface and Rover's `POWER_ZENOH_CONNECT` to the Orchestra host. Binding `POWER_ZENOH_LISTEN` (or `POWER_ZENOH_CONFIG` `listen/endpoints`) to a non-loopback address such as `0.0.0.0` emits a startup `warn!` reminding operators that Zenoh `:7449` has no built-in transport authentication; configure transport-level TLS/auth via `POWER_ZENOH_CONFIG` before exposing it on an untrusted network. A supplied `POWER_ZENOH_CONFIG` replaces the programmatic defaults.

## State and transitions

The serialized actor publishes and persists versioned `PowerStateSnapshot` values. The modes are `Active`, `LightSleep`, `Standby`, `CycleClip`, `Waking`, `Unreachable`, and `Error`.

| Current state / event | Result |
|---|---|
| `Active` + `SetLightSleep` | Sets `power_mode="light"` by `dora param set` on `gst-camera`, `audio-capture`, `audio-playback`, and `edge-voice`; Rover stays Running in `LightSleep`. |
| `LightSleep` + `Wake` | Sets those four node parameters to `"active"`; returns to `Active` without restarting the dataflow. |
| `Active` or `LightSleep` + `SetStandby` | Stops only the configured Rover dataflow with a 20-second Dora grace period, attempts `dora clean` best-effort, persists `Standby`, and arms the next cycle deadline. Orchestra puts STT in Standby once every managed Rover is in Standby. |
| `Standby` + `Wake` | Publishes transient `Waking`, prunes logs best-effort, starts the named dataflow with `--env POWER_BOOT_MODE=awake`, then records `Active`. After Rover accepts Wake, Orchestra restores STT to `power_mode="active"` (`orchestra_wake.rs`). |
| `CycleClip` + `Wake` | Orchestra waits up to 18 seconds for the active clip to finish/drain, then proceeds even if the drain times out. Rover stops the cycle dataflow, prunes logs best-effort, and restarts with `--env POWER_BOOT_MODE=awake`; Orchestra restores STT to `power_mode="active"` after Rover accepts Wake (`orchestra_wake.rs`). |
| `Standby` + cycle tick | Prunes logs and starts the named dataflow with `--env POWER_BOOT_MODE=cycle_clip`. The web bridge records the configured clip (default 10 seconds); cycle completion or the 60-second guard stops the dataflow and returns it to `Standby`. |
| `Active`, `LightSleep`, or `Standby` + `SetCycleInterval` | Stores the new interval without changing mode. In `Standby`, recomputes the next-cycle deadline immediately; in `Active`/`LightSleep`, carries the interval into the next Standby. `CycleClip`/`Waking` reject interval changes as busy. |
| Orchestra receives `RoverStateReported(Active)` | A newer Rover report reconciles Orchestra from `Standby`, `LightSleep`, `Unreachable`, or `Error` to `Active`, cancels the cycle deadline, adopts the Rover interval, and restores STT to `"active"`. This is the partition auto-wake reconciliation path. |
| Orchestra receives `RoverStateReported(Standby)` | Adopts `Standby` from `Active`, `LightSleep`, `Unreachable`, or `Error`, adopts the Rover interval, recomputes `next_cycle_at_ms` from Orchestra's clock, clears `last_error`, and sets STT to `"standby"` once all managed rovers are in `Standby` (retrying cleanly on subsequent heartbeats if STT fails). Interval-only updates in `Standby` skip STT calls. |
| Orchestra receives `RoverStateReported(LightSleep)` | Adopts `LightSleep` from `Active`, `Standby`, `Unreachable`, or `Error`, cancels any standby cycle timer (`next_cycle_at_ms = None`), adopts the Rover interval, and restores STT to `"active"` when leaving `Standby`, `Unreachable`, or `Error`. |
| Rover misses Orchestra contact in `Standby` or `LightSleep` | `POWER_PARTITION_WAKE_SECS` triggers `PartitionAutoWake`; Orchestra later adopts the Rover's `Active` report. |

The default standby cycle interval is 900 seconds (15 minutes), validated to `300..=86_400` seconds. It is **not** a `POWER_*` environment variable: set it with `SetCycleInterval` (or the optional interval on `SetStandby`). `POWER_CYCLE_CLIP_SECONDS` is the clip duration, default 10 seconds and valid from 1 to 60 seconds. A cycle timer is armed only in Standby. On Orchestra, `PowerActor` isolates managed rovers into per-`entity_id` bounded `mpsc` lanes (alongside per-rover state subscriber forwarders and non-blocking cycle scheduler dispatch) so a hung or slow command on one Rover never blocks commands, heartbeats, or reconciliation for other managed rovers while preserving strict single-rover serialization.

### `boot_id` and clock skew

Each Rover `power_service` process generates a UUID `boot_id` (validated as a UUID per W4); on restart it clamps both a future persisted `updated_at_ms` to `now` and any future `Standby` `next_cycle_at_ms` to `now + cycle_interval_s` so clock rollbacks do not leave absurd future deadlines in snapshots. Orchestra compares timestamps only within the same `boot_id`, ignores stale same-boot reports (`<=`, except `==` recovers `Unreachable` or `Error`, and steady-state `==` heartbeats refresh active-boot freshness), and remembers up to 16 retired boot IDs per Rover. Reports more than 24 hours ahead of Orchestra time (`MAX_ROVER_CLOCK_FUTURE_SKEW_MS`) are ignored and do not advance the watermark.

When Orchestra already tracks an active `boot_id`, an unretired report from a different `boot_id` retires the active boot only if its `updated_at_ms` is strictly newer, OR Orchestra is `Unreachable`, OR the active boot has had no heartbeat/reply for at least `ACTIVE_BOOT_STALE_MS` (65 seconds). Delayed packets from an older unseen `boot_id` are therefore rejected while the active boot is live, while genuine Rover restarts (including clock-rollback restarts once stale or `Unreachable`) still reconcile cleanly; direct Rover command replies also reclaim/un-retire the responding `boot_id`. **Remaining clock limit:** if a Rover clock more than 24 hours ahead is corrected backwards while that same `power_service` process keeps running, its reports stay ignored until that service restarts and generates a new `boot_id`.

## Environment reference

Defaults below are from `PowerConfig` and its parsers unless noted. `POWER_BOOT_MODE` is a dataflow-start override, not a `PowerConfig` setting.

| Variable | Default / accepted values | Purpose |
|---|---|---|
| `POWER_ROLE` | Required: `orchestra` or `rover`. | Selects service role. |
| `ENTITY_ID` | Rover: required. Orchestra: `orchestra`; Orchestra may use it as the managed-rover fallback. | Service identity / Rover key segment. |
| `POWER_MANAGED_ROVERS` | Required for Orchestra if `ENTITY_ID` is not supplied; comma-separated, de-duplicated IDs. Compose defaults it to `rover-kiwi`. | Rovers coordinated by Orchestra. |
| `POWER_DATAFLOW_NAME` | Orchestra: `orchestra`; Rover: its `ENTITY_ID`. | The only Dora dataflow this service manages. |
| `POWER_DATAFLOW_YAML` | `orchestra/orchestra-dataflow.yml` or `rover-kiwi/rover-kiwi-dataflow.yml`. | Dataflow file used by `dora start`. |
| `POWER_STATE_FILE` | `power-state.json`. | Atomic persisted snapshots. Native Make targets choose separate `XDG_STATE_HOME` paths; Compose sets `/var/lib/robo-fleet/power-state.json` on a role-specific named volume. Override this variable to select another path. |
| `POWER_HTTP_PORT` | Orchestra `3031`; Rover `3032`; must be nonzero. | Loopback HTTP server port. |
| `POWER_ZENOH_LISTEN` | Orchestra `tcp/127.0.0.1:7449`; absent for Rover. | Orchestra power-service listener (emits startup `warn!` if bound to a non-loopback address). |
| `POWER_ZENOH_CONNECT` | Rover `tcp/127.0.0.1:7449`; absent for Orchestra. | Rover power-service peer endpoint. |
| `POWER_ZENOH_CONFIG` | Unset. | Optional JSON5 Zenoh config file; when set, it replaces the generated config. |
| `POWER_MANAGE_DAEMON` | Orchestra `true`; Rover `false`. Docker sets both `true` because containers have separate daemons. | Whether this process calls `dora up`. |
| `POWER_PRUNE_SCRIPT` | `scripts/prune-dora-out.sh`. | Log-pruning script called before dataflow starts. |
| `POWER_DORA_OUT_DIR` | Orchestra `orchestra/out`; Rover `rover-kiwi/out`. | Dora `out/` directory passed to the pruner. |
| `POWER_PRUNE_KEEP` | `10`; must be at least 1. | Number of recent UUID run-log directories to retain. |
| `POWER_CYCLE_CLIP_SECONDS` | `10`; valid `1..=60`. | Duration requested for each standby clip. |
| `POWER_PARTITION_WAKE_SECS` | `1800` (30 minutes); must be positive. | Rover auto-wake timeout after Orchestra heartbeat/command contact is lost. |
| `POWER_STOP_ON_EXIT` | `false` in `main`; `true`/`1`/`yes` enables stop. Make targets set Orchestra `true`, Rover `false`; Docker entrypoints default both to `true`. | Whether shutdown also stops this role's named dataflow. |
| `POWER_BOOT_MODE` | Per `dora start --env`: `awake`, `cycle_clip`, or `standby`. | Selects node startup behavior for wake, a cycle recording, or persisted Orchestra Standby. |
| `DORA_BIN` | `dora`. | Dora CLI executable. |
| `DORA_COORDINATOR_PORT` | Unset by service config; deployment supplies it. | Dora CLI coordinator selection (`6013` native/Orchestra Docker, `6014` Rover Docker). |

`POWER_SERVICE_URL` belongs to `web_bridge`, not `PowerConfig`; its dataflow default is `http://127.0.0.1:3031`. `POWER_PRE_STOP_SETTLE_MS` is also a web-bridge setting (default 600 ms). The service configuration has no separate cycle-interval environment variable.

## Dora CLI contract

`DoraCtl` builds direct CLI invocations. Dataflow starts are detached and each `--env` pair is passed as a separate flag:

```bash
dora start rover-kiwi/rover-kiwi-dataflow.yml --name rover-kiwi --detach \
  --env POWER_BOOT_MODE=awake
```

The service uses `POWER_BOOT_MODE=cycle_clip` for a bounded clip and `POWER_BOOT_MODE=standby` when restoring Orchestra with all managed rovers persisted in Standby. `dora param set` sends JSON values to node runtime parameters; for example:

```bash
dora param set gst-camera power_mode '"light"' -d rover-kiwi
```

Other operations include `dora list --format json` (the wrapper parses newline-delimited JSON), `dora stop --name <dataflow> --grace-duration 20s`, and `dora clean` best-effort after a Standby stop. Before starts, the service invokes `scripts/prune-dora-out.sh --keep 10` (best-effort); operators can preview the same policy with `./scripts/prune-dora-out.sh --keep 10 --dry-run`. Never run `dora down` as a Standby action: the daemon must remain available to the always-on power services.

## Zenoh contract

All payloads use JSON and shared version-1 types from `robo_rover_lib/src/types/power_types.rs` (the heartbeat struct is in `common/power_service/src/zenoh_link.rs`).

| Key expression | Direction / operation | Payload |
|---|---|---|
| `power/{entity}/cmd` | Orchestra queries the Rover's queryable and receives its reply. | `PowerCommandRequest` → `PowerCommandReply`. |
| `power/{entity}/state` | Rover publishes on transitions and every 30-second heartbeat; Orchestra subscribes to `power/*/state`. | `PowerStateSnapshot` JSON. |
| `power/orchestra/heartbeat` | Orchestra publishes every 30 seconds; Rover listens for contact. | `OrchestraHeartbeat` JSON: `protocol_version`, `entity_id`, `ts_ms`. |

Zenoh transport is a trusted-network boundary. The service validates protocol versions, IDs, and payloads; that is not peer authentication. Keep workstation endpoints loopback-only (`tcp/127.0.0.1:7449`, the service default) and configure explicit trusted addresses plus transport-level TLS/authentication via `POWER_ZENOH_CONFIG` before exposing `:7449` over untrusted networks.

## Loopback HTTP/SSE API

The listener binds `127.0.0.1:<POWER_HTTP_PORT>`; only Orchestra installs the power routes.

| Method / path | Role | Result |
|---|---|---|
| `GET /health` | Both | JSON `HealthResponse`; probes the configured Dora dataflow using a five-second cache. |
| `GET /v1/power/state` | Orchestra | JSON array of latest `PowerStateSnapshot` values. |
| `POST /v1/power/cmd` | Orchestra | JSON `PowerCommandRequest` → `PowerCommandReply`. |
| `POST /v1/power/cycle-done` | Orchestra | JSON `CycleClipDoneRequest` → `PowerCommandReply`. |
| `GET /v1/power/events` | Orchestra | SSE snapshots named `power_state`, with initial state and 30-second keepalives. |

There is no Rover HTTP command route and no browser-facing `:3031` endpoint. The browser reaches power controls through authenticated Socket.IO on Orchestra `:3030`.

`/health` remains `200 OK` in normal Standby. Rover is healthy in `Standby` when its Rover dataflow is not Running; `Active`, `LightSleep`, and `CycleClip` expect it to be Running. Orchestra is healthy when its own dataflow is Running and no managed rover is in `Error`; a Rover in Standby is not an Orchestra health failure. The Orchestra Compose healthcheck also independently checks recording storage and FFmpeg readiness, so those prerequisites can still make the container unhealthy.

## Native dual-role runbook

1. Use one shared native Dora daemon on `:6013`. `make run-power-orchestra` is the sole daemon owner: the Make target sets `DORA_ZENOH_MULTICAST=off`, `POWER_ROLE=orchestra`, `POWER_MANAGE_DAEMON=true`, `POWER_ZENOH_LISTEN=tcp/127.0.0.1:7449`, and `POWER_STOP_ON_EXIT=true`; `OrchestraService` calls `DoraCtl::up()` once (the `DORA_ZENOH_MULTICAST=off dora up` operation). Do not start a second daemon separately.
2. Start `make run-power-rover` in a second terminal after Orchestra. It sets `POWER_ROLE=rover`, `POWER_MANAGE_DAEMON=false`, and defaults `POWER_ZENOH_CONNECT=tcp/127.0.0.1:7449`; Orchestra and Rover therefore use the same loopback `:7449` endpoint. The Make targets use `:3031`/`:3032` and distinct persisted state paths under `${XDG_STATE_HOME:-$HOME/.local/state}/robo-fleet/`; an exported `POWER_STATE_FILE` overrides the target default.
3. Each service owns only its own `POWER_DATAFLOW_NAME` (Orchestra defaults to `orchestra`; Rover defaults to its entity ID). For multi-host runs using Make targets, override both Orchestra `POWER_ZENOH_LISTEN` to a trusted network interface and Rover `POWER_ZENOH_CONNECT` to the Orchestra endpoint.
4. Keep both power services running while the Rover is in Standby. Use their named dataflow stop/start behavior; never use `dora down` to represent Standby.

## Docker deployment

The Compose entrypoints prepare each dataflow YAML, then `exec /app/bin/power_service`; both services use `init: true`. The Orchestra container uses Dora coordinator `6013`, HTTP `3031`, state volume `orchestra-power-state`, and `POWER_MANAGE_DAEMON=true`. Rover uses coordinator `6014`, HTTP `3032`, state volume `rover-power-state`, and `POWER_MANAGE_DAEMON=true` because it owns a separate container daemon. Both Compose roles persist `/var/lib/robo-fleet/power-state.json`; override `POWER_STATE_FILE` through a Compose override if changing the container path.

For same-host workstation runs, `docker-compose.workstation.yml` sets Orchestra `POWER_ZENOH_LISTEN` and Rover `POWER_ZENOH_CONNECT` to `tcp/127.0.0.1:7449`. The base `docker-compose.yml` sets Orchestra `POWER_ZENOH_LISTEN` to `tcp/0.0.0.0:7449` for multi-host containers (which triggers the non-loopback startup `warn!`); do not expose `:7449` beyond a trusted LAN/VPN without transport-level TLS/auth via `POWER_ZENOH_CONFIG`. The UI remains on `:3030`, and the power-service loopback APIs are not published as browser endpoints.

## Single-selected-rover limit (OQ1)

The core Orchestra service can manage a configured rover list, but the current web-bridge power path follows the selected-rover command-routing contract. Browser `SetLightSleep`, `SetStandby`, and `Wake` requests for a non-selected rover are rejected with `not_selected_rover`. `SetCycleInterval` and `GetState` (`get_state`) are not subject to that selected-rover guard. Internal cycle actions are not accepted from the browser.

## Troubleshooting

- Check the native shared daemon with `dora list --format json`. For the Docker Rover daemon, run `DORA_COORDINATOR_PORT=6014 dora list --format json` in the Rover container; Orchestra's Docker coordinator is `6013`.
- If a service restores the wrong mode, inspect its configured `power-state.json` and `POWER_STATE_FILE`; verify that the Compose role is attached to the matching named state volume. A missing state file falls back to the default `Active` snapshot.
- In a host-networked dual-daemon setup, Dora's dynamic-node listener `:53291` produced `AddrInUse` as a warning-only condition for static dataflows in the Phase 05 coexistence spike. Check coordinator and node logs if a dynamic-node flow is involved; distinct coordinator ports do not isolate every host port.
- The Rover auto-wakes after 1800 seconds without Orchestra heartbeat or command contact by default. Once connectivity returns, Orchestra reconciles the Rover's `Active` report and restores STT. Reports more than 24 hours ahead are ignored; if the Rover clock is corrected while its service stays running, restart that service to begin a new `boot_id` sequence.
- `dora clean` clears coordinator records, not old `out/<uuid>/` log folders. Run `./scripts/prune-dora-out.sh --keep 10` (or `--dry-run`) to retain/prune run logs; power_service also invokes the configured pruner before its starts.

Implementation references: `common/power_service/src/config.rs`, `dora_ctl.rs`, `state_machine/`, `orchestra_runner.rs`, `rover_runner.rs`, `http_server.rs`, `http_server/health.rs`, `zenoh_link.rs`, `zenoh_link/pubsub.rs`, `persistence.rs`, and `pruner.rs`; shared contract types are in `robo_rover_lib/src/types/power_types.rs` and `speech_types.rs`.
