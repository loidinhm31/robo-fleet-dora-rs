# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Robo-Fleet is a distributed robotic rover control system with autonomous object tracking and visual servoing. Computation splits between:
- **Orchestra (Workstation)**: Web interface, fleet management, speech recognition, TTS
- **Rover-Kiwi (rover target)**: ML inference (YOLO, ReID, tracking), motor control, visual servoing. Phase 10 Docker verification runs this target on the current x86_64 workstation via `linux/amd64`; it is not ARM acceptance.

Communication: **Zenoh** (pub/sub) for cross-machine data, **Dora** framework for local node orchestration.

## Build Commands

```bash
cargo build --release              # All nodes (production)
cargo build --release -p <package> # Specific node
cargo build                        # Dev build (faster)
cargo test                         # All tests
cargo test -p <package>            # Specific package tests
```

## Running the System

**Native power-service run order:** start the always-on Orchestra service, then Rover. The Orchestra `power_service` owns the shared Dora daemon and runs `DORA_ZENOH_MULTICAST=off dora up` once through `DoraCtl`; the Rover service must not start or stop that daemon.

```bash
make run-power-orchestra  # POWER_ROLE=orchestra, POWER_MANAGE_DAEMON=true
make run-power-rover      # POWER_ROLE=rover, POWER_MANAGE_DAEMON=false
```

Each service manages only its configured `POWER_DATAFLOW_NAME` (`orchestra` or the rover entity ID). In this Rev 9 variant `a-alt`, Rover’s dataflow is stopped in Standby while Orchestra stays up on `:3030` with STT unloaded. Never run `dora down` as a Standby action.

Native prerequisites (verified Phase 04, dora 1.2):
- The power-service run order above starts the daemon through Orchestra; do not use `dora down` for Standby. For legacy direct-dataflow startup only, `DORA_ZENOH_MULTICAST=off` applies to a freshly started daemon.
- Orchestra needs MongoDB on `localhost:27017` (`make up-mongodb`) and an existing `RECORDING_ROOT`.
- Repo overrides are node-level `${VAR:-default}` references, expanded by the `dora start` CLI from its own shell env; export them in that shell (e.g. `RECORDING_ROOT=/home/$USER/robo-fleet-recordings dora start ...`). `dora start --env` cannot override them: node-level `env:` wins over `--env`.
- The rover bridge dials the orchestra Tailscale endpoint from `rover-kiwi/zenoh_bridge/zenoh_config.json5`; for a single-host run point `ROVER_ZENOH_CONFIG` at a copy that connects to `tcp/127.0.0.1:7447`.
- If the `ort` 1.16.3 binary download fails (404), build with `ORT_STRATEGY=system ORT_LIB_LOCATION=models/.runtime/onnxruntime-linux-x64-1.16.3/lib cargo build --release`.

### Docker (alternative)

```bash
make models              # Download ML models first
make build-orchestra     # Build x86_64 image
make build-rover         # Build ARM64 image (native)
make build-rover-cross   # Build ARM64 from x86_64
make up-orchestra        # Start orchestra container
make up-rover            # Start rover container
make down                # Stop all
make status              # Check container status
```

For the current workstation amd64 verification workflow, use:

```bash
export XDG_RUNTIME_DIR=/run/user/$(id -u)
docker compose \
  -f docker/docker-compose.yml \
  -f docker/docker-compose.workstation.yml \
  --profile mongodb --profile orchestra --profile rover-kiwi \
  up -d --build
```

### Web UI

The external web UI checkout is `/home/loidinh/WS/glean-hub/embed-app/robo-control-app`, a single pnpm package (`@robo-fleet/app`) built with Vite and React, not a Turborepo monorepo:

```
src/
├── components/
├── hooks/
├── shared/types/
├── embed/
└── standalone/
```

```bash
cd /home/loidinh/WS/glean-hub/embed-app/robo-control-app
pnpm install
pnpm dev          # http://localhost:25010
pnpm build
pnpm type-check
pnpm lint
pnpm test
```

Tech: React 19, Vite 7, Tailwind CSS v4, Socket.IO, TypeScript 5.8.

### PyBullet Simulation

```bash
cd orchestra/pybullet_sim
pip install -e .         # or ./quickstart.sh
# Configure in orchestra-dataflow.yml (currently commented out)
```

Physics simulation at 240 Hz with mecanum wheel kinematics and 6-DOF arm. Env vars: `URDF_PATH`, `GUI_ENABLED`, `REAL_TIME`, `PHYSICS_TIME_STEP`, etc.

## Monitoring & Debugging

```bash
dora list                                          # Running native/local dataflows
dora logs <dataflow-name>                          # Dataflow logs
dora logs <dataflow-name> --node <node-name>       # Specific node logs
dora graph rover-kiwi/rover-kiwi-dataflow.yml --open  # Visualize graph
```
`DORA_ZENOH_MULTICAST=off` keeps dora node zenoh sessions off the bridges' :7447 (verified Phase 04).
dora 1.2.0; 0.x daemons are incompatible — run `dora down` before upgrading.

`dora clean` removes coordinator store records but leaves the per-run logs in `rover-kiwi/out/<uuid>/` and `orchestra/out/<uuid>/`. Use `prune-dora-logs` (backed by `scripts/prune-dora-out.sh`) to retain the newest `KEEP` UUID directories per location; directories for running dataflows are also preserved.

```bash
DRY_RUN=1 make prune-dora-logs KEEP=10
make prune-dora-logs KEEP=10

# Direct script invocation:
./scripts/prune-dora-out.sh --keep 10 --dry-run
./scripts/prune-dora-out.sh --keep 10
```

For the current Docker verification flow, prefer `docker ps`, container
healthchecks, `docker top`, and `docker logs`. Inside containers, `dora list`
without `DORA_COORDINATOR_PORT=6013|6014` is unreliable; for Rover inspection
use `DORA_COORDINATOR_PORT=6014 dora list --format json`.

## Standby Power Service (Rev 9 variant `a-alt`)

`common/power_service` keeps Orchestra and Rover power control alive independently of the Rover application dataflow. Light Sleep uses Dora `Event::ParamUpdate` (`power_mode=light|active`) to unload heavy resources while leaving the dataflow running. Cycle Clip records a 10-second clip periodically; after a 30-minute Orchestra partition, a Rover in Standby or Light Sleep auto-wakes and Orchestra reconciles its reported Active state. This design has no browser endpoint on `:3031`, wake ticket, Emergency latch, power measurement, or operating-system deep sleep.

The Rover dataflow is stopped in Standby; Orchestra and its web bridge stay running on `:3030`, with central STT unloaded. `POWER_BOOT_MODE=awake|cycle_clip|standby` is passed to a dataflow using `dora start --env`; it does not select a daemon or service role.

| Port | Purpose |
|---|---|
| `:3030` | Orchestra web bridge and Socket.IO |
| `127.0.0.1:3031` / `127.0.0.1:3032` | Orchestra / Rover power-service HTTP; loopback only |
| `:6013` / `:6014` | Native shared Dora coordinator / Docker Rover coordinator |
| `:7447` / `:7448` | Zenoh bridge TCP; `:7448` is the workstation override |
| `:7449` | Power-service Zenoh link |

Power-service settings include `POWER_ROLE`, `POWER_MANAGE_DAEMON`, `POWER_DATAFLOW_NAME`, `POWER_DATAFLOW_YAML`, `POWER_MANAGED_ROVERS` (comma-separated; Compose defaults to `rover-kiwi`), and `POWER_STATE_FILE` (native Make targets use distinct `XDG_STATE_HOME` files). `POWER_HTTP_PORT` defaults to `3031`/`3032`. PowerConfig binary Zenoh defaults are loopback-only: Orchestra `POWER_ZENOH_LISTEN=tcp/127.0.0.1:7449` (binding a non-loopback address emits a startup `warn!`) and Rover `POWER_ZENOH_CONNECT=tcp/127.0.0.1:7449`; the binary `POWER_STOP_ON_EXIT` default is `false`. Native Make targets keep both Zenoh endpoints on `tcp/127.0.0.1:7449` and set `POWER_STOP_ON_EXIT=true` for Orchestra (`false` for Rover). Workstation Docker Compose also defaults both power Zenoh endpoints to `tcp/127.0.0.1:7449` (base `docker-compose.yml` uses `tcp/0.0.0.0:7449` for multi-host containers). Other defaults: `POWER_PARTITION_WAKE_SECS=1800`, `POWER_CYCLE_CLIP_SECONDS=10` (1–60), `POWER_PRUNE_KEEP=10`, and `POWER_PRUNE_SCRIPT=scripts/prune-dora-out.sh`. Standby cycle interval defaults to 900 seconds, with a 300–86400-second accepted range; `SetCycleInterval` changes it at runtime—there is no cycle-interval environment variable. Orchestra passes `POWER_BOOT_MODE=standby` when persisted managed-rover state requires STT standby.

The Socket.IO contract is `power_command` (web bridge input), `power_state` (live/cached state), and `power_command_result` (result); gated commands may also emit `command_rejected`. Only the selected rover supports browser `set_light_sleep`, `set_standby`, and `wake`; other rover IDs receive `not_selected_rover` (OQ1). The wire actions `set_cycle_interval` and `get_state` are also allowed for non-selected rover IDs; cycle start/stop internals are not browser commands.

Native Make targets: `make run-power-orchestra` starts the managed daemon and Orchestra service; `make run-power-rover` connects Rover to it without daemon ownership. Use `POWER_STATE_FILE` to override each service’s persisted state path. Never run `dora down` for Standby; only the named Rover dataflow stops.

## Architecture

### Critical Design Decision: ML on Rover

Object detection, ReID, and tracking run ON THE ROVER (not orchestra) for:
- **Low latency**: Visual servoing needs <5ms tracking; network adds 10-20ms
- **Autonomy**: Rover tracks/follows even if network drops
- **CMC**: BoTSORT Camera Motion Compensation requires local frame access

**Vision pipeline** (all on rover, single process):
`kornia_capture` → [internal: YOLO → ReID → BoTSORT+CMC] → `visual-servo-controller` (PID)

`object_detector`, `reid_extractor`, `object_tracker` are library crates consumed by `kornia_capture`.
ML pipeline is lazy-loaded and gated by `TrackingCommand::Enable/Disable`. Default: camera-only (zero ML overhead).

### Zenoh Bridge Split

Two independent bridges handle cross-machine communication:

1. **Orchestra Bridge** (`orchestra/zenoh_bridge/`): Subscribes to `rover/{entity_id}/*`, publishes `rover/{entity_id}/cmd/*`. Env var `ACTIVE_ROVERS` controls multi-rover subscription.
2. **Rover Bridge** (`rover-kiwi/zenoh_bridge/`): Publishes sensor data/ML results, subscribes to commands. Env var `ENTITY_ID` identifies the rover.

### Shared Library (`robo_rover_lib`)

All cross-node data types live here. Key types in `src/types/`:
- `rover_types.rs`: `RoverCommand` (Legacy, Velocity, JointPositions, Stop), `RoverTelemetry`
- `arm_types.rs`: `ArmCommand` (JointPosition, CartesianMove, Home, Stop, EmergencyStop)
- `arm_telemetry.rs`: `ArmTelemetry` (end_effector_pose, joint_angles, joint_velocities)
- `detection_types.rs`: `BoundingBox`, `DetectionResult` (with `reid_features`, `tracking_id`)
- `fleet_types.rs`: `FleetSubscriptionCommand`, `ActiveRoversStatus`, `FleetRosterUpdate`, `RoverStatus`
- `mod.rs`: `CommandMetadata`, `CommandPriority`, `InputSource`, `CompleteJointState` (9 joints: 3 wheels + 6 arm)

When adding new commands/telemetry:
1. Define types in `robo_rover_lib/src/types/`
2. Update Zenoh bridge topic mappings in both bridges
3. Add Socket.IO event in `common/web_bridge/src/main.rs`
4. Update TypeScript types in `/home/loidinh/WS/glean-hub/embed-app/robo-control-app/src/shared/types/`
5. Add Dora input/output in the relevant dataflow YAML

### Command Priority System

Rover controller arbitrates manual and visual-servo commands using these priorities:
- **Emergency** (4): Emergency stop (reserved highest priority)
- **High** (3): Visual servo commands. `SERVO_COMMAND_TIMEOUT_MS` defaults to `500` ms; expiry is checked during arbitration triggered by a command arrival, not by an independent timer. While unexpired, a High servo command outranks Normal input, including UI `Stop`.
- **Normal** (2): Manual web UI commands, including UI `Stop`
- **Low** (1): Voice commands

Higher numeric priority wins.

### Additional Nodes (not in main dataflows)

- **`rover-kiwi/sim_interface/`**: urdf-viz HTTP client (`http://127.0.0.1:7777`), outputs arm/rover telemetry. Currently commented out in rover dataflow.
- **`rover-kiwi/dispatcher_keyboard/`**: Dev tool for keyboard control (WASD+QR for rover, IJKL+UO for arm). Not in any dataflow YAML.
- **`orchestra/pybullet_sim/`**: Python PyBullet physics sim. Currently commented out in orchestra dataflow.

Note: `object_detector`, `reid_extractor`, `object_tracker` are now library crates, not Dora nodes. They are compiled into `kornia_capture`.

## Key Configuration

### AI Models

Models are cached in `models/.cache/{yolo,reid,sherpa-onnx}/`, and native x86
ONNX Runtime is managed under `models/.runtime/`. Use `make models`:

```bash
make models
make check-models
```

**ONNX Runtime**: Current rover vision crates are pinned to Rust `ort` `1.16.3`,
so use an ONNX Runtime `1.16.x` shared library and set `ORT_DYLIB_PATH` in the
dataflow YAML or via `ROVER_ORT_DYLIB_PATH`.

### Environment Variables (Dataflow YML)

All node configuration is via environment variables in the dataflow YAML files. Key tuning parameters:

- **Object Tracker** (on `kornia_capture` node): `IOU_THRESHOLD` (0.3), `REID_WEIGHT` (0.8), `REID_THRESHOLD` (0.5), `MAX_TRACKING_AGE` (50), `MIN_HITS` (3), `ENABLE_CMC` (true)
- **Object Detector** (on `kornia_capture` node): `CONFIDENCE_THRESHOLD`, `NMS_THRESHOLD`, `ORT_DYLIB_PATH`
- **ReID Extractor** (on `kornia_capture` node): `REID_MODEL_PATH`, `ORT_DYLIB_PATH`
- **Visual Servo**: `LATERAL_PID_KP/KI/KD`, `LONGITUDINAL_PID_KP/KI/KD`, `MIN_DISTANCE`, `MAX_VELOCITY`, `MAX_ANGULAR_VELOCITY`, `DEAD_ZONE`, `TARGET_BBOX_HEIGHT`
- **Web Bridge**: `MODE` (orchestra/standalone), `SOCKET_IO_PORT` (3030), `MONGODB_URI` (mongodb://localhost:27017), `MONGODB_DATABASE` (db), `JWT_SECRET` (auto-generated if unset), `ALLOW_DEFAULT_CREDENTIALS` (`true` in orchestra-dataflow.yml, `false` in docker-compose.yml; native web bridge binds `0.0.0.0:3030`, so set it `false` outside local testing), `SESSION_TTL_SECONDS` (3600), `FLEET_ROSTER`, `SELECTED_ENTITY_ID`, rate-limiting vars (`RATE_LIMIT_AUTH_PER_MINUTE`, `RATE_LIMIT_COMMANDS_PER_SECOND`)
- **Camera** (`kornia_capture` node): `SOURCE_TYPE` (webcam/rtsp), `SOURCE_URI` (/dev/video0 or rtsp://...)

### Socket.IO Events

**Web UI -> Backend**: `rover_command`, `tracking_command`, `camera_control`, `audio_control`, `tts_command`, `audio_stream`, `power_command`
**Backend -> Web UI**: `video_frame` (JPEG), `tracked_detections`, `servo_telemetry`, `speech_transcription`, `performance_metrics`, `tracking_telemetry`, `power_state`, `power_command_result`, `command_rejected`

## References

- [Dora Framework](https://github.com/dora-rs/dora) | [Zenoh Protocol](https://zenoh.io)
- [YOLOv12](https://github.com/ultralytics/ultralytics) | [BoT-SORT](https://arxiv.org/abs/2206.14651) | [OSNet](https://arxiv.org/abs/1905.00953)
- [Whisper.cpp](https://github.com/ggerganov/whisper.cpp) | [Sherpa-ONNX](https://github.com/k2-fsa/sherpa-onnx)
- Architecture details: `ARCHITECTURE.md`
