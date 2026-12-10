# Robo-Fleet Docker Setup

This directory contains Docker configuration files for running the Robo-Fleet distributed robotic system in containers.

Phase 10 verified the full Orchestra + Rover stack on the current Fedora x86_64
workstation using Podman's Docker-compatible CLI plus the workstation override
compose file. ARM64 and Raspberry Pi deployment paths still exist, but they are
not the validated acceptance target for this phase. Since the dora 1.2
migration the workstation override targets rootful Docker Engine only; the
Podman-specific user-namespace and supplementary-group settings were removed,
so Podman hosts are no longer a supported path for this override.

## Quick Start

### 1. Download Models

Before building the Docker images, download the required ML models:

```bash
make models
```

This will download:
- ✅ Sherpa Silero VAD + offline ASR bundles - for central workstation speech recognition
- ✅ Supertonic rover TTS bundle
- ✅ YOLO ONNX export
- ✅ OSNet ReID ONNX export

For native x86 runs outside Docker, `make models` also installs the pinned
repo-local ONNX Runtime under `models/.runtime`.

### 2. Prepare Persistent Recording Storage

Orchestra requires an existing, dedicated host directory below `/home`. The
Compose file refuses to start if `HOST_RECORDING_PATH` is missing and mounts
only that directory at `/recordings`; it never mounts `/home` or the workspace.
The image user is UID/GID `1000:1000`, so make the ownership explicit before
starting the rootful Docker workstation stack:

```bash
export HOST_RECORDING_PATH=/home/$USER/robo-fleet-recordings
install -d -m 700 -o "$(id -u)" -g "$(id -g)" "$HOST_RECORDING_PATH"
./docker/scripts/validate-recording-path.sh
```

Run that preflight before every Orchestra container start. It fails fast if the
path is missing, outside the allowed host area, or not writable by the container
user.

The workstation override targets rootful Docker Engine: the image UID/GID
map 1:1 as `1000:1000`, so non-root `dora` retains access to the recording
bind mount without `userns_mode`. This assumes the host user is UID/GID
`1000:1000`; on other UIDs, `chown 1000:1000 "$HOST_RECORDING_PATH"`.
On SELinux hosts (e.g. Fedora), Compose applies the `:Z` bind-mount label. If a
custom SELinux policy still denies access, inspect `docker logs robo-orchestra`
and relabel only this directory with
`chcon -Rt container_file_t "$HOST_RECORDING_PATH"`.

### Local MongoDB for Scheduler Development

The scheduler can use the local MongoDB Compose profile without starting the
full Orchestra stack. Set the Docker user runtime directory first. Compose still
expands the Orchestra recording-path variable while starting only the MongoDB
profile, so provide a dedicated absolute project storage path:

```bash
export XDG_RUNTIME_DIR=/run/user/$(id -u)
export HOST_RECORDING_PATH=/home/$USER/robo-fleet-dora-rs-local-recordings
install -d -m 700 -o "$(id -u)" -g "$(id -g)" "$HOST_RECORDING_PATH"
docker compose -f docker/docker-compose.yml --profile mongodb up -d mongodb
docker inspect --format '{{.State.Health.Status}}' robo-mongodb
```

The last command should print `healthy`. Point scheduler integration tests at
`mongodb://127.0.0.1:27017`, for example:

```bash
SCHEDULER_TEST_MONGODB_URI=mongodb://127.0.0.1:27017 \
  cargo test -p recording_scheduler --test mongo-integration
```

This Compose MongoDB service has no authentication configured. Do not add or
assume an `admin` username/password for this local development endpoint.

### 3. Build Images

**For Orchestra (Workstation):**
```bash
make build-orchestra
```

**For Rover-Kiwi image builds:**
```bash
# Native ARM64 build path:
make build-rover

# Cross-build from x86_64 workstation:
make build-rover-cross
```

Phase 10 runtime verification used the `linux/amd64` workstation override, not
an ARM64 runtime.

### 4. Run Containers

**Full amd64 workstation stack (phase 10 verified):**
```bash
export XDG_RUNTIME_DIR=/run/user/$(id -u)
export HOST_RECORDING_PATH=/home/$USER/robo-fleet-recordings
./docker/scripts/validate-recording-path.sh
docker compose \
  -f docker/docker-compose.yml \
  -f docker/docker-compose.workstation.yml \
  --profile mongodb --profile orchestra --profile rover-kiwi \
  up -d --build
```

**Orchestra:**
```bash
make up-orchestra
```

Access the web UI at http://localhost:3030

Auth is MongoDB-based. Set `ALLOW_DEFAULT_CREDENTIALS=true` in your `.env` for first-run bootstrap, then log in with `admin` / `password` and change credentials. See `.env.example` for all auth vars.

**Rover:**
```bash
make up-rover
```

### 5. View Logs

```bash
make logs-orchestra
make logs-rover
```

### 6. Stop Containers

```bash
make down
```

## Architecture

### Two Profiles

The Docker setup uses docker-compose profiles to support two deployment scenarios:

1. **Orchestra Profile** (`orchestra`)
   - Runs on workstation (x86_64)
   - Heavy ML processing, web interface, fleet management
   - Nodes: web-bridge, central-speech-recognizer, command-parser, media-recorder, recording-scheduler, zenoh-bridge

2. **Rover-Kiwi Profile** (`rover-kiwi`)
   - Runs on rover hardware in production; phase 10 validated it on workstation `linux/amd64`
   - Hardware I/O, ML inference, motor control
   - Nodes: camera, edge_voice, object-detector, object-tracker, visual-servo-controller, audio I/O, arm/rover controllers

### Network Configuration

Both containers use **host networking**. The workstation override changes the
**dataflow bridge** TCP endpoint to loopback `:7448` instead of the default
`:7447`; power-service Zenoh uses the separate `:7449` endpoint described below.

**Service ports** (host-networked containers; loopback-only power-service listeners are not browser endpoints):
- `:3030` - Orchestra web bridge Socket.IO
- `127.0.0.1:3031` / `127.0.0.1:3032` - Orchestra / Rover power-service HTTP and health
- `:6013` / `:6014` - Orchestra / Rover Dora coordinators
- `:7447` - Zenoh bridge TCP fallback
- `:7448` - Workstation Zenoh bridge override
- `:7449` - Power-service Zenoh

### Standby Power Service (Rev 9 variant `a-alt`)

Both profile entrypoints prepare their dataflow and then `exec /app/bin/power_service`; both Compose services use `init: true` and set `POWER_MANAGE_DAEMON=true` because they use distinct container daemons. The Orchestra coordinator uses `DORA_COORDINATOR_PORT=6013`, and Rover uses `DORA_COORDINATOR_PORT=6014`.

The `docker-compose.workstation.yml` override sets Orchestra `POWER_ZENOH_LISTEN=tcp/127.0.0.1:7449` and Rover `POWER_ZENOH_CONNECT=tcp/127.0.0.1:7449`, keeping the unauthenticated power-service link loopback-only on a single workstation (F4). Native Make targets and workstation Docker both default to `tcp/127.0.0.1:7449`, so they share `:7449` unless overridden; this differs from the dataflow bridge's `:7447` → `:7448` workstation override.

Compose persists power state in the named volumes `orchestra-power-state` and `rover-power-state`, mounted at `/var/lib/robo-fleet`; each service uses `/var/lib/robo-fleet/power-state.json` by default. To change that path, override `POWER_STATE_FILE` in the corresponding Compose service environment; exporting a host variable alone does not replace the hard-coded Compose value.

The role health endpoints are `127.0.0.1:3031/health` (Orchestra) and `127.0.0.1:3032/health` (Rover). A healthy Rover in Standby returns `200 OK` when its dataflow is stopped; Orchestra remains healthy while its graph is running and no managed Rover is in Error. The Orchestra Compose healthcheck also validates recording storage and FFmpeg, so those checks can fail independently of power-service Standby health.

The services prune old Dora run logs using `/app/scripts/prune-dora-out.sh`; the repository maintenance command is `./scripts/prune-dora-out.sh --keep 10` (use `--dry-run` to preview).

### Volume Mounts

**Orchestra:**
- `models/.cache/sherpa-onnx` → `/models/sherpa-onnx` (shared Sherpa cache for central STT bundles)
- `orchestra/zenoh_bridge/zenoh_config.json5` → `/app/config/zenoh_config.json5` (bridge path configured by `BRIDGE_ZENOH_CONFIG`)
- `$HOST_RECORDING_PATH` → `/recordings` (required, writable, SELinux relabeled)
- The rootful Docker Engine workstation override omits `userns_mode`;
  image UID/GID `1000:1000` map 1:1 (host user UID 1000 assumed), preserving
  non-root `dora` bind-mount access.

**Rover:**
- `models/.cache/yolo` → `/models/yolo` (YOLO model)
- `models/.cache/reid` → `/models/reid` (OSNet model)
- `models/.cache/sherpa-onnx` → `/models/sherpa-onnx` (TTS model)
- `rover-kiwi/zenoh_bridge/zenoh_config.json5` → `/app/config/zenoh_config.json5` (bridge path configured by `BRIDGE_ZENOH_CONFIG`)
- `rover-kiwi/config` → `/app/config/rover` (arm config, simulation config)
- Workstation rover runs as root with `privileged: true` (base compose), so it
  needs no supplementary `group_add` GIDs for device access.

The verified workstation rover path uses `WORKSTATION_AUDIO_DEVICE` with
`sysdefault:CARD=Camera` by default because that ALSA path was stable in the
rootless container, while the Pulse plugin timed out on this host.

## Model Validation

Validate the pinned cache before building images:

```bash
make check-models
```

Use `make models-reset` when you need a full repo-local cache replacement that
preserves the old cache until the staging cache has passed validation.

## Environment Variables

### Orchestra

| Variable | Default | Description |
|----------|---------|-------------|
| `MONGODB_URI` | `mongodb://localhost:27017` | MongoDB connection string |
| `MONGODB_DATABASE` | `db` | MongoDB database name |
| `JWT_SECRET` | *(auto-generated)* | JWT signing secret — set explicitly in production |
| `ALLOW_DEFAULT_CREDENTIALS` | `false` | Bootstrap mode: allow default admin/password login |
| `SESSION_TTL_SECONDS` | `3600` | Session expiry in seconds |
| `SELECTED_ENTITY_ID` | `rover-kiwi` | Default selected rover |
| `FLEET_ROSTER` | `rover-kiwi` | Comma-separated rover IDs |
| `ZENOH_MODE` | `peer` | Zenoh network mode |
| `SOCKET_IO_PORT` | `3030` | Socket.IO server port |
| `STT_PROFILE` | `en-vad-offline` | Startup-only central STT profile |
| `STT_MODEL_ROOT` | `/models/sherpa-onnx/asr` | Sherpa ASR bundle root |
| `ORCHESTRA_ZENOH_LISTEN_ENDPOINT` | `tcp/127.0.0.1:7448` in workstation override | Loopback endpoint used for local amd64 Docker verification |
| `HOST_RECORDING_PATH` | *(required)* | Existing dedicated host directory below `/home`; mounted at `/recordings` |
| `RECORDING_MAX_CONCURRENT` | `64` | Upper bound for concurrent rover sessions; lower it for constrained hosts |
| `RECORDING_MAX_DURATION_SECONDS` | `3600` | Per-session duration guard |
| `RECORDING_MAX_OUTPUT_BYTES` | `4294967296` | Per-session output-size guard |
| `RECORDING_MIN_FREE_BYTES` | `1073741824` | Minimum free space required before recording/startup |
| `RECORDING_QUEUE_CAPACITY` | `8` | Bounded per-session input queue |
| `RECORDING_STARTUP_TIMEOUT_SECONDS` | `30` | Recorder startup readiness timeout |
| `RECORDING_FINALIZATION_TIMEOUT_SECONDS` | `30` | FFmpeg/clip finalization timeout on stop/shutdown |
| `RECORDING_VIDEO_QUEUE_CAPACITY` | `16` | Bounded video-frame queue for recorder intake |
| `RECORDING_AUDIO_QUEUE_CAPACITY` | `32` | Bounded audio-frame queue for recorder intake |
| `RECORDING_SCHEDULER_ENABLED` | `false` | Set exactly to `true` to enable schedule API admission and scheduler process health. Manual recording remains available when false. |
| `RECORDING_SCHEDULER_HORIZON_DAYS` | `35` | Durable occurrence materialization horizon (7–366). |
| `RECORDING_SCHEDULER_MAX_FUTURE_DAYS` | `365` | Latest permitted one-time schedule date (7–366). |
| `RECORDING_SCHEDULER_MAX_SCHEDULES_PER_ENTITY` | `100` | Per-rover enabled-schedule limit. |
| `RECORDING_SCHEDULER_RECONCILE_SECONDS` | `30` | Recorder snapshot/reconciliation interval. |
| `RECORDING_SCHEDULE_QUEUE_CAPACITY` | `64` | Bounded web-to-scheduler command/query admission. |
| `RECORDING_SCHEDULE_REQUEST_TIMEOUT_SECONDS` | `15` | Request deadline before web admission expires. |
| `RECORDING_SCHEDULER_READY_LEASE_SECONDS` | `90` | Web admission lease; expires closed without a periodic Ready status (10–300, at least twice the reconciliation interval). |

### Scheduler rollout, health, and rollback

Scheduling shares `MONGODB_URI` and `MONGODB_DATABASE` with Orchestra. It creates
its indexes before emitting work, requests a recorder snapshot, then replays only
durable intent. Retry timing is deliberately fixed at 1, 2, 4, 8, 16, and then
30 seconds; terminal occurrence records expire after 90 days.

Start with the Schedule API disabled, verify the normal manual recording flow,
then enable it in the same Compose invocation:

```bash
RECORDING_SCHEDULER_ENABLED=true make up-orchestra
docker inspect --format '{{.State.Health.Status}}' robo-orchestra
docker top robo-orchestra
```

When enabled, container health also requires the `recording_scheduler` process.
The scheduler publishes `initializing`, `ready`, or `degraded` state to the web
bridge. The bridge rejects new schedule commands and queries until ready, and
again while Mongo/index/reconciliation recovery is degraded; manual rover
control and manual recording remain independently available. A missing Ready
update also expires after the readiness lease, so a scheduler crash fails
schedule admission closed instead of accepting work that cannot be processed.

Use `docker logs robo-orchestra` for structured scheduler lifecycle records:
readiness, reconciliation timeouts/recovery, command conflicts, feedback
retries and failed transitions, missed occurrences, due starts, stops, and
periodic/shutdown metric snapshots (occurrences, groups, and active groups).
Web admission queue depth is logged for each accepted command or query. These
records deliberately omit Mongo URI details and credentials.

To roll back, first set `RECORDING_SCHEDULER_ENABLED=false` to reject new
schedule requests without disabling manual recording. Let any active scheduled
group reach its planned stop boundary (or use the authenticated manual stop),
then stop/remove the scheduler node if required. Preserve the Mongo volume for
the 90-day terminal-occurrence retention window; take a Mongo backup before
index migration or destructive operational maintenance.

### Rover-Kiwi

| Variable | Default | Description |
|----------|---------|-------------|
| `ENTITY_ID` | `rover-kiwi` | Rover's unique ID |
| `SOURCE_TYPE` | `webcam` | Camera type (webcam/rtsp) |
| `SOURCE_URI` | `/dev/video0` | Camera device path |
| `YOLO_CONFIDENCE` | `0.5` | YOLO detection threshold |
| `ZENOH_MODE` | `peer` | Zenoh network mode |
| `ROVER_ZENOH_CONNECT_ENDPOINT` | `tcp/127.0.0.1:7448` in workstation override | Loopback endpoint used for local amd64 Docker verification |
| `AUDIO_DEVICE` | `sysdefault:CARD=Camera` in workstation override | Stable capture device override for the current workstation container path |

Example:
```bash
MONGODB_URI=mongodb://mongo-host:27017 JWT_SECRET=$(openssl rand -base64 32) make up-orchestra
SOURCE_URI=/dev/video2 make up-rover
```

## File Structure

```
docker/
├── Dockerfile.orchestra          # Orchestra multi-stage build (x86_64)
├── Dockerfile.rover-kiwi         # Rover multi-stage build (ARM64)
├── Cargo.orchestra.toml          # Orchestra-only Cargo workspace (used in Docker)
├── Cargo.rover.toml              # Rover-only Cargo workspace (used in Docker)
├── docker-compose.yml            # Compose config with profiles
├── .dockerignore                 # Exclude build artifacts
├── README.md                     # This file
└── scripts/
    ├── download-models.sh        # Compatibility wrapper around models/scripts/setup-models.sh ensure
    ├── entrypoint-orchestra.sh   # Orchestra startup script
    └── entrypoint-rover.sh       # Rover startup script
```

## Makefile Commands

| Command | Description |
|---------|-------------|
| `make help` | Show all available commands |
| `make models` | Ensure the pinned repo-local model and runtime cache |
| `make models-reset` | Rebuild the repo-local model cache atomically |
| `make build-orchestra` | Build orchestra image (x86_64) |
| `make build-rover` | Build rover image (ARM64, native) |
| `make build-rover-cross` | Build rover image (cross-compile) |
| `make build-all` | Build both images |
| `make up-orchestra` | Start orchestra container |
| `make up-rover` | Start rover container |
| `make down` | Stop all containers |
| `make logs-orchestra` | View orchestra logs |
| `make logs-rover` | View rover logs |
| `make shell-orchestra` | Open bash in orchestra |
| `make shell-rover` | Open bash in rover |
| `make status` | Show orchestra/rover container status (`docker ps -a`) |
| `make clean` | Remove containers and images |
| `make check-models` | Validate pinned model/runtime artifacts and fail on missing, corrupt, or unverified assets |

For container inspection, prefer `docker ps`, healthchecks, `docker top`, and
service logs. `dora list` without `DORA_COORDINATOR_PORT=6013|6014` is unreliable
in-container; for Rover inspection use `DORA_COORDINATOR_PORT=6014 dora list --format json`.

## Troubleshooting

### Orchestra

**Issue: Sherpa STT model missing**
```
ERROR: required STT model file missing: ...
```

**Solution:**
```bash
make models
```

**Issue: Web UI not accessible**

Check if the container is running:
```bash
docker ps | grep robo-orchestra
make logs-orchestra
```

**Issue: Orchestra reports recording readiness failure**

Typical messages include `HOST_RECORDING_PATH is not mounted`, `recording
directory is not writable`, or an unavailable FFmpeg encoder. Check the
deployment directory and image user ownership:

```bash
test -d "$HOST_RECORDING_PATH"
stat -c '%u:%g %a %n' "$HOST_RECORDING_PATH"
docker inspect robo-orchestra --format '{{json .State.Health}}'
docker logs robo-orchestra
```

The container must remain non-root and the host directory must be writable by
the mapped `dora` user. Rootful Docker Engine maps image UID/GID
`1000:1000` 1:1. Do not solve this
by mounting `/home` broadly, using `:U` (which changes host ownership), or
running the recorder as root.

Recording files are finalized on the host, so they survive `docker compose
down`, image rebuilds, and container replacement. Stop the stack, preserve the
directory, correct ownership/labels, then start it again:

```bash
docker compose -f docker/docker-compose.yml --profile orchestra down
install -d -m 700 -o "$(id -u)" -g "$(id -g)" "$HOST_RECORDING_PATH"
docker compose -f docker/docker-compose.yml --profile orchestra up -d --build
```

### Rover

**Issue: Camera not found**
```
WARNING: /dev/video0 not found
```

**Solution:**
- Ensure camera is connected: `ls /dev/video*`
- Check if container is privileged: `docker inspect robo-rover-kiwi | grep Privileged`
- Try different camera: `SOURCE_URI=/dev/video2 make up-rover`

**Issue: YOLO/OSNet model not found**

**Solution:**
```bash
make models
make check-models
```

**Current workstation note:** the phase 10 verified amd64 override does not use
manual `AUDIO_GID` wiring. Prefer the workstation override plus
`WORKSTATION_AUDIO_DEVICE=sysdefault:CARD=Camera` if rover audio frames stay at
zero.

**Issue: Audio playback fails with ALSA `snd_pcm_open` error on a non-workstation or custom container path**
```
ALSA lib pcm_dmix.c:999:(snd_pcm_dmix_open) unable to open slave
```

This usually means the container process is not mapped into the host audio
group and you are not using the phase 10 workstation override path.

**Solution:** only for custom or legacy container launches, pass the correct
audio GID when starting the rover:
```bash
AUDIO_GID=$(getent group audio | cut -d: -f3) make up-rover
```

You can also add it to a `.env` file in the `docker/` directory so it's set automatically:
```bash
echo "AUDIO_GID=$(getent group audio | cut -d: -f3)" >> docker/.env
```

**Issue: Zenoh connection timeout**

Check network configuration:
```bash
# Verify both containers can reach each other
docker exec robo-orchestra ping <rover-ip>
docker exec robo-rover-kiwi ping <orchestra-ip>

# Check bridge Zenoh config (`BRIDGE_ZENOH_CONFIG`; default path shown below)
make shell-orchestra
cat /app/config/zenoh_config.json5
```

### General

**Issue: Build fails with dependency errors**

Try clean rebuild:
```bash
make clean
make build-orchestra  # or build-rover
```

**Issue: Container exits immediately**

Check logs for errors:
```bash
make logs-orchestra  # or logs-rover
```

## Development

### Modifying Dataflow

During development, you can mount the dataflow YAML files to test changes without rebuilding:

```yaml
# In docker-compose.yml (uncomment):
volumes:
  - ../orchestra/orchestra-dataflow.yml:/app/dataflow/orchestra-dataflow.yml:ro
```

Then restart:
```bash
make down
make up-orchestra
```

### Building with Custom Tags

```bash
# Custom tag
docker compose -f docker/docker-compose.yml --profile orchestra build --build-arg TAG=dev

# No cache
docker compose -f docker/docker-compose.yml --profile orchestra build --no-cache
```

## Cross-Compilation for ARM64

To build rover images from an x86_64 workstation:

1. **Setup buildx:**
```bash
docker run --privileged --rm tonistiigi/binfmt --install all
docker buildx create --name multiarch --use
```

2. **Build:**
```bash
make build-rover-cross
```

3. **Save and transfer:**
```bash
docker save robo-fleet-dora-rs-rover-kiwi:latest | gzip > rover-image.tar.gz
scp rover-image.tar.gz pi@raspberry-pi:~
ssh pi@raspberry-pi 'docker load < rover-image.tar.gz'
```

## Production Deployment

### Recommended Configuration

1. **Use secrets for authentication:**
```bash
# Generate a strong JWT secret and point to your MongoDB instance
export JWT_SECRET=$(openssl rand -base64 32)
export MONGODB_URI=mongodb://your-mongo-host:27017
make up-orchestra
```

2. **Configure CORS for production:**
```yaml
# In docker-compose.yml
environment:
  ALLOWED_ORIGINS: "https://your-domain.com"
```

3. **Resource limits:**
```yaml
# In docker-compose.yml
deploy:
  resources:
    limits:
      cpus: '4'
      memory: 4G
```

4. **Restart policy:**
```yaml
restart: always
```

### Security Considerations

- The rover container runs with `privileged: true` for hardware access. In production, use explicit device mapping:
  ```yaml
  devices:
    - /dev/video0:/dev/video0
    - /dev/snd:/dev/snd
  cap_add:
    - SYS_RAWIO
  ```

- Store sensitive credentials in `.env` file (not committed to git):
  ```bash
  cp docker/.env.example docker/.env
  # Edit docker/.env — set MONGODB_URI, JWT_SECRET, and ALLOW_DEFAULT_CREDENTIALS
  ```

- Use HTTPS/TLS for web UI in production with reverse proxy (nginx, traefik)

## Support

For issues or questions:
- Check [CLAUDE.md](../CLAUDE.md) for system architecture
- Review [README.md](../README.md) for feature documentation
- Open an issue on the repository
