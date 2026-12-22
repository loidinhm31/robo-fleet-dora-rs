# =============================================================================
# Robo-Fleet Docker Makefile
# =============================================================================
# Easy-to-use commands for building and running the robo-fleet system
# in Docker containers with two profiles: orchestra (workstation) and rover-kiwi

.PHONY: help models models-reset check-models build-orchestra build-rover build-all up-orchestra up-rover \
        up-rover-direct up-mongodb down-mongodb logs-mongodb up-workstation down logs-orchestra \
        logs-rover shell-orchestra shell-rover status clean build-rover-cross format format-check \
	        format-file validate-recording-path validate-compose validate-workstation-compose validate-edge-voice-x86 \
	        prune-dora-logs run-power-orchestra run-power-rover

# Default target
.DEFAULT_GOAL := help

# Docker-compatible compose command with file path.
# Keep wrapper compatible with Podman's compose provider on Fedora hosts.
COMPOSE := docker compose -f docker/docker-compose.yml
WORKSTATION_COMPOSE := docker compose -f docker/docker-compose.yml -f docker/docker-compose.workstation.yml
CHECK_POWER_SERVICE_BIN := test -x ./target/release/power_service || { echo "Error: ./target/release/power_service not found or not executable. Build with: cargo build --release -p power_service" >&2; exit 1; }

# =============================================================================
# Help
# =============================================================================
help:
	@echo "╔════════════════════════════════════════════════════════════════════════╗"
	@echo "║              Robo-Fleet Docker Commands                                ║"
	@echo "╚════════════════════════════════════════════════════════════════════════╝"
	@echo ""
	@echo "Setup:"
	@echo "  make models          - Ensure the pinned repo-local model/runtime cache"
	@echo "  make models-reset    - Rebuild the repo-local model cache atomically"
	@echo "  make check-models    - Validate every required pinned model/runtime file"
	@echo ""
	@echo "Build Images:"
	@echo "  make build-orchestra - Build orchestra image (x86_64)"
	@echo "  make build-rover     - Build rover image (ARM64, native build)"
	@echo "  make build-rover-cross - Build rover image (ARM64, cross-compile from x86_64)"
	@echo "  make build-all       - Build both orchestra and rover images"
	@echo ""
	@echo "Run Containers:"
	@echo "  make up-mongodb      - Start loopback MongoDB for native or container testing"
	@echo "  make up-orchestra    - Start orchestra container (workstation)"
	@echo "  make up-rover        - Start rover container (Raspberry Pi, zenoh mode)"
	@echo "  make up-rover-direct - Start rover in direct mode (web UI on rover, no Zenoh)"
	@echo "  make up-workstation  - Start MongoDB + orchestra + rover with amd64 workstation override"
	@echo "  make down-mongodb    - Stop only the local MongoDB container"
	@echo "  make down            - Stop all containers"
	@echo ""
	@echo "Run Native Power Service (shared :6013 daemon):"
	@echo "  make run-power-orchestra [POWER_STATE_FILE=path] - Run native orchestra power_service"
	@echo "  make run-power-rover     [POWER_STATE_FILE=path] - Run native rover power_service"
	@echo '  Default POWER_STATE_FILE: $${XDG_STATE_HOME:-$$HOME/.local/state}/robo-fleet/{orchestra,rover}-power-state.json'
	@echo ""
	@echo "Logs & Monitoring:"
	@echo "  make logs-mongodb    - View MongoDB logs (follow mode)"
	@echo "  make logs-orchestra  - View orchestra logs (follow mode)"
	@echo "  make logs-rover      - View rover logs (follow mode)"
	@echo "  make status          - Show orchestra/rover container status (docker ps -a)"
	@echo "  make validate-edge-voice-x86 - Run the native x86 edge-voice benchmark"
	@echo ""
	@echo "Shell Access:"
	@echo "  make shell-orchestra - Open bash shell in orchestra container"
	@echo "  make shell-rover     - Open bash shell in rover container"
	@echo ""
	@echo "Cleanup:"
	@echo "  make clean           - Remove containers, images, and volumes"
	@echo "  make prune-dora-logs [KEEP=10] [DRY_RUN=1] - Prune old Dora out/<uuid>/ run logs"
	@echo ""
	@echo "Rust formatting:"
	@echo "  make format          - Format the full Rust workspace"
	@echo "  make format-check    - Check formatting without modifying files"
	@echo "  make format-file FILE=path/to/file.rs - Format one Rust file safely"
	@echo "  Note: cargo fmt -- <paths> does not restrict formatting to those paths."
	@echo ""
	@echo "Environment Variables:"
	@echo "  MONGODB_URI          - MongoDB connection string (default: mongodb://127.0.0.1:27017)"
	@echo "  MONGODB_DATABASE     - MongoDB database name (default: gleanHub)"
	@echo "  MONGODB_PORT         - Loopback host port for the local MongoDB container (default: 27017)"
	@echo "  JWT_SECRET           - JWT signing secret (auto-generated if unset, warn-only)"
	@echo "  ALLOW_DEFAULT_CREDENTIALS - Bootstrap mode: allow default admin/password (default: false)"
	@echo "  SESSION_TTL_SECONDS  - Session expiry in seconds (default: 3600)"
	@echo "  ENTITY_ID            - Rover entity ID (default: rover-kiwi)"
	@echo "  ROVER_MODE           - Rover mode: zenoh (default) or direct"
	@echo "  SOURCE_URI           - Camera device (default: /dev/video0)"
	@echo "  AUDIO_GID            - Host audio group GID for /dev/snd access"
	@echo "                         (default: 29 for Debian/Ubuntu;"
	@echo "                          run: getent group audio | cut -d: -f3)"
	@echo "  STT_PROFILE          - en-vad-offline (default) or vi-vad-offline"
	@echo "  STT_MODEL_ROOT       - Sherpa ASR model root"
	@echo "  HOST_RECORDING_PATH  - Existing dedicated /home directory (required for orchestra)"
	@echo "  RECORDING_*          - Bounded media recorder safety limits"
	@echo "  RECORDING_SCHEDULER_ENABLED - Enable schedule API/process health checks (default: false)"
	@echo "  RECORDING_SCHEDULER_* - Scheduler horizon, limits, and reconciliation interval"
	@echo ""
	@echo "Examples:"
	@echo "  make up-mongodb && make build-orchestra && make up-orchestra"
	@echo "  MONGODB_URI=mongodb://127.0.0.1:27017 JWT_SECRET=\$$(openssl rand -base64 32) make up-orchestra"
	@echo "  SOURCE_URI=/dev/video2 make up-rover"
	@echo "  AUDIO_GID=\$$(getent group audio | cut -d: -f3) make up-rover"
	@echo ""

# =============================================================================
# Model Download
# =============================================================================
models:
	@echo "Ensuring repo-local models and ONNX Runtime..."
	@./models/scripts/setup-models.sh ensure

models-reset:
	@echo "Rebuilding repo-local model cache atomically..."
	@./models/scripts/setup-models.sh reset

# =============================================================================
# Build Images
# =============================================================================
build-orchestra: validate-recording-path
	@echo "Building orchestra image (x86_64)..."
	$(COMPOSE) --profile orchestra build

build-rover:
	@echo "Building rover image (ARM64, native build)..."
	$(COMPOSE) --profile rover-kiwi build

build-rover-cross:
	@echo "Building rover image (ARM64, cross-compile from x86_64)..."
	@echo "Note: This requires Docker buildx and QEMU setup"
	docker buildx build --platform linux/arm64 \
		-f docker/Dockerfile.rover-kiwi \
		-t robo-fleet-dora-rs-rover-kiwi:latest \
		--load .

build-all: build-orchestra build-rover

# =============================================================================
# Run Containers
# =============================================================================
up-orchestra: validate-recording-path
	@echo "Starting orchestra container..."
	$(COMPOSE) --profile orchestra up -d
	@echo ""
	@echo "Orchestra started! Access web UI at: http://localhost:3030"
	@echo "Auth: MongoDB at $${MONGODB_URI:-mongodb://127.0.0.1:27017} (db: $${MONGODB_DATABASE:-gleanHub})"
	@echo ""
	@echo "View logs with: make logs-orchestra"

up-rover:
	@echo "Starting rover container (zenoh mode)..."
	$(COMPOSE) --profile rover-kiwi up -d
	@echo ""
	@echo "Rover-Kiwi started!"
	@echo "View logs with: make logs-rover"

up-mongodb:
	@echo "Starting local MongoDB container..."
	$(COMPOSE) --profile mongodb up -d mongodb
	@echo ""
	@echo "MongoDB started on mongodb://127.0.0.1:$${MONGODB_PORT:-27017}"
	@echo "View logs with: make logs-mongodb"

# @env: SOURCE_URI SOURCE_TYPE
up-rover-direct:  ## Start rover in direct-connect mode (web UI on rover, no Zenoh)
	@echo "Starting rover container (direct mode)..."
	ROVER_MODE=direct $(COMPOSE) --profile rover-kiwi up -d
	@echo ""
	@echo "Rover-Kiwi started in direct mode!"
	@echo "Web UI: http://<rover-ip>:3030"
	@echo "View logs with: make logs-rover"

up-workstation: validate-recording-path
	@echo "Starting workstation stack (MongoDB + orchestra + rover-kiwi)..."
	$(WORKSTATION_COMPOSE) --profile mongodb --profile orchestra --profile rover-kiwi up -d
	@echo ""
	@echo "Workstation stack started with amd64 overrides"

down:
	@echo "Stopping all containers..."
	$(WORKSTATION_COMPOSE) --profile mongodb --profile orchestra --profile rover-kiwi down

down-mongodb:
	@echo "Stopping local MongoDB container..."
	$(COMPOSE) --profile mongodb stop mongodb
	-docker rm -f robo-mongodb

# =============================================================================
# Logs
# =============================================================================
logs-mongodb:
	$(COMPOSE) --profile mongodb logs -f mongodb

logs-orchestra:
	$(COMPOSE) --profile orchestra logs -f

logs-rover:
	$(COMPOSE) --profile rover-kiwi logs -f

# =============================================================================
# Shell Access
# =============================================================================
shell-orchestra:
	@echo "Opening shell in orchestra container..."
	@docker exec -it robo-orchestra /bin/bash || echo "Error: Container not running. Start with 'make up-orchestra'"

shell-rover:
	@echo "Opening shell in rover container..."
	@docker exec -it robo-rover-kiwi /bin/bash || echo "Error: Container not running. Start with 'make up-rover'"

# =============================================================================
# Status & Health
# =============================================================================
status:
	@echo "╔════════════════════════════════════════════════════════════════════════╗"
	@echo "║                     Container Status                                   ║"
	@echo "╚════════════════════════════════════════════════════════════════════════╝"
	@echo ""
	@echo "Orchestra Container:"
	@docker ps -a --filter name=robo-orchestra --format '{{.Names}}\t{{.Status}}'
	@echo ""
	@echo "Rover-Kiwi Container:"
	@docker ps -a --filter name=robo-rover-kiwi --format '{{.Names}}\t{{.Status}}'
	@echo ""

# =============================================================================
# Cleanup
# =============================================================================
clean:
	@echo "Removing all containers, images, and volumes..."
	$(WORKSTATION_COMPOSE) --profile mongodb --profile orchestra --profile rover-kiwi down --rmi local -v
	-docker image rm -f localhost/robo-orchestra:latest localhost/robo-rover-kiwi:latest
	@echo "Cleanup complete!"

KEEP ?= 10
DRY_RUN ?=
prune-dora-logs:
	@./scripts/prune-dora-out.sh --keep "$(KEEP)" $(if $(filter 1 true yes,$(DRY_RUN)),--dry-run,)

# =============================================================================
# Advanced Commands
# =============================================================================
restart-orchestra:
	$(COMPOSE) --profile orchestra restart

restart-rover:
	$(COMPOSE) --profile rover-kiwi restart

ps:
	$(COMPOSE) --profile orchestra --profile rover-kiwi ps

# =============================================================================
# Development Helpers
# =============================================================================
format:
	cargo fmt --all

format-check:
	cargo fmt --all -- --check

# Use rustfmt directly for one file. `cargo fmt -- <paths>` forwards paths to
# rustfmt for every workspace target and does not limit Cargo's target selection.
format-file:
	@test -n "$(FILE)" || (echo "Usage: make format-file FILE=path/to/file.rs" && exit 2)
	rustfmt --edition 2021 "$(FILE)"

validate-recording-path:
	@bash ./docker/scripts/validate-recording-path.sh

validate-compose: validate-recording-path
	@echo "Validating docker-compose.yml..."
	$(COMPOSE) --profile mongodb --profile orchestra --profile rover-kiwi config > /dev/null
	@echo "✓ docker-compose.yml is valid"

validate-workstation-compose: validate-recording-path
	@echo "Validating docker-compose.yml + docker-compose.workstation.yml..."
	$(WORKSTATION_COMPOSE) --profile mongodb --profile orchestra --profile rover-kiwi config > /dev/null
	@echo "✓ workstation compose is valid"

validate-edge-voice-x86:
	@echo "Running native x86 edge-voice benchmark..."
	@./scripts/benchmark-edge-voice-x86.sh

check-models:
	@echo "Validating repo-local model and runtime artifacts..."
	@./models/scripts/setup-models.sh check

run-power-orchestra:
	@$(CHECK_POWER_SERVICE_BIN)
	@echo "Starting native Orchestra power_service (shared :6013 daemon)..."
	DORA_ZENOH_MULTICAST=off \
	DORA_COORDINATOR_PORT=6013 \
	POWER_ROLE=orchestra \
	POWER_MANAGED_ROVERS="$${POWER_MANAGED_ROVERS:-rover-kiwi}" \
	POWER_HTTP_PORT=3031 \
	POWER_ZENOH_LISTEN="$${POWER_ZENOH_LISTEN:-tcp/127.0.0.1:7449}" \
	POWER_MANAGE_DAEMON=true \
	POWER_STOP_ON_EXIT="$${POWER_STOP_ON_EXIT:-true}" \
	POWER_SERVICE_URL=http://127.0.0.1:3031 \
	POWER_STATE_FILE="$${POWER_STATE_FILE:-$${XDG_STATE_HOME:-$$HOME/.local/state}/robo-fleet/orchestra-power-state.json}" \
	exec ./target/release/power_service

run-power-rover:
	@$(CHECK_POWER_SERVICE_BIN)
	@echo "Starting native Rover power_service (shared :6013 daemon)..."
	DORA_ZENOH_MULTICAST=off \
	DORA_COORDINATOR_PORT=6013 \
	POWER_ROLE=rover \
	ENTITY_ID="$${ENTITY_ID:-rover-kiwi}" \
	POWER_HTTP_PORT=3032 \
	POWER_ZENOH_CONNECT="$${POWER_ZENOH_CONNECT:-tcp/127.0.0.1:7449}" \
	POWER_MANAGE_DAEMON=false \
	POWER_STOP_ON_EXIT=false \
	POWER_STATE_FILE="$${POWER_STATE_FILE:-$${XDG_STATE_HOME:-$$HOME/.local/state}/robo-fleet/rover-power-state.json}" \
	exec ./target/release/power_service
