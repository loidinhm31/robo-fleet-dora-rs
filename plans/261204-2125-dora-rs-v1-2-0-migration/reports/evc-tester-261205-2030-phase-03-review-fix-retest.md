# Phase 03 Review-Fix Retest (W1 + W2)

**Operation:** `run`; read-only verification, with the requested report as the only repository write. **Overall: PARTIAL** — W1 and the runtime/Compose checks passed; W2's arm64 guard message was not executed because the arm64 build hit an `exec format error` without emulation.

## Scope and selection

- Target: `docker/Dockerfile.rover-kiwi` review fixes W1 (ORT build configuration/runtime bundle separation) and W2 (amd64-only staged bundle guard). No source/test/CI/Compose edits, image pushes, `docker/.env` reads, qemu/binfmt installation, or unrelated image/container/volume removal.
- Policy/procedure loaded from active installed skill: `/home/loidinh/.agents/skills/test/references/test-principles.md` and `code-validation.md`; test skill `/home/loidinh/.agents/skills/test/SKILL.md`. Repository `README.md` was empty (0 bytes); development rules and prior Phase 03 report/addendum were read.
- Environment: Docker Engine 29.10.1, Linux amd64. For every Compose command: `XDG_RUNTIME_DIR=/run/user/1000 HOST_RECORDING_PATH=/home/loidinh/robo-fleet-recordings`. Compose override: `/tmp/claude-1000/s/182752494717/scratchpad/docker-engine-override.yml` (test-only; replaces Podman-only userns/group settings). `docker/.env` values were not printed.
- Risk → evidence → gap → layer → oracle: skipped ort build script / absent runtime ORT library → Docker build plus built-image `ls` and Dora CLI smoke → build/process layer; arm64 bundle copied without guard → Docker `linux/arm64` target build plus source inspection → guard's diagnostic is unconfirmed because no arm64 emulation; startup regression → real Compose health, logs, and generated YAML → healthy status, restart count, exact log markers, and zero `build:` lines. No suite or added tests were selected; this is a deployment/package behavior change with direct image/runtime evidence.

## Execution

Compose base for steps 1, 4, and 5: `docker compose -f docker/docker-compose.yml -f docker/docker-compose.workstation.yml -f /tmp/claude-1000/s/182752494717/scratchpad/docker-engine-override.yml --profile mongodb --profile orchestra --profile rover-kiwi`.

1. **PASS — Rover Compose build.** Command: `docker compose -f docker/docker-compose.yml -f docker/docker-compose.workstation.yml -f /tmp/claude-1000/s/182752494717/scratchpad/docker-engine-override.yml --profile mongodb --profile orchestra --profile rover-kiwi build rover-kiwi --progress=plain` — exit **0**, **353 seconds**. Build log showed `Compiling ort v1.16.3` and `Compiling video_encoder v0.1.0 (/build/rover-kiwi/video_encoder)`. Raw log: `/tmp/claude-1000/s/182752494717/scratchpad/tester-p3c-logs/step1-build.log`.
2. **PASS — Built image/runtime smoke.** Command: `docker run --pull=never --rm --entrypoint sh localhost/robo-rover-kiwi:latest -c 'ls -l /usr/local/lib/libonnxruntime.so*; dora --version'` — exit **0**. Both `/usr/local/lib/libonnxruntime.so` and `.so.1.16.3` existed (17,434,352 bytes); output `dora-cli 1.2.0`. Raw log: `/tmp/claude-1000/s/182752494717/scratchpad/tester-p3c-logs/step2-image-smoke.log`.
3. **BLOCKED — arm64 fail-fast diagnostic.** Command: `docker build --platform linux/arm64 --target onnxruntime-downloader -f docker/Dockerfile.rover-kiwi -t p03-arm-check .` — exit **1**. BuildKit output included the requested text `ONNX Runtime bundle is staged for amd64 only (got 'arm64')` only in the echoed `RUN` expression; it was not emitted as the guard's runtime diagnostic. Actual failure: `exec /bin/sh: exec format error` (arm64 stage could not execute on this host); no qemu/binfmt was installed. No image was created and no image cleanup was needed. Raw log: `/tmp/claude-1000/s/182752494717/scratchpad/tester-p3c-logs/step3-arm64-guard.log`.
4. **PASS — Compose runtime.** Command: `${Compose base} up -d --no-build` — exit **0**. Within the 3-minute wait, `robo-orchestra` and `robo-rover-kiwi` were both `running / healthy`, restart count **0** each. After ANSI color stripping, per-container counts (`failed to build dataflow`, `Address already in use`, exact uppercase level marker ` ERROR `, `panick`) were **0 / 0 / 0 / 0** for orchestra and **0 / 0 / 0 / 0** for rover. `/tmp/rover-kiwi-dataflow.yml` had **0** `build:` lines (`docker exec ... awk` exit **0**). Raw logs: `/tmp/claude-1000/s/182752494717/scratchpad/tester-p3c-logs/step4-orchestra.log` and `step4-rover-kiwi.log`; ANSI-stripped copies are adjacent `.ansi-stripped.log` files. A preliminary case-insensitive `grep -Eci ' ERROR '` counted six lowercase `error` occurrences in orchestra; the required case-sensitive ` ERROR ` marker recount was zero for both containers.
5. **PASS — Teardown and unrelated-container preservation.** Command: `${Compose base} down` (no `-v`) — exit **0**; test containers/network removed, named volume `docker_mongodb-dev-data` remained. Before and after, `glean-hub-app` stayed running/no healthcheck/restarts 0 with ID `c527f644f4c8ec5e3c5adc55e0770a14b7021d5e7b8acb2a190b39c254df0c54`; `glean-hub-server` stayed running/healthy/restarts 0 with ID `0b2747dd6836549e19e9a6a874dbd1ceab3da8523949b58b209c20ecc4d03f78`. Raw log: `/tmp/claude-1000/s/182752494717/scratchpad/tester-p3c-logs/step5-compose-down.log`.
6. **PASS — Requested diff/grep.** `git diff --ignore-cr-at-eol --stat` — exit **0**, **11 files changed, 27 insertions(+), 32 deletions(-)**: `.github/workflows/rust-format.yml`, `docker/Cargo.orchestra.toml`, `docker/Cargo.rover.toml`, `docker/Dockerfile.orchestra`, `docker/Dockerfile.rover-kiwi`, `docker/docker-compose.yml`, `docker/scripts/entrypoint-orchestra.sh`, `docker/scripts/entrypoint-rover.sh`, `orchestra/pybullet_sim/README.md`, `orchestra/pybullet_sim/pyproject.toml`, `orchestra/pybullet_sim/quickstart.sh`. `grep -n 'ORT_LIB_LOCATION\|/opt/onnxruntime' docker/Dockerfile.rover-kiwi` — exit **1**, no matches (expected). Source inspection showed builder `ENV ORT_STRATEGY=system`, no builder `COPY models/.runtime`, and the local x64 bundle `COPY` only in `onnxruntime-downloader`, after `ARG TARGETARCH` and its amd64 guard.

**Execution notes:** Two initial, non-test baseline format probes returned exit **1** (`docker ps` unsupported `.RestartCount` formatter; `docker inspect` template failed where `glean-hub-app` has no `.State.Health` key). Corrected read-only `docker ps`/`docker inspect | jq` queries succeeded and captured the baseline above. No retries were needed for the six requested steps.

## Disposition

- W1: **PASS** — the builder compiled `ort` with only `ORT_STRATEGY=system`; the finished image contains the ORT shared library and Dora CLI smoke passed.
- W2: **PARTIAL** — source has `ARG TARGETARCH`, the amd64 guard, and local x64 bundle copy in the expected order; cross-architecture runtime guard behavior could not be established because BuildKit could not execute the arm64 shell.
- Overall: **PARTIAL**; steps 1, 2, 4, 5, and 6 PASS; step 3 BLOCKED. Logs retained at `/tmp/claude-1000/s/182752494717/scratchpad/tester-p3c-logs/`.

**Unresolved questions**

- Can step 3 be rerun on a host with arm64 binfmt/QEMU to observe the guard's actual emitted diagnostic?

## Coordinator addendum: W2 guard logic
- The guard RUN body from `docker/Dockerfile.rover-kiwi` was run in `debian:bookworm-slim` (amd64) with `TARGETARCH` injected:
  - `arm64`: exit 1, stderr `ONNX Runtime bundle is staged for amd64 only (got 'arm64'); ARM64 is a follow-up`;
  - `amd64`: exit 0.
- On this host without qemu, an arm64 build still fails (exec format error), so it cannot succeed silently. With qemu present, the guard above stops it.
- W2: PASS on logic. A real arm64 BuildKit run is still unverified (no emulation). Overall: PASS.
