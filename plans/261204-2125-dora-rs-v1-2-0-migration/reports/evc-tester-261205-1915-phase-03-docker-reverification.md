# Phase 03 Docker/CI Re-verification

**Operation:** `run`; read-only verification. **Overall: FAIL** — both amd64 images built and passed CLI/dependency checks, but Compose startup failed before either target service started. The required health and in-container startup checks therefore remain unavailable.

I reran Phase 03 verification steps 0–6 on Docker Engine 29.10.1, Linux amd64; no source, compose, Dockerfile, CI, test, plan, or `.env` changes were made. Both runtime images report `dora-cli 1.2.0`, and host/orchestra/rover dependency trees match. Compose `up -d` failed with `unable to find group keep-groups: no matching entries in group file`; teardown completed without `-v`, preserving volumes and the unrelated running containers.

## Scope, authority, and selection

- Read-only authority; only this report was written in the repository. No image push, source repair, model download, or direct `.env` read; no secret-bearing values printed.
- Required resources loaded: `/home/loidinh/.agents/skills/test/SKILL.md`, `references/test-principles.md`, `references/code-validation.md`; Phase 03 instructions and previous verification report read. `README.md` is empty (0 bytes).
- Environment for every Compose command: `XDG_RUNTIME_DIR=/run/user/1000 HOST_RECORDING_PATH=/home/loidinh/robo-fleet-recordings`; recording directory exists, owner `1000:1000`; `docker/.env` was not opened directly. Compose resolved it normally, and only the effective `STT_PROFILE` was filtered (`en-vad-offline`). Model/runtime directories exist.
- Risk map: Docker/CLI compatibility → build and actual image process checks; Cargo dependency drift → host vs builder trees; startup/env rewrite → real Compose service startup and container observations; stale pins/package metadata → exact grep and TOML assertions. Deployment/process checks are the relevant layer; no unit suite or coverage threshold substitutes for them. No new tests authorized or added.
- Logs: `/tmp/claude-1000/s/182752494717/scratchpad/tester-p3-logs/`.

## Execution evidence

**0. Compose config**

- `XDG_RUNTIME_DIR=/run/user/1000 HOST_RECORDING_PATH=/home/loidinh/robo-fleet-recordings docker compose -f docker/docker-compose.yml -f docker/docker-compose.workstation.yml --profile mongodb --profile orchestra --profile rover-kiwi config -q` — exit 0. Existing obsolete `version` attribute warning.
- Same Compose arguments with `config --images` — exit 0: `localhost/robo-rover-kiwi:latest`, `mongo:8.0`, `localhost/robo-orchestra:latest`.

**1. Full image build**

- Same Compose arguments with `build --progress=plain` — exit 0, 629 seconds. Both images built. Rover build log contains `Compiling video_encoder v0.1.0 (/build/rover-kiwi/video_encoder)`; **video_encoder compiled: yes**. No yanked-crate failure; no unlocked retry.

**2. Runtime CLI versions and ORT**

- `docker run --pull=never --rm --entrypoint dora localhost/robo-orchestra:latest --version` — exit 0, `dora-cli 1.2.0`.
- Same command for `localhost/robo-rover-kiwi:latest` — exit 0, `dora-cli 1.2.0`.
- Rover runtime `ls -l /usr/local/lib/libonnxruntime.so*` — exit 0; both `libonnxruntime.so` and `.so.1.16.3` present. `ldd /app/bin/kornia_capture | grep -i onnx` produced no match (`not linked/dlopen`); no direct ONNX dependency appeared in `ldd`.

**3. M3 dependency comparison**

- `docker build --target builder -f docker/Dockerfile.orchestra -t p03-orchestra-builder . --progress=plain` — exit 0, 42 seconds; cached layers.
- `docker build --target builder -f docker/Dockerfile.rover-kiwi -t p03-rover-builder . --progress=plain` — exit 0, 139 seconds; cached layers.
- Host command with `ORT_STRATEGY=system ORT_LIB_LOCATION=/home/loidinh/WS/robo-fleet-dora-rs/models/.runtime/onnxruntime-linux-x64-1.16.3`: `cargo tree -i zenoh -i dora-node-api -i arrow-array --depth 0` — exit 0. Each builder ran `docker run --pull=never --rm <tag> cargo tree -i zenoh -i dora-node-api -i arrow-array --depth 0` — exit 0.

| Package | Host | Orchestra builder | Rover builder |
|---|---:|---:|---:|
| `zenoh` | 1.10.2 | 1.10.2 | 1.10.2 |
| `dora-node-api` | 1.2.0 | 1.2.0 | 1.2.0 |
| `arrow-array` | 59.3.3 | 59.3.3 | 59.3.3 |

- `docker image rm p03-orchestra-builder p03-rover-builder` — exit 0; both temporary tags removed. No other images removed.

**4. Compose startup and runtime checks**

- Before startup, only unrelated `glean-hub-app` (Up) and `glean-hub-server` (Up, healthy) were running.
- Compose `up -d` with required environment — **exit 1**, 8 seconds. MongoDB started and became healthy; rover start failed, orchestra start was interrupted. Exact daemon error: `unable to find group keep-groups: no matching entries in group file`. The workstation overlay's `group_add: keep-groups` is unsupported by this Docker environment. No Compose changes or workaround attempted.
- Target states after failure: `robo-orchestra=created` (no health state); `robo-rover-kiwi=created`, state error identical to the daemon error (no health state). No five-minute health wait was possible because startup failed immediately.
- `docker logs --tail 80` for both targets returned zero lines. Greps for `failed to build dataflow` and `Address already in use` each returned count 0 on those empty logs; **not evidence of clean runtime logs** because neither process started. `docker exec` attempts for temp dataflow `build:` counts and `ZENOH_CONFIG` env counts failed because both target containers were not running; these observations are unavailable. MongoDB health log showed successful probes.
- Default effective `STT_PROFILE` was `en-vad-offline`; its required ASR assets were present under `models/.cache/sherpa-onnx/asr/`. Rover YOLO, ReID, TTS, and local ORT assets were present; no downloads performed.

**5. Teardown and unrelated containers**

- Required Compose `down` (no `-v`) — exit 0. Target containers and Compose network removed; named volume `docker_mongodb-dev-data` remains. Temporary builder tags absent.
- Before and after teardown: `glean-hub-app` remained Up; `glean-hub-server` remained Up and healthy. No unrelated container or volume removed.

**6. Static acceptance**

- `grep -rn '0\.5\.0\|1\.88' docker/Dockerfile.* docker/Cargo.*.toml .github/workflows/rust-format.yml` — exit 1, no matches (expected).
- `grep -n 'ZENOH_CONFIG:' docker/docker-compose.yml` — exit 1, no matches (expected).
- Python `tomllib` parse and assertions on `orchestra/pybullet_sim/pyproject.toml` — exit 0: `requires-python = ">=3.11"`, dependency `dora-rs>=1.2,<2`.
- An initial static-check shell wrapper had a syntax error (exit 2 before any checks ran); corrected invocation above executed the checks. An early auxiliary STT asset probe used the wrong host root and falsely reported missing files; corrected to the mounted `/asr` root, where all required files were present.

## Acceptance disposition

| Acceptance item | Status | Evidence |
|---|---|---|
| Workstation images build; rover `video_encoder` compiles | **PASS** | Compose build exit 0; compile line observed. |
| Runtime images report Dora 1.2.0 | **PASS** | Both image process checks exit 0. |
| Both builder dependency trees match host | **PASS** | All three versions match in both builders. |
| Both containers healthy; clean runtime logs; temp YAML stripped; no runtime `ZENOH_CONFIG` | **FAIL** | Compose startup fails on `keep-groups`; dependent runtime checks unavailable. |
| Stale-version and compose `ZENOH_CONFIG` greps empty | **PASS** | Both expected no-match results. |
| Python and Dora constraints | **PASS** | TOML parsed and exact constraints asserted. |

**Unresolved questions**

- What Docker-compatible workstation overlay setting should replace Podman-specific `group_add: keep-groups`? Not changed under read-only authority.
- The phase's existing Python `dora-rs` 1.x node API changes remain unreviewed; `pybullet_sim` is disabled.

## Coordinator addendum (261205 ~20:15) — runtime checks with Docker-engine override

`keep-groups` / `userns_mode: keep-id` in `docker/docker-compose.workstation.yml` are Podman-only (pre-existing, not Phase 03). Host has no podman. Ran with extra test-only overlay `/tmp/claude-1000/s/182752494717/scratchpad/docker-engine-override.yml` (not in repo): orchestra `userns_mode: !reset null`; rover `group_add: !override ["29","44","992"]` (audio/video/render GIDs).

- `... -f <override> config` exit 0; `up -d --no-build` exit 0; both healthy ~20s, restarts=0; MongoDB healthy.
- Logs: `failed to build dataflow` 0/0; `Address already in use` 0/0; ERROR level 0/0; panics 0/0. "error" substring hits = metric field names in INFO lines.
- Temp YAML `build:` lines: `/tmp/orchestra-dataflow.yml` 0, `/tmp/rover-kiwi-dataflow.yml` 0. `ZENOH_CONFIG` env count 0 in both.
- Cross-machine flow seen: orchestra-bridge `orchestra_zenoh_receive entity_id=rover-kiwi` audio frames; rover gst-camera capture metrics.
- WARN (dora 1.2 new): `failed to create zenoh SHM provider (Unable to create POSIX shm segment: OS error 12) ... falling back to heap-buffered publishes` — Docker default `/dev/shm` 64 MB; perf risk for Phase 04 (consider `shm_size`).
- Other WARNs pre-existing/env: XDG_RUNTIME_DIR in orchestra container, AUDIO_DEVICE fallback, tick queue drops at startup.
- `down` (no `-v`) exit 0; glean-hub-app/server unchanged.

Updated verdict: all Phase 03 acceptance items PASS on Docker Engine with the override; workstation overlay Docker compatibility = follow-up.
