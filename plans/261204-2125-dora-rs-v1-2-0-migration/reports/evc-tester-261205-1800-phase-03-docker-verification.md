# Phase 03 Docker/CI Verification

**Operation:** `run`; read-only verification. **Overall: FAIL** — required Docker image build and startup gates did not complete. No source, test, CI, compose, Dockerfile, plan, or `.env` edits; only this authorized report was created in-repo.

## Scope, environment, and selection

- Scope: Phase 03 verification steps 0–6 and listed acceptance criteria; Linux amd64 workstation, Docker Engine/client 29.10.1, default context. ARM64 not in scope.
- Compose environment on every Compose command: `XDG_RUNTIME_DIR=/run/user/1000`, `HOST_RECORDING_PATH=/home/loidinh/robo-fleet-recordings` (directory exists, owner `1000:1000`, mode `775`). `docker/.env` exists; values were not read or printed. Model-cache directories and host ONNX Runtime 1.16.3 directory existed.
- Tester resources loaded: `/home/loidinh/.agents/skills/test/SKILL.md`, `references/test-principles.md`, `references/code-validation.md`; Phase 03 criteria read. Validation only; no repairs or new tests authorized or made.
- Risk → evidence: Docker package/CLI mismatch → actual image/build and process checks → image builds failed, so runtime image versions unavailable; Cargo dependency drift → host vs builder `cargo tree` → orchestra comparison passed, rover blocked; entrypoint/Zenoh startup regression → health/log/temp-YAML/env checks → blocked because Compose created no target containers; static pins/metadata → exact greps and TOML parse → passed. No unit suite is a substitute for these deployment/process checks; none was run.
- Raw command logs: `/tmp/claude-1000/s/182752494717/scratchpad/tester-p3-logs/`.

## Execution evidence

**0. Compose configuration**

- `docker compose -f docker/docker-compose.yml -f docker/docker-compose.workstation.yml --profile mongodb --profile orchestra --profile rover-kiwi config -q` — exit 0.
- Same command with `config --images` — exit 0; images: `localhost/robo-rover-kiwi:latest`, `mongo:8.0`, `localhost/robo-orchestra:latest`. Compose emitted the existing obsolete `version` attribute warning.

**1. Full image build and builder stages**

- Compose `... build` — exit 1, 30 seconds. First failure: rover ONNX-runtime downloader at `Dockerfile.rover-kiwi:131`; `wget -q https://github.com/microsoft/onnxruntime/releases/download/v1.16.3/onnxruntime-linux-x64-1.16.3.tgz` exited 8. Orchestra and rover builder apt stages were canceled; no `video_encoder` compilation in this attempt.
- `docker build --target builder -f docker/Dockerfile.orchestra -t p03-orchestra-builder .` — exit 0, 623 seconds. `cargo install dora-cli --version 1.2.0 --locked` succeeded; orchestra release build completed. `docker run --rm p03-orchestra-builder dora --version` — exit 0, `dora-cli 1.2.0`.
- `docker build --target builder -f docker/Dockerfile.rover-kiwi -t p03-rover-builder .` — exit 1, 556 seconds. Locked `dora-cli 1.2.0` install succeeded. Rover `cargo build --release` failed (101): `ort v1.16.3` build script requested ONNX Runtime 1.16.0 and got HTTP 404 for `onnxruntime-linux-x64-1.16.0.tgz`. No `Compiling video_encoder` line; **video_encoder was not observed compiled**.
- No yanked-crate failure occurred; no unlocked retry attempted.

**2. Runtime image versions**

- Both configured tags were absent (`docker image inspect` exit 1). Safe non-pulling attempts `docker run --pull=never --rm --entrypoint dora localhost/robo-orchestra:latest --version` and the corresponding `localhost/robo-rover-kiwi:latest` command each exited 125: no such image. Runtime-image CLI version acceptance is blocked; builder-stage orchestra CLI did report 1.2.0.

**3. M3 dependency comparison**

Host command: `ORT_STRATEGY=system ORT_LIB_LOCATION=/home/loidinh/WS/robo-fleet-dora-rs/models/.runtime/onnxruntime-linux-x64-1.16.3 cargo tree -i zenoh -i dora-node-api -i arrow-array --depth 0` — exit 0.

| Package | Host | Orchestra builder | Rover builder |
|---|---:|---:|---:|
| `zenoh` | 1.10.2 | 1.10.2 | unavailable |
| `dora-node-api` | 1.2.0 | 1.2.0 | unavailable |
| `arrow-array` | 59.3.3 | 59.3.3 | unavailable |

Orchestra command `docker run --rm p03-orchestra-builder cargo tree -i zenoh -i dora-node-api -i arrow-array --depth 0` — exit 0; all three match host. Rover equivalent was attempted with `--pull=never` and exited 125 because the failed build did not create `p03-rover-builder`; comparison is blocked. `docker image rm p03-orchestra-builder p03-rover-builder` — exit 1; orchestra tag was untagged/deleted, rover tag was already absent. No other image was removed.

**4. Compose startup and runtime checks**

- `docker compose -f docker/docker-compose.yml -f docker/docker-compose.workstation.yml --profile mongodb --profile orchestra --profile rover-kiwi up -d` — exit 1, 47 seconds; failed again at the rover Dockerfile ONNX Runtime 1.16.3 `wget` step (exit 8). No image tags or target containers were created.
- `docker ps -a` showed only the unrelated `glean-hub-app` and `glean-hub-server`. `docker inspect --format '{{.State.Health.Status}}' robo-orchestra` and `robo-rover-kiwi` each exited 1 (`no such object`). Health, `docker logs` error counts, temp dataflow `build:` counts, and container `ZENOH_CONFIG` counts are **unavailable**, not zero; the containers did not exist. The Docker engine's `keep-id` handling was not reached because image build failed first.

**5. Teardown and unrelated containers**

- `docker compose -f docker/docker-compose.yml -f docker/docker-compose.workstation.yml --profile mongodb --profile orchestra --profile rover-kiwi down` (no `-v`) — exit 0. No target containers had been created; no volumes or unrelated images were removed.
- Before: `glean-hub-app` Up; `glean-hub-server` Up (healthy). After `up -d` failure and after `down`: same two containers Up; server remained healthy. No other running containers were present.

**6. Static acceptance**

- `grep -rn '0\.5\.0\|1\.88' docker/Dockerfile.* docker/Cargo.*.toml .github/workflows/rust-format.yml` — exit 1, zero matches (expected no-match result; PASS).
- `grep -n 'ZENOH_CONFIG:' docker/docker-compose.yml` — exit 1, zero matches (expected no-match result; PASS).
- Parsed `orchestra/pybullet_sim/pyproject.toml` with Python `tomllib`; asserted `requires-python = ">=3.11"` and dependency `dora-rs>=1.2,<2` — exit 0 (PASS).
- An initial ad-hoc shell `case` predicate for the displayed metadata returned 1 due to a malformed predicate; exact-line checks and the TOML parse above then passed. No product failure.

## Acceptance disposition

| Acceptance item | Status | Evidence |
|---|---|---|
| Both workstation images build; `video_encoder` compiles | **FAIL** | Compose build exit 1; rover builder fails on ORT download; no `video_encoder` compile line. |
| Runtime images report Dora 1.2.0 | **BLOCKED** | No runtime image tags; only orchestra builder CLI checked (1.2.0). |
| Both builder dependency sets match host | **PARTIAL** | Orchestra matches; rover builder image/tree unavailable. |
| Both containers healthy, clean logs, stripped `build:` and no `ZENOH_CONFIG` | **BLOCKED** | No target containers created; health/log/config observations unavailable. |
| Stale-version / compose `ZENOH_CONFIG` greps empty | **PASS** | Both returned zero matches. |
| pybullet_sim Python and Dora constraints | **PASS** | TOML parsed and both required values asserted. |

**Unresolved questions**

- Which supported Docker-build mechanism should supply ONNX Runtime to `ort v1.16.3`, given the observed 404 for its 1.16.0 download URL and the failing 1.16.3 downloader?
- As noted in Phase 03, the `pybullet_sim` Python `dora-rs` 1.x node API changes remain unreviewed; the sim is disabled.