# Phase 03: Docker, CI and Python packaging
**Status:** DONE (2026-12-05 23:05 +07)

## Context
- Overview: [plan.md](plan.md). Evidence: [reports/research-dora-1-2-0-migration-evidence.md](reports/research-dora-1-2-0-migration-evidence.md) (Infra refs). Review: [reports/red-team-review.md](reports/red-team-review.md), items C1, C2, H2, M3 and L2.
- Depends on Phase 02. The images compile the ported sources and ship the `dora` binary built from `dora-cli`.

## Key insights
- Both Dockerfiles build their own `dora` CLI and copy it into the runtime stage (`COPY --from=builder /usr/local/cargo/bin/dora`). The CLI must be 1.2.0, because a 0.x daemon cannot talk to 1.x nodes.
- **C1 / D10:** 1.2 `dora run` executes every node's `build:` command before running. Upstream v1.2.0 `binaries/cli/src/command/run.rs` calls `build_dataflow(... force_local: true)` and has no skip flag.
  - The runtime stage (`debian:bookworm-slim`) has no cargo and no source.
  - The entrypoints (`entrypoint-orchestra.sh:99-104`, `entrypoint-rover.sh:242-247`) already copy the YAML to `/tmp` and rewrite `path:`. Add one more line that deletes the `build:` lines from the temp copy. All `build:` values are single-line, which was verified.
- **C2 / D9:** `docker/docker-compose.yml:47,141` set `ZENOH_CONFIG` container-wide.
  - Under 1.2 the daemon and every node session would adopt the bridge's config. The orchestra config listens on `tcp/0.0.0.0:7447`, so it would clash with the bridge itself.
  - The bridge never needed this variable: the YAML `env:` overrode it, and the entrypoints export `ORCHESTRA_ZENOH_CONFIG`/`ROVER_ZENOH_CONFIG`. **Delete both lines.**
- Docker builds use `docker/Cargo.{orchestra,rover}.toml`, a subset workspace manifest, plus the root `Cargo.lock`. Builds are not `--locked`. Its `[workspace.dependencies]` must mirror the root (D1, D3). Diff the resolved versions against the host (M3).
- The rover builder has `nasm`/`cmake`. With nasm now on the host, it is a second check for `video_encoder`, not the only one (H2).
- CI only runs `cargo +1.88.0 fmt --check`. Bump it to 1.100.1. The 17 pre-existing fmt diffs stay out of scope.
- `orchestra/pybullet_sim` is disabled in the dataflow, so only its metadata and docs change (D8). Its Python node API diff for 1.x has not been reviewed (see Unresolved).

## Requirements
- Both builders use `rust:1.100.1-bookworm` (tag verified to exist) and run `cargo install dora-cli --version 1.2.0 --locked`.
- Both Docker workspace manifests carry `dora-node-api = { version = "1.2.0", features = ["arrow-v59"] }` and no `dora-core`.
- Both entrypoints strip `build:` before `dora run`. Compose no longer sets `ZENOH_CONFIG`.
- The images build and become healthy on the workstation (amd64).
- pybullet_sim requires Python `>=3.11` and `dora-rs>=1.2,<2`.

## Task: update-docker-images-and-ci
Modify:
1. `docker/Dockerfile.orchestra:4` and `docker/Dockerfile.rover-kiwi:4`: `FROM rust:1.100.1-bookworm AS builder`.
2. `docker/Dockerfile.orchestra:16` and `docker/Dockerfile.rover-kiwi:18`: `RUN cargo install dora-cli --version 1.2.0 --locked`.
3. `docker/Cargo.orchestra.toml:20-21` and `docker/Cargo.rover.toml:31-32`: replace the two dora lines with the single pin.
4. `docker/scripts/entrypoint-orchestra.sh`: after the `path:` sed, add `sed -i '/^[[:space:]]*build:/d' /tmp/orchestra-dataflow.yml` with a comment: `# dora 1.2 'dora run' builds first; binaries are prebuilt in the image`.
5. `docker/scripts/entrypoint-rover.sh`: add the same edit on `"$DATAFLOW_TMP"`.
6. `docker/docker-compose.yml`: delete `ZENOH_CONFIG: /app/config/zenoh_config.json5` at lines 47 and 141. Change nothing else; the file has the user's pending DB-name edit.
7. `.github/workflows/rust-format.yml:17,19`: `1.88.0` → `1.100.1`.
8. `orchestra/pybullet_sim/pyproject.toml:5,9`: `requires-python = ">=3.11"`; `"dora-rs>=1.2,<2"`.
9. `orchestra/pybullet_sim/README.md:63,389` and `quickstart.sh`: use `pip install "dora-rs>=1.2,<2"` and mention Python ≥3.11.

Verify:
1. `export XDG_RUNTIME_DIR=/run/user/$(id -u); docker compose -f docker/docker-compose.yml -f docker/docker-compose.workstation.yml --profile mongodb --profile orchestra --profile rover-kiwi build`. Record whether `video_encoder` compiled in the rover builder.
2. Run `docker run --rm --entrypoint dora <image> --version` for both images. Expect 1.2.0.
3. Run the M3 diff. Build each builder stage (`docker build --target builder -f docker/Dockerfile.<x> -t <x>-builder .`), then in it run `cargo tree -i zenoh -i dora-node-api -i arrow-array --depth 0`. Diff against the host output. Versions must match.
4. Run `... up -d`. Both containers must reach `healthy`. `docker logs` must contain no `failed to build dataflow` and no `Address already in use`. Smoke only: the full E2E is Phase 04.
5. ARM64 is out of acceptance (validation 2026-12-05: amd64 workstation only). Leave a follow-up backlog item.

```evcrate-tasks
[
  {
    "id": "update-docker-images-and-ci",
    "title": "Move Docker builders, dora-cli, Docker manifests, entrypoints, compose env, CI fmt pin and pybullet metadata to dora 1.2.0 / Rust 1.100.1",
    "blocked_by": [
      "workspace-compile-gate"
    ],
    "allowed_files": [
      "docker/Dockerfile.orchestra",
      "docker/Dockerfile.rover-kiwi",
      "docker/Cargo.orchestra.toml",
      "docker/Cargo.rover.toml",
      "docker/scripts/entrypoint-orchestra.sh",
      "docker/scripts/entrypoint-rover.sh",
      "docker/docker-compose.yml",
      ".github/workflows/rust-format.yml",
      "orchestra/pybullet_sim/pyproject.toml",
      "orchestra/pybullet_sim/README.md",
      "orchestra/pybullet_sim/quickstart.sh"
    ],
    "constraints": [
      "Entrypoints: only add the `build:`-stripping sed line; no other behavior change.",
      "docker-compose.yml: only delete the two `ZENOH_CONFIG` lines; preserve the user's pending edits.",
      "Do not change image users, ports, volumes or healthchecks.",
      "pybullet_sim: metadata/docs only, no Python code changes.",
      "Do not push images or tags."
    ],
    "acceptance": [
      "Workstation compose build of orchestra and rover-kiwi images exits 0, including video_encoder in the rover builder.",
      "`dora --version` inside both images reports 1.2.0.",
      "Builder-stage `cargo tree` versions of zenoh, dora-node-api, arrow-array equal the host lock's.",
      "Both containers reach healthy; `docker logs` has no `failed to build dataflow` or `Address already in use`.",
      "`grep -rn '0\\.5\\.0\\|1\\.88' docker/Dockerfile.* docker/Cargo.*.toml .github/workflows/rust-format.yml` and `grep -n 'ZENOH_CONFIG:' docker/docker-compose.yml` return nothing.",
      "pybullet_sim pyproject requires Python >=3.11 and dora-rs>=1.2,<2."
    ],
    "verification": [
      "Run verify steps 1-4 of this phase; record exit codes, image versions, cargo tree diff, container health and log grep counts."
    ]
  }
]
```

- [x] <!-- evcrate-task:update-docker-images-and-ci --> Update Docker images, entrypoints, CI and Python packaging

## Success criteria
- [x] Both images build with Rust 1.100.1 and ship dora 1.2.0.
- [x] They start healthy without build attempts or port clashes.
- [x] `video_encoder` is compiled.
- [x] The dependency set matches the host.

## Completion
Evidence: [Docker re-verification](reports/evc-tester-261205-1915-phase-03-docker-reverification.md), [review-fix retest](reports/evc-tester-261205-2030-phase-03-review-fix-retest.md), [review cycle 2](reports/evc-code-reviewer-261205-2255-phase-03-review-cycle-2.md), and [merge-risk assessment](../reports/merge-risk-261205-dora-rs-v1-2-0-migration-phase-03-2.md).

ORT now comes from the local `models/.runtime` bundle; the rover image is amd64-only with a fail-fast guard. Runtime checks used a test-only Docker override because the workstation overlay is Podman-only.

## Risks
- **`cargo install dora-cli 1.2.0 --locked` fails on a yanked transitive crate.** Retry without `--locked` only with user approval, and record the versions.
- **`--allow-shell-nodes` gating:** 1.2 may gate `build:` or shell nodes differently. Stripping `build:` sidesteps this either way.
- **ARM64 rover image unverified.** Accepted by the user; amd64 workstation is the acceptance target. ARM build is a follow-up.

## Security
- Same official `rust` base image. The orchestra image keeps its non-root `dora` user; the rover image stays root, unchanged.
- `ZENOH_CONFIG` removal narrows what the dora daemon listens on. The daemon keeps its loopback default.
- No secrets touched; `docker/.env` is untouched.

## Unresolved
- Python `dora-rs` 1.x node API changes for `pybullet_sim` are not reviewed, because the sim is disabled.
