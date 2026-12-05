# Code Review — Phase 03 Docker, CI, Python packaging (dora 0.5 → 1.2.0)

**Score: 8/10.** No critical issues. Changes are minimal, they stay in scope, and they match the plan. The runtime evidence (tester report plus coordinator addendum) is enough to accept. The main debt is in the ORT workaround: its builder half does nothing, and the ARM path now fails silently.

## Scope
- Reviewed: working-tree diff vs HEAD `514e09d` (`git diff --ignore-cr-at-eol`), 11 files, about 60 changed lines. Context read: phase-03 plan, tester re-verification report and addendum, full `docker/Dockerfile.rover-kiwi`, compose and workstation overlay, both entrypoints, dataflow YAMLs, `Makefile`, `models/scripts/setup-models.sh`, `ort-1.16.3/build.rs` (cargo registry), `zenoh-1.10.2/src/api/config.rs`.
- Files: `docker/Dockerfile.orchestra`, `docker/Dockerfile.rover-kiwi`, `docker/Cargo.orchestra.toml`, `docker/Cargo.rover.toml`, `docker/scripts/entrypoint-orchestra.sh`, `docker/scripts/entrypoint-rover.sh`, `docker/docker-compose.yml`, `.github/workflows/rust-format.yml`, `orchestra/pybullet_sim/{pyproject.toml,README.md,quickstart.sh}`.
- Plan file not updated: the read-only constraint wins over the actor's "update plan" duty. The checkbox `update-docker-images-and-ci` is still `[ ]`.

## Critical issues
None.

## Warnings
1. **Builder-stage ORT COPY and `ORT_LIB_LOCATION` do nothing** (`docker/Dockerfile.rover-kiwi:21-24`).
   - All three ort users enable `load-dynamic` (`rover-kiwi/{kornia_capture,object_detector,reid_extractor}/Cargo.toml`).
   - `ort-1.16.3/build.rs:686-699`: with `load-dynamic`, `real_main` runs only when `ORT_STRATEGY` is unset or `download`. Any other value, `system` included, makes the build script a no-op, so `ORT_LIB_LOCATION` and `/opt/onnxruntime` are never read. The tester's `ldd` showing no ONNX link agrees.
   - Cost: the builder fails if `models/.runtime` is not staged, even though compilation never needs it, and it adds an 18 MB layer ahead of the dependency cache.
   - Fix: keep only `ENV ORT_STRATEGY=system` and comment why. Better, as a cross-phase follow-up: drop the `download-binaries` feature from the 3 crates. The build script is then a no-op everywhere, and the host stops needing `ORT_STRATEGY` (fresh host builds hit the same GitHub 404 today).
2. **ARM rover image is now silently wrong-arch** (`docker/Dockerfile.rover-kiwi:128-134`, `Makefile:113-123`).
   - The downloader stage hardcodes `onnxruntime-linux-x64-*`.
   - `make build-rover` ("ARM64 native") and `make build-rover-cross` (`--platform linux/arm64`) will still succeed, but they ship an x86-64 `libonnxruntime.so` in an arm64 image. The failure shows up only at runtime, when tracking is enabled (dlopen ELF mismatch).
   - Before this change the stage chose `aarch64` by `TARGETARCH`. ARM is an accepted follow-up, but it should fail at build time, e.g.:
     ```dockerfile
     ARG TARGETARCH
     RUN [ "$TARGETARCH" = "amd64" ] || { echo "ORT bundle staged for amd64 only; ARM follow-up" >&2; exit 1; }
     ```
     Or relabel/disable the two Makefile targets until then.
3. **Several sources of truth for ORT version and arch.**
   - Builder: hardcoded `1.16.3` (`:23`).
   - Downloader: `ARG ORT_VERSION=1.16.3` with hardcoded `x64` (`:133-134`).
   - `setup-models.sh`: `ORT_VERSION`, sha.
   - `--build-arg ORT_VERSION=x` changes only the runtime lib, and the COPY fails unless that bundle is staged.
   - Fix: drop the builder copy (W1). What remains is one ARG plus setup-models. Or make the ARG global (declared before the first `FROM`) and reuse it.
4. **Build context and reproducibility.**
   - `docker/.dockerignore` is **not applied**: compose uses `context: ..`, and Docker reads only `<context>/.dockerignore` or `docker/Dockerfile.rover-kiwi.dockerignore`. This predates Phase 03.
   - With BuildKit (verified path) only COPY-referenced paths are transferred, so the 6.3 GB `models/` is not sent; just `models/.runtime` (18 MB). The classic builder (`DOCKER_BUILDKIT=0`) or other builders would send the whole repo, including `models/.cache` and `target/`.
   - The image now depends on a gitignored, locally staged artifact (`.gitignore:8`), so a clean clone or CI build fails at COPY until `make models` runs. This matches CLAUDE.md's "make models first", but `build-rover*` does not depend on `models`.
   - Integrity: sha256 is checked only at staging (`setup-models.sh:505`), not in the image.
   - Fix (follow-up): add a root `.dockerignore` that excludes `models/.cache/`, `target/` and `.git/`, but **not** `models/.runtime/`. Optionally add a `sha256sum -c` on `lib/libonnxruntime.so.1.16.3` in the downloader stage.
5. **Rover bridge Zenoh config path** (`docker/scripts/entrypoint-rover.sh:230-237`, `rover-kiwi/rover-kiwi-dataflow.yml:279`). Not a regression, but it weakens the plan's C2 premise.
   - `ROVER_ZENOH_CONFIG` is exported only when `ROVER_ZENOH_CONNECT_ENDPOINT` is set. Without the workstation overlay (real rover), `BRIDGE_ZENOH_CONFIG` falls back to the relative `zenoh_bridge/zenoh_config.json5`.
   - The bridge (`rover-kiwi/zenoh_bridge/src/main.rs:34-55`) then likely finds no file and falls back to default peer config, i.e. multicast scouting only.
   - Same behavior before the change: the YAML `env:` always overrode compose's `ZENOH_CONFIG`. So removing `ZENOH_CONFIG` from compose is behavior-neutral for the bridges, and it is correct for the daemon and nodes: zenoh `Config::from_env` reads `ZENOH_CONFIG`.
   - Fix (follow-up): mirror orchestra (`entrypoint-orchestra.sh:61`) with `export ROVER_ZENOH_CONFIG="${ROVER_ZENOH_CONFIG:-/app/config/zenoh_config.json5}"`.
6. **Workstation overlay is Podman-only** (`docker/docker-compose.workstation.yml:7` `userns_mode: keep-id`, `:35-36` `group_add: keep-groups`).
   - This predates Phase 03, but CLAUDE.md's documented `docker compose ... workstation.yml up` fails on Docker Engine, as the tester saw.
   - Out of Phase 03 scope. Track as a follow-up: a separate Podman overlay, or document Podman as a requirement. It must be fixed before Phase 04 runs on Docker without the scratch override.
7. **SHM heap fallback (new dora 1.2 WARN).**
   - Rover already has `ipc: host` (`docker-compose.yml:123`); orchestra has neither `ipc: host` nor `shm_size`.
   - OS error 12 is ENOMEM, which can also come from the `mem_limit` cgroup (shm pages are charged to the memcg), not only the 64 MB tmpfs.
   - Phase 04 follow-up, not a Phase 03 blocker: find which container(s) warn, then add `shm_size` (orchestra) or adjust the limits, and measure.

## `build:` sed regex (`entrypoint-orchestra.sh:104`, `entrypoint-rover.sh:248`)
- Safe for every shipped dataflow: all 32 `build:` keys in `orchestra-dataflow.yml`, `rover-kiwi-dataflow.yml` and `rover-kiwi-direct-dataflow.yml` are single-line plain scalars, each followed by `path:`. Commented `# build:` lines are not matched, which is harmless.
- Runtime evidence: 0 `build:` lines in both temp YAMLs, and no `failed to build dataflow`.
- Residual risk: a future block scalar (`build: |` or `>`) would leave orphan indented lines. That gives a loud YAML error, not a silent one, so it is acceptable. An optional guard is to fail if `grep -qE '^[[:space:]]*build:[[:space:]]*[|>]'` matches before the sed.

## Suggestions
- `docker/docker-compose.yml:46,139` `ZENOH_MODE: peer` is unread: no repo code reads it, and zenoh only reads `ZENOH_CONFIG`. It is dead config; remove it in a later cleanup, out of scope here.
- `orchestra/pybullet_sim/quickstart.sh:24` prints the Python version but does not enforce or mention ≥3.11 (plan item 9 asks for a mention). Add a `sys.version_info >= (3,11)` check. Low.
- Docker builds are still not `--locked` (they use a subset manifest with the root lock). This predates Phase 03, and M3 showed no drift. Consider `cargo build --locked` once the subset manifests resolve cleanly against the root lock.
- After W1, update the builder comment to say why `ORT_STRATEGY=system` is enough.

## Positive
- Minimal, surgical diffs. Mixed CRLF/LF preserved. The compose change is exactly the 2 deletions, and the user's pending edits are untouched.
- The `build:` strip comes right after the existing `path:` rewrite, on the temp copy only, so the source YAML is untouched.
- `dora-core` was dropped from the Docker manifests (matching the root). The `arrow-v59` feature pin is consistent; cargo-tree versions match the host (zenoh 1.10.2, dora-node-api 1.2.0, arrow-array 59.3.3).
- No secrets touched. Image users, ports and healthchecks are unchanged.

## Recommended actions (priority)
1. W2: add the arm64 fail-fast guard, or relabel the ARM Makefile targets (small; worth doing in this phase).
2. W1/W3: drop the builder ORT COPY and `ORT_LIB_LOCATION` (or plan to remove `download-binaries`, cross-phase).
3. Follow-ups to backlog: root `.dockerignore`, rover `ROVER_ZENOH_CONFIG` default, Docker-compatible workstation overlay, SHM sizing (Phase 04), ARM ORT bundle.

## Validation (read-only; no docker build/run per constraints)
| Command | Result |
|---|---|
| `git diff --ignore-cr-at-eol --stat` | 11 files, +26/−33; matches the brief (brief says 12, but `git status` shows 11 modified) |
| `grep -n -A1 '^[[:space:]]*build:' orchestra/*.yml rover-kiwi/*.yml` | 32 matches, all single-line, each followed by `path:` |
| `file docker/scripts/*.sh`; `grep -c $'\r'` | Entrypoints LF-only (0 CR); Dockerfiles/manifests mixed, as stated |
| `ort-1.16.3/build.rs:686-699` inspection | load-dynamic + non-`download` strategy means the build script is a no-op |
| `grep ZENOH_CONFIG/ZENOH_MODE` (repo + zenoh 1.10.2) | Bridges read `BRIDGE_ZENOH_CONFIG`; zenoh reads `ZENOH_CONFIG`; `ZENOH_MODE` unread |
| `ls docker/.dockerignore .dockerignore`; `du -sh models/.runtime` | Only `docker/.dockerignore` exists (not applied); bundle 18 MB |
| Tester report and addendum | Build OK, dora-cli 1.2.0 ×2, deps match, healthy with override, 0 `build:`, 0 `ZENOH_CONFIG` |

## Unresolved questions
- Which container(s) emit the SHM ENOMEM warning? The rover already uses `ipc: host`, so this may be orchestra-only or memcg-related.
- In dora 1.2, what working directory do nodes get under `dora run /tmp/...yml`? This decides whether the rover's relative `BRIDGE_ZENOH_CONFIG` ever resolves (W5).
- Is removing `download-binaries` from the 3 ort crates acceptable to the owner (a Phase 02 file set) as the cleaner ORT fix?
- Should `make build-rover`/`build-rover-cross` be disabled until the ARM ORT bundle exists?
- Python `dora-rs` 1.x API changes for pybullet_sim are still unreviewed (the sim is disabled).
