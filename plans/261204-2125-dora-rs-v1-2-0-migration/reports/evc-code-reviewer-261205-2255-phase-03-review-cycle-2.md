# Code Review Cycle 2 — Phase 03 Docker, CI, Python packaging (dora 0.5 → 1.2.0)

**Score: 9/10.** 0 critical issues, 0 new warnings. W1 and W2 are fixed correctly, and W3 is resolved as a side effect. Nothing else in the 11-file diff regressed. The remaining items are the accepted backlog (W4–W7) plus two low-severity notes.

## Scope
- Reviewed: working-tree diff vs HEAD `514e09d` (`git diff --ignore-cr-at-eol`), 11 files, +27/−32. `docker/Dockerfile.rover-kiwi` is +11/−16.
- Context read:
  - cycle-1 review; retest report and its coordinator addendum;
  - full `docker/Dockerfile.rover-kiwi` (builder ENV, downloader, runtime stage);
  - `Makefile:110-124`; `models/scripts/setup-models.sh` (staging arch);
  - `ort-1.16.3/{Cargo.toml,build.rs}` and `sherpa-onnx-sys-1.13.3/build.rs` in the cargo registry;
  - every tracked `Cargo.toml`; `Cargo.lock`; `rust-toolchain.toml`.
- Plan file not updated, per the read-only constraint. `update-docker-images-and-ci` (phase-03:89) is still `[ ]`; the coordinator should tick it once accepted.

## Fix verification

### W1/W3: builder uses only `ENV ORT_STRATEGY=system` (`docker/Dockerfile.rover-kiwi:21-24`): CORRECT
- `ort-1.16.3/build.rs` `main()`:
  - With `load-dynamic`, `real_main` runs only if `download-binaries` is on **and** `ORT_STRATEGY` is unset or `download`.
  - `system` makes the build script a no-op: no link, no download, and `ORT_LIB_LOCATION` is never read.
- **Safe for every ort feature set in the rover build:**
  - `Cargo.lock` has a single `ort 1.16.3`. Its only reverse dependencies are `kornia_capture`, `object_detector` and `reid_extractor`.
  - All 3 declare `default-features = false, features = ["load-dynamic", "download-binaries"]`.
  - Features are additive and unified for one crate version in one `cargo build -p … -p …` invocation, so `load-dynamic` is always on and no link-time ORT is ever needed.
  - The non-`load-dynamic` branch (`real_main(true)`, which would need `ORT_LIB_LOCATION`) is unreachable.
- Other ONNX consumer: `sherpa-onnx-sys` (`edge_voice`, `static`) reads only `SHERPA_ONNX_LIB_DIR` and `SHERPA_ONNX_ARCHIVE_DIR`, not `ORT_*`, so it is unaffected.
- ENV is set before both cargo builds (the dummy dependency pre-build and the real build), and `cargo install dora-cli` (no ort) comes before it. ENV is stage-scoped, so it does not leak into the runtime image.
- Runtime: `ORT_DYLIB_PATH=/usr/local/lib/libonnxruntime.so` (`:207`, compose `:157`) and the entrypoint existence check (`entrypoint-rover.sh:211`) cover the dlopen side. The retest confirmed the 17 MB `.so` is present.
- Comment is accurate and explains why.

### W2: amd64 guard in `onnxruntime-downloader` (`docker/Dockerfile.rover-kiwi:130-136`): CORRECT
- `ARG TARGETARCH` is declared in-stage. `RUN [ "$TARGETARCH" = "amd64" ] || { …; exit 1; }` comes **before** `COPY models/.runtime/onnxruntime-linux-x64-…`.
- **Order:** in BuildKit LLB the COPY op takes the RUN's output as its base, so it cannot execute until the guard succeeds. The runtime stage's `COPY --from=onnxruntime-downloader` depends on the whole stage, so an arm64 build cannot produce an image.
- Arm64 paths:
  - Native arm64 (`make build-rover`): guard exits 1 with a clear message.
  - Cross build with qemu (`make build-rover-cross`): guard exits 1.
  - Cross build without qemu: `exec format error` (retest step 3). Fails either way, never silently.
- `setup-models.sh:495,514` always stages the x64 bundle, even on an arm64 host. The COPY source therefore usually exists, and the guard is what actually blocks arm64. Correct.
- The `ARG TARGETARCH` value is part of the RUN cache key, so a cached amd64 pass cannot be reused for arm64.

## Critical issues
None.

## Warnings
None new. W4 (`.dockerignore`), W5 (`ROVER_ZENOH_CONFIG` default), W6 (Podman-only overlay), W7 (SHM) and the cycle-1 suggestions are accepted follow-ups and are not re-flagged.

## Suggestions (low, optional)
1. **The guard needs `TARGETARCH` to be populated** (`Dockerfile.rover-kiwi:135`).
   - BuildKit fills it in; the legacy builder (`DOCKER_BUILDKIT=0`) leaves it empty, so the guard would then fail on amd64 too.
   - Low impact: the legacy builder is deprecated, and the old code already chose the wrong arch (`aarch64`) when the value was empty.
   - Buildah/Podman also populate it, but I did not verify this here.
   - Optional hardening: `[ "${TARGETARCH:-$(dpkg --print-architecture)}" = "amd64" ]`.
2. **The guard message may be hidden by the COPY error if the bundle is unstaged.** BuildKit can try to checksum the COPY source while the RUN is still pending. With a missing `models/.runtime`, the first error may then be `not found` instead of the guard text. This is cosmetic, because the build fails either way.
3. **`Makefile:35-36,114,118` still advertise "ARM64" builds** that now fail by design. Relabel them, e.g. "(ARM64: blocked until aarch64 ORT bundle; see backlog)", so the fail-fast exit is not mistaken for breakage. Cosmetic; it fits with the ARM follow-up.
4. **Residual risk, no action now:** if `ort` 2.x is ever added alongside 1.16.3, or a crate uses ort without `load-dynamic`, the `system` strategy would need `ORT_LIB_LOCATION` again. A comment already flags the strategy. Dropping `download-binaries` (the cycle-1 cross-phase suggestion) would remove the env dependency entirely.

## Regression check: rest of the diff
- `rust-format.yml` `1.100.1` matches `rust-toolchain.toml` (`channel = "1.100.1"`) and both `FROM rust:1.100.1-bookworm` lines.
- Both Cargo manifests use dora-node-api `1.2.0` with `arrow-v59` and have `dora-core` removed; consistent with cycle 1.
- Both Dockerfiles install dora-cli `1.2.0 --locked`, matching node-api.
- Compose: only the `ZENOH_CONFIG` lines were removed (×2). Entrypoints: only the `build:` strip on the temp YAML. Both are unchanged since cycle 1 and still LF-only (0 CR).
- pybullet_sim: `requires-python>=3.11` and `dora-rs>=1.2,<2` are consistent across pyproject, README and quickstart.
- The downloader no longer installs `wget` or reaches the network (smaller, offline-reproducible stage). The mixed CRLF/LF is preserved; new lines are LF, as intended.
- No secrets, ports, users or healthchecks changed.

## Positive
- Minimal, targeted fixes. The 18 MB builder layer and the false dependency on `models/.runtime` are gone, which also improves dependency-cache reuse.
- The fail-fast guard turns the cycle-1 silent wrong-arch image into a build-time error with a clear message.

## Validation (read-only; no docker build/run per constraints)
| Command | Result |
|---|---|
| `git diff --ignore-cr-at-eol --stat` | 11 files, +27/−32; matches brief |
| `grep -n ORT_STRATEGY\|ORT_LIB_LOCATION\|ORT_DYLIB_PATH docker/ Makefile .github/` | Builder has only `ORT_STRATEGY=system` (`:24`); no `ORT_LIB_LOCATION` or `/opt/onnxruntime`; runtime `ORT_DYLIB_PATH` `:207`, compose `:157` |
| `ort-1.16.3/build.rs` `main()` and `Cargo.toml [features]` | `load-dynamic` + `system` makes the build script a no-op; `real_main(true)` only without `load-dynamic` |
| `git ls-files '*Cargo.toml' \| xargs grep ort/onnx` + `Cargo.lock` reverse deps | One `ort 1.16.3`; 3 dependents, all `load-dynamic` |
| `sherpa-onnx-sys-1.13.3/build.rs` env reads | No `ORT_*`; unaffected |
| `grep x64/aarch64 models/scripts/setup-models.sh` | Stages x64 only; guard is the effective arm64 block |
| `cat rust-toolchain.toml` | `1.100.1`, matches CI and Dockerfiles |
| `grep -c $'\r' docker/scripts/entrypoint-*.sh` | 0 / 0 |
| Retest report + addendum | Build exit 0 (ort and video_encoder compiled); `.so` + dora 1.2.0 in image; compose healthy, 0 restarts; guard: arm64 exit 1, amd64 exit 0 |

## Unresolved questions
- A real arm64 BuildKit run of the guard (with qemu) is still unobserved. The logic is verified, but the emitted diagnostic is not. Is a rerun on an emulation-capable host worth the effort, or is the addendum enough?
- Should the `Makefile` ARM targets be relabeled now (trivial), or together with the ARM ORT follow-up?
