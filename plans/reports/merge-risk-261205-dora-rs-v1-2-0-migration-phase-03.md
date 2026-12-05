# Merge risk: dora-rs v1.2.0 migration, Phase 03

Mode: `--assess-only`. Plan: `plans/261204-2125-dora-rs-v1-2-0-migration/phase-03-docker-ci-and-python-packaging.md`.

## Diff scope
- Working tree vs merge base `36628416391286eab1a3ffcadc02c7f10684c4e6` (`origin/main`). HEAD is `514e09d` on branch `feat/dora-1-2-0-migration`.
- Branch total vs base: 84 files, +4111/−1403. This includes Phases 01–02 and `860b90d`.
- Uncommitted Phase 03 changes: 11 files, +26/−33 (`git diff --ignore-cr-at-eol --stat`).
- Untracked: 2 tester reports and 1 reviewer report (docs only; inspected).

## Visual
```
docker/
  Dockerfile.{orchestra,rover-kiwi}   rust 1.88 → 1.100.1; dora-cli 0.5.0 → 1.2.0 --locked
  Dockerfile.rover-kiwi (+approved)   ORT: GitHub wget (404) → COPY models/.runtime x64 bundle
  Cargo.{orchestra,rover}.toml        dora-node-api 1.2.0 + arrow-v59; dora-core removed
  scripts/entrypoint-*.sh             + sed: strip `build:` from temp dataflow
  docker-compose.yml                  − ZENOH_CONFIG ×2
.github/workflows/rust-format.yml     1.88.0 → 1.100.1
orchestra/pybullet_sim/*              python >=3.11, dora-rs>=1.2,<2
```

## Risk card

**Merge risk: high**

**Alignment:** decent 👀
- Changes cover phase-03 steps 1–9. The ORT bundle switch (`docker/Dockerfile.rover-kiwi:21-24,128-134`) is a user-approved scope extension.
- Gap: the builder ORT COPY and `ORT_LIB_LOCATION` have no effect. With `load-dynamic`, `ort-1.16.3/build.rs:688-690` skips its work unless the strategy is `download`. Reviewer W1.
- Gap: `860b90d` is still in branch scope.

**Impact:** large ⚠️
- Toolchain, dependency and CLI bump in both images, plus a change to the startup YAML in both entrypoints (`entrypoint-orchestra.sh:104`, `entrypoint-rover.sh:248`).
- The rover image now always ships an x64 `libonnxruntime` (`Dockerfile.rover-kiwi:133-134`). `make build-rover` and `build-rover-cross` (`Makefile:113-123`) would therefore produce an arm64 image whose ONNX library cannot load. Reviewer W2.
- The image now needs a locally staged, gitignored `models/.runtime`, so a clean clone or CI build fails until `make models` has run.

**Verification:** poor ⚠️
- Good amd64 evidence:
  - compose build exit 0; `video_encoder` compiled;
  - `dora-cli 1.2.0` in both images;
  - cargo-tree versions match the host (zenoh 1.10.2, dora-node-api 1.2.0, arrow-array 59.3.3);
  - both containers healthy with 0 restarts, 0 ERROR lines and 0 `build:` lines.
  - Source: `evc-tester-261205-1915-phase-03-docker-reverification.md` and its addendum.
- Gap: the runtime checks needed a scratch Docker override, because the repo's workstation overlay is Podman-only (`docker-compose.workstation.yml:7,35-36`).
- Gap: ARM64 has not been built or run.
- Gap: no performance profiling, and Dora 1.2 now logs a SHM fallback to heap buffering (OS error 12). Profiling is required evidence and is deferred to Phase 04.

**Rollback cost:** medium 👀
- All changes are uncommitted or branch-only, with no data changes (`plan.md` Rollback).
- Once deployed, rolling back means reinstalling dora-cli 0.5 and rebuilding images on both machines in lockstep.

**Error detection:** decent 👀
- Healthchecks and logs proved startup (`docker inspect` healthy; grep counts 0/0).
- Gap: the SHM fallback only logs a WARN; latency would drop without any failure.
- Gap: on ARM, the ORT architecture mismatch would only fail at runtime, when tracking is enabled.

## Evidence table
| Evidence | Source | Result |
|---|---|---|
| Image builds | tester 1915 step 1 | exit 0, 629 s, `video_encoder` compiled |
| Dora CLI version | tester 1915 step 2 | 1.2.0 in both images |
| Dependency drift | tester 1915 step 3 | host = orchestra = rover |
| Runtime health | coordinator addendum | healthy ~20 s, restarts 0, ERROR 0, panics 0 |
| Temp YAML / env | coordinator addendum | `build:` 0/0; `ZENOH_CONFIG` 0/0 |
| `build:` regex safety | reviewer | 32 single-line keys |
| Review | `evc-code-reviewer-261205-2020-phase-03-review.md` | 8/10; 0 critical, 7 warnings |
| ARM64, performance | none | not run |

## Unresolved questions
- Fix W1 (dead builder ORT lines) and W2 (arm64 fail-fast) now, or add them to the backlog?
- Should the Docker-compatible workstation overlay be fixed before Phase 04?
- Keep `860b90d` on this branch?
