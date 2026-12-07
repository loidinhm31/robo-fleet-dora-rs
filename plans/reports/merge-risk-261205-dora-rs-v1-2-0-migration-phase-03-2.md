# Merge risk: dora-rs v1.2.0 migration, Phase 03 (review cycle 2)

Mode: `--assess-only`. This supersedes `merge-risk-261205-dora-rs-v1-2-0-migration-phase-03.md` now that W1 and W2 are fixed. Plan: `plans/261204-2125-dora-rs-v1-2-0-migration/phase-03-docker-ci-and-python-packaging.md`.

## Diff scope
- Working tree vs merge base `36628416391286eab1a3ffcadc02c7f10684c4e6` (`origin/main`). HEAD `514e09d`, branch `feat/dora-1-2-0-migration`.
- Uncommitted Phase 03 changes: 11 files, +27/−32 (`git diff --ignore-cr-at-eol --stat`).
- Untracked files are the Phase 03 tester and reviewer reports only.

## Visual
```diff
 docker/Dockerfile.rover-kiwi
-COPY models/.runtime/... /opt/onnxruntime        (builder; no effect)
-ENV ORT_STRATEGY=system ORT_LIB_LOCATION=...
+ENV ORT_STRATEGY=system                          (ort load-dynamic: build.rs no-op)
 onnxruntime-downloader:
+ARG TARGETARCH
+RUN [ "$TARGETARCH" = "amd64" ] || exit 1        (arm64 fails at build time)
 COPY models/.runtime/onnxruntime-linux-x64-${ORT_VERSION} /onnxruntime
```

## Risk card

**Merge risk: high**

**Alignment:** decent 👀
- Phase-03 steps 1–9 are done. The ORT bundle switch (user-approved) and the W1/W2 fixes stay within `docker/Dockerfile.rover-kiwi`. Reviewer cycle 2 scored 9/10 with 0 critical issues (`evc-code-reviewer-261205-2255-phase-03-review-cycle-2.md`).
- Gap: `860b90d` (media_recorder fix) is still in branch scope.

**Impact:** large ⚠️
- Toolchain, dependency and CLI bump in both images, and a change to the startup YAML in both entrypoints (`docker/scripts/entrypoint-orchestra.sh:104`, `entrypoint-rover.sh:248`).
- The rover image now builds for amd64 only, by design (`docker/Dockerfile.rover-kiwi:130-136`), and needs a locally staged `models/.runtime`. `Makefile:114,118` still advertises ARM targets.

**Verification:** poor ⚠️
- amd64 build and runtime pass:
  - rover build exit 0; `ort` and `video_encoder` compiled; `.so` present; dora 1.2.0;
  - both containers healthy with restarts 0;
  - 0 lines for `failed to build dataflow`, `Address already in use`, ERROR or panics;
  - source: `evc-tester-261205-2030-phase-03-review-fix-retest.md`.
- The guard logic was checked: exit 1 on arm64, exit 0 on amd64 (coordinator addendum).
- Gap: the runtime checks needed a scratch Docker override, because the workstation overlay is Podman-only.
- Gap: no real arm64 build (no qemu).
- Gap: no performance profiling while the SHM fallback is active. This is deferred to Phase 04.

**Rollback cost:** medium 👀
- Branch-only and uncommitted, with no data changes.
- After deploy, rolling back means reinstalling dora 0.5 and rebuilding on both machines in lockstep.

**Error detection:** decent 👀
- Healthchecks and logs proved startup. ARM now fails loudly at build time (`Dockerfile.rover-kiwi:135`).
- Gap: the zenoh SHM fallback to heap buffering only logs a WARN, so a latency regression would be silent.

## Evidence table
| Evidence | Source | Result |
|---|---|---|
| Full image builds (cycle 1) | tester 1915 | exit 0; dora 1.2.0; cargo-tree matches host |
| Rover rebuild after W1 | tester 2030 step 1 | exit 0, 353 s, `ort` and `video_encoder` compiled |
| Runtime | tester 2030 step 4 | healthy, restarts 0, clean logs, `build:` 0 |
| arm64 guard | coordinator addendum | arm64 exit 1 with message; amd64 exit 0 |
| Review cycle 2 | reviewer 2255 | 9/10, 0 critical, 0 new warnings |
| ARM64 real build, performance | none | not run |

## Unresolved questions
- Should the Docker-compatible workstation overlay and SHM sizing be fixed before Phase 04 runtime work?
- Keep `860b90d` on this branch?
