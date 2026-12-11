# Merge Risk Assessment: Standby Power Service — Phase 05 (Review Cycle 2)

- **Date:** 2026-12-10 (`261210`)
- **Mode:** `--assess-only`
- **Plan context:** `plans/261209-0327-standby-power-service/phase-05-docker-native-wrapper-and-spike.md` + Owner Decisions #1–#3 (261210) + Cycle 1 Owner Decision (261210)
- **Diff scope:**
  - Branch: `standby-phase05-docker` (`ba21c0881609afb6d4cdcac5f3c78ace82bdfbf6`)
  - Default remote base (`origin/HEAD` -> `origin/main`): `c6948ffb32e791fdfb0c60eab26aff12f1d01b7a`
  - Target integration base (`feat/standby-power-service`): `434b48427123a43a43cb09063a61ce60ef94060b`
  - Phase 05 delta (`434b484..ba21c08`): 9 files changed, +123 / -30 lines (strictly within Phase 05 `allowed_files`; Cycle 1 -> Cycle 2 delta `fb0f9b8..ba21c08`: `Makefile` +2 / -0 only)

## Visual Summary

```text
434b484..ba21c08 (9 allowed files, +123/-30)
├── docker/Cargo.{orchestra,rover}.toml             # add common/power_service member
├── docker/Dockerfile.{orchestra,rover-kiwi}        # build/copy power_service, curl, prune-dora-out.sh, /var/lib/robo-fleet
├── docker/scripts/entrypoint-{orchestra,rover}.sh  # export POWER_* + DORA_ZENOH_MULTICAST=off, cd /tmp, exec power_service
├── docker/docker-compose.yml                       # init: true, state volumes, :6013/:6014, POWER_MANAGED_ROVERS, /health
├── docker/docker-compose.workstation.yml           # F4 direct POWER_ZENOH_LISTEN/CONNECT=tcp/127.0.0.1:7449
└── Makefile                                        # bash validate-recording-path.sh + native run-power-{orchestra,rover}
                                                    # + distinct persistent XDG POWER_STATE_FILE defaults (ba21c08)
```

## Merge Risk Card

**Merge risk: medium**

**Alignment:** good ✅
- All 9 changed files match Phase 05 `allowed_files` (`phase-05-docker-native-wrapper-and-spike.md:117-127`) with zero out-of-scope edits (`git diff --stat 434b484..ba21c08`).
- Owner Decision #1 (`POWER_MANAGED_ROVERS` at `docker/docker-compose.yml:102` and `Makefile:288`, untouched in `entrypoint-orchestra.sh`), F4 (`docker/docker-compose.workstation.yml:23,42`), `Makefile:263` bash fix, and Cycle 1 owner-directed `Makefile:294,307` distinct persistent `POWER_STATE_FILE` defaults all verified.

**Impact:** medium 👀
- Modifies Docker build/runtime images (`docker/Dockerfile.{orchestra,rover-kiwi}`), PID 1 container entrypoints (`docker/scripts/entrypoint-{orchestra,rover}.sh`), and host-networked compose definitions (`docker/docker-compose{,.workstation}.yml`).
- Container loopback security (`127.0.0.1:7449`), zombie reaping (`init: true`), distinct container state volumes, and distinct native XDG state paths outside the repo (`Makefile:294,307`) are all in place; Cycle 1 native state-clobber risk is closed.

**Verification:** decent 👀
- Cycle 2 re-check (`evc-tester` `task_4fe25e312e9f`, `ba21c08`): 6/6 PASS (`bash -n`, `make validate-compose`, `make validate-workstation-compose`, filtered workstation + `.env` compose config, `make -n` + 8/8 `dash` `POWER_STATE_FILE` × `XDG_STATE_HOME` expansion cases, `git diff --stat fb0f9b8..ba21c08` strictly `Makefile` +2/-0).
- Dual-daemon coexistence spike (`evc-tester` `task_359c351c6d4d`, `fb0f9b8`, unchanged runtime files): PASS on `linux/amd64` workstation (sequential builds, all 3 healthy in 15s, `:3031`/`:3032` `/health` 200, `:3031/v1/power/state` `entity_id: "rover-kiwi"`, `ss` `127.0.0.1:7449` + `:6013`/`:6014`, isolated `dora list`, 0 `:53291` errors, `set_standby` + `wake` stop-isolation).
- Gaps: native `make run-power-*` dry-run only (host-busy policy); ARM64 non-goal not tested; Standby `:6014` `dora list` exit code not captured (tracked for Phase 06).

**Rollback cost:** low ✅
- Declarative 3-commit diff (`253b4b8`, `fb0f9b8`, `ba21c08`), two-way door reversible via `git revert ba21c08 fb0f9b8 253b4b8`.
- Additive named volumes (`orchestra-power-state`, `rover-power-state`) do not affect existing MongoDB or recording data.

**Error detection:** good ✅
- Docker healthchecks probe live `power_service` endpoints (`curl -fsS http://127.0.0.1:3031/health` at `docker/docker-compose.yml:114` and `:3032/health` at `docker/docker-compose.yml:214`) alongside preserved recording/ffmpeg readiness checks.
- Entrypoints run under `set -e` and fail closed; `entrypoint-orchestra.sh:124-125` cleans `$required_files` and clears `EXIT` trap before `exec`.

## Evidence Table

| Area | Source / Command | Result |
|---|---|---|
| Diff scope | `git diff --stat 434b484..ba21c08` (`fb0f9b8..ba21c08`) | 9 allowed files, +123/-30 (Cycle 2 delta: `Makefile` +2/-0 only) |
| Config & Makefile re-check | `evc-tester` `task_4fe25e312e9f` (`ctx_34be982e88c8`, `ba21c08`) | 6/6 PASS (incl. 8/8 `dash` `POWER_STATE_FILE` expansions) |
| Dual-daemon spike | `evc-tester` `task_359c351c6d4d` (`ctx_4f988dba673a`, `fb0f9b8`, runtime unchanged) | PASS (all probes + Standby/Wake + clean teardown) |
| Code review (Cycle 2) | `evc-code-reviewer` `task_a25505d799f2` (`ctx_efd147289469`, `ba21c08`) | 9.5/10 (0 critical, 0 warnings) |

## Unresolved Questions

None blocking Phase 05. Owner-deferred Cycle 1 suggestions (4 items), the new Cycle 2 `make help` doc suggestion (`Makefile:49-52`), and Standby `:6014` `dora list` exit-code assertion are tracked as Phase 06 follow-ups at finalization.
