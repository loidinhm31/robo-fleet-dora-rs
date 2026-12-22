# Merge Risk Assessment: Standby Power Service — Phase 05

- **Date:** 2026-12-10 (`261210`)
- **Mode:** `--assess-only`
- **Plan context:** `plans/261209-0327-standby-power-service/phase-05-docker-native-wrapper-and-spike.md` + Owner Decisions #1–#3 (261210)
- **Diff scope:**
  - Branch: `standby-phase05-docker` (`fb0f9b8b15fd8365fcaf06fc4cf063e70c360aca`), clean working tree
  - Default remote base (`origin/HEAD` -> `origin/main`): `c6948ffb32e791fdfb0c60eab26aff12f1d01b7a` (includes Phases 01–04 already landed on `feat/standby-power-service`)
  - Target integration base (`feat/standby-power-service`): `434b48427123a43a43cb09063a61ce60ef94060b`
  - Phase 05 delta (`434b484..fb0f9b8`): 9 files changed, +121 / -30 lines (strictly within Phase 05 `allowed_files`)

## Visual Summary

```mermaid
flowchart LR
    subgraph Images["Docker Images (+power_service, +curl, +prune-dora-out.sh)"]
        DO["Dockerfile.orchestra<br/>/var/lib/robo-fleet (dora:dora)<br/>EXPOSE 3030 7447 7449"]
        DR["Dockerfile.rover-kiwi<br/>/var/lib/robo-fleet<br/>dummy cache stubs"]
    end

    subgraph Runtime["Workstation Compose (network_mode: host, init: true)"]
        EO["entrypoint-orchestra.sh<br/>rm $required_files + trap - EXIT<br/>exec /app/bin/power_service"]
        ER["entrypoint-rover.sh<br/>exec /app/bin/power_service"]
        PO["robo-orchestra<br/>:6013 dora | :3031 /health<br/>POWER_MANAGED_ROVERS=rover-kiwi<br/>POWER_ZENOH_LISTEN=127.0.0.1:7449"]
        PR["robo-rover-kiwi<br/>:6014 dora | :3032 /health<br/>POWER_ZENOH_CONNECT=127.0.0.1:7449"]
        EO --> PO
        ER --> PR
        PO <-->|"Zenoh 127.0.0.1:7449 (F4)"| PR
    end

    subgraph Native["Makefile Native Helpers (shared :6013)"]
        MO["run-power-orchestra<br/>POWER_MANAGE_DAEMON=true"]
        MR["run-power-rover<br/>POWER_MANAGE_DAEMON=false"]
    end

    DO --> EO
    DR --> ER
```

```text
434b484..fb0f9b8 (9 allowed files, +121/-30)
├── docker/Cargo.{orchestra,rover}.toml        # add common/power_service workspace member
├── docker/Dockerfile.{orchestra,rover-kiwi}   # build/copy power_service, curl, prune-dora-out.sh, /var/lib/robo-fleet
├── docker/scripts/entrypoint-{orchestra,rover}.sh # export POWER_* + DORA_ZENOH_MULTICAST=off, cd /tmp, exec power_service
├── docker/docker-compose.yml                  # init: true, state volumes, :6013/:6014, POWER_MANAGED_ROVERS, /health
├── docker/docker-compose.workstation.yml      # F4 direct POWER_ZENOH_LISTEN/CONNECT=tcp/127.0.0.1:7449
└── Makefile                                   # bash validate-recording-path.sh + native run-power-{orchestra,rover}
```

## Merge Risk Card

**Merge risk: medium**

**Alignment:** good ✅
- All 9 changed files match Phase 05 `allowed_files` (`phase-05-docker-native-wrapper-and-spike.md:117-127`) with zero out-of-scope edits (`git diff --stat 434b484..fb0f9b8`).
- Owner Decision #1 (`POWER_MANAGED_ROVERS`) set in `docker/docker-compose.yml:102` and `Makefile:288`, untouched in `docker/scripts/entrypoint-orchestra.sh`; F4 direct loopback overrides present at `docker/docker-compose.workstation.yml:23,42`.
- `Makefile:263` fixes `validate-recording-path` (`docker/scripts/validate-recording-path.sh` tracked as `100644`) via `bash` without leaving `allowed_files`.

**Impact:** medium 👀
- Modifies Docker build/runtime definitions (`docker/Dockerfile.{orchestra,rover-kiwi}`), PID 1 container entrypoints (`docker/scripts/entrypoint-{orchestra,rover}.sh`), and compose orchestration (`docker/docker-compose{,.workstation}.yml`) under `network_mode: host`.
- Security and process hygiene improved (`127.0.0.1:7449` loopback bind verified via `ss`, `init: true`, distinct named state volumes `orchestra-power-state` / `rover-power-state`), but native `Makefile:283-306` targets omit `POWER_STATE_FILE` so concurrent native runs share default `./power-state.json` at repo root (`common/power_service/src/config.rs:78-82`).

**Verification:** decent 👀
- Step 3a (`evc-tester` `task_e638fd48a449`, `fb0f9b8`): 6/6 config check groups PASS (`bash -n` exit 0, `make validate-compose` exit 0, `make validate-workstation-compose` exit 0, filtered base + workstation + `--env-file` compose config, `make -n run-power-*`, entrypoint static checks).
- Step 3b (`evc-tester` `task_359c351c6d4d`, `fb0f9b8`): Dual-daemon coexistence spike PASS on `linux/amd64` workstation (sequential builds, concurrent `(healthy)` in 15s, `:3031`/`:3032` `/health` HTTP 200, `:3031/v1/power/state` `entity_id: "rover-kiwi"`, `ss` confirming `127.0.0.1:7449` + `:6013`/`:6014`, isolated `dora list`, 0 `:53291` errors, `set_standby` + `wake` stop-isolation).
- Gaps: native `make run-power-*` targets only dry-run validated (`make -n`, host-busy policy); ARM64 rover build/run not exercised (non-goal in Phase 05); `dora list` on `:6014` during Standby returned empty stdout without capturing exit code.

**Rollback cost:** low ✅
- Purely declarative Docker/entrypoint/Makefile changes across 2 commits (`253b4b8`, `fb0f9b8`); reversible via `git revert fb0f9b8 253b4b8`.
- Named volumes `orchestra-power-state` and `rover-power-state` (`docker/docker-compose.yml:223-224`) are additive and do not touch `mongodb-dev-data` or recording storage.

**Error detection:** good ✅
- Docker healthchecks probe live `power_service` HTTP endpoints (`curl -fsS http://127.0.0.1:3031/health` at `docker/docker-compose.yml:114` and `:3032/health` at `docker/docker-compose.yml:214`) while retaining orchestra's `/recordings` + ffmpeg readiness checks.
- Entrypoints run under `set -e` and fail closed on missing models/ORT/recording mounts; `entrypoint-orchestra.sh:124-125` cleans `$required_files` and clears `EXIT` trap before `exec` so `/tmp/orchestra-zenoh_config.json5` survives.

## Evidence Table

| Area | Source / Command | Result |
|---|---|---|
| Diff scope | `git diff --stat 434b484..fb0f9b8` | 9 allowed files, +121/-30 |
| Shell syntax | `bash -n docker/scripts/entrypoint-orchestra.sh docker/scripts/entrypoint-rover.sh` | exit 0 |
| Compose validation | `make validate-compose && make validate-workstation-compose` | exit 0 (after `fb0f9b8`) |
| F4 & Decision #1 config | Filtered `docker compose ... config` (with and without `.env`) | `POWER_ZENOH_LISTEN/CONNECT=tcp/127.0.0.1:7449`, `POWER_MANAGED_ROVERS=rover-kiwi` |
| Dual-daemon spike | `evc-tester` `task_359c351c6d4d` (`/tmp/claude-1000/s/243002856917/scratchpad/p05-dual-daemon-coexistence-evidence.md`) | PASS (all 3 healthy, `:3031`/`:3032` 200, `:6013`/`:6014` isolated, Standby+Wake verified) |
| Code review | `evc-code-reviewer` `task_5e762173b779` (`ctx_09ef2805f3f2`) | 8.5/10 (0 critical, 1 warning on `Makefile:283-306` `POWER_STATE_FILE`, 4 suggestions) |

## Unresolved Questions

- Fix the `Makefile:283-306` shared default `POWER_STATE_FILE` warning in Phase 05 (Makefile-only, no Docker spike re-run needed) or defer to Phase 06?
- Apply optional `docker/docker-compose.yml:114,214` (`curl --max-time 5`) or `docker/scripts/entrypoint-rover.sh:292` (`ENTITY_ID` fallback) suggestions (would modify runtime files; see spike re-run note)?
