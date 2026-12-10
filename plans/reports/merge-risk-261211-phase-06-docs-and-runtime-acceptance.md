# Merge Risk Report: Phase 06 Task 1 (Documentation & Runbooks)

## Diff Scope

- **Mode**: Working tree (`--assess-only`)
- **Base ref**: `feat/standby-power-service` (`cb917258211e7f83999eafc8ee448838df50eac3`)
- **Merge base**: `cb917258211e7f83999eafc8ee448838df50eac3`
- **Source**: Working tree at `HEAD` (`056e3e1e62168ac925aa51937c70d3e657a131f9`), branch `standby-phase06-docs`, clean prior to report write
- **Plan**: `plans/261209-0327-standby-power-service/phase-06-docs-and-runtime-acceptance.md` (Task 1 only: `docs-power-service-and-runbooks`; Task 2 `runtime-acceptance-standby-suite` held)
- **Diff stat**: 4 files changed, 297 insertions(+), 112 deletions(-)

## Visual Summary

```text
cb91725..056e3e1 (4 docs only; 0 code/config/infra edits)
├── CLAUDE.md                      (M, 241 LOC)  Rev 9 a-alt overview, native run order, port map, POWER_* defaults, Socket.IO power_*, OQ1, single-pkg UI checkout
├── common/power_service/README.md (A, 162 LOC)  ASCII architecture, FSM table (F5/F9/Wake), env ref, CLI/Zenoh/HTTP contracts, native & Docker runbooks, OQ1, troubleshooting
├── docs/codebase-summary.md       (M, 106 LOC)  power_service, power_types.rs, ParamUpdate split, web_bridge power/cycle_clip, power-ui-contract link (<= 800 LOC)
└── docker/README.md               (M, 590 LOC)  exec /app/bin/power_service, init: true, DORA_COORDINATOR_PORT=6013/6014, F4 127.0.0.1:7449, /health, state volumes, keep-10 prune
```

```mermaid
flowchart LR
    P6["Phase 06 Task 1 Spec"] --> D1["CLAUDE.md (M)"]
    P6 --> D2["common/power_service/README.md (A)"]
    P6 --> D3["docs/codebase-summary.md (M, 106/800 LOC)"]
    P6 --> D4["docker/README.md (M)"]
    D1 & D2 & D3 & D4 --> V["evc-tester Cycle 4: PASS"]
    V --> R["evc-code-reviewer Cycle 3: 10/10"]
```

## Merge Risk Card

**Merge risk: low**

**Alignment:** good ✅
- Strictly implements Phase 06 Task 1 (`docs-power-service-and-runbooks`) and Phase 05 follow-up #5 (`POWER_STATE_FILE` override in runbooks); `git diff --name-status cb91725..056e3e1` shows only the 4 authorized files (`CLAUDE.md`, `common/power_service/README.md`, `docs/codebase-summary.md`, `docker/README.md`).
- Leaves Task 2 (`runtime-acceptance-standby-suite`) held and leaves Phase 04/05 out-of-scope follow-ups (`docker-compose.yml`, `entrypoint-rover.sh`, `Makefile`, CRLF/LF normalization) untouched per owner instructions.

**Impact:** small ✅
- Documentation-only change (`+297 / -112` across 4 Markdown files); zero Rust/TypeScript code, Dockerfiles, Compose manifests, scripts, schemas, or `.env`/secret files modified (`git status --short` clean).
- `docs/codebase-summary.md` is 106 lines (`<= 800` limit).

**Verification:** good ✅
- `evc-tester` read-only verification Cycles 3 & 4 (`ctx_1234e6d7d90d`, `ctx_5f7241813d4d`) returned `PASS` on `cb91725..056e3e1`: `wc -l docs/codebase-summary.md` = `106`, `git -c core.whitespace=cr-at-eol diff --check cb91725..HEAD` exit `0`, secret pattern scan `0` matches, trailing `0a` on `common/power_service/README.md`, and cross-checks of ports, `POWER_*` env vars, HTTP/Zenoh/Socket.IO contracts, Docker config, and `/home/loidinh/WS/glean-hub/embed-app/robo-control-app/package.json` all matched source.
- Independent `evc-code-reviewer` Cycle 3 (`ctx_5415824548cc`) returned `10/10` (0 critical, 0 warnings, 0 suggestions) after verifying Cycle 2 fixes at `docker/README.md:177-185` and `common/power_service/README.md:152,161-162`.
- Task 2 live build/runtime checks (`cargo`, `dora`, `docker`, `make`, `pnpm`) were intentionally held under the separate owner approval gate and are not claimed by Task 1.

**Rollback cost:** low ✅
- Pure Markdown commits (`784c29c`, `1218d2a`, `b5c0a30`, `056e3e1`) with no state migrations, schema changes, or runtime side effects; fully reversible via `git revert` (two-way door).

**Error detection:** N/A ✅
- Strictly static Markdown documentation (`CLAUDE.md`, `docs/codebase-summary.md`, `common/power_service/README.md`, `docker/README.md`); zero production runtime paths, executable scripts, configs, manifests, or hooks affected.

## Evidence Table

| Check | Source / Command | Result |
|---|---|---|
| Base & merge-base | `git rev-parse --verify feat/standby-power-service^{commit}` & `git merge-base` | `cb917258211e7f83999eafc8ee448838df50eac3` (exit 0) |
| File scope | `git diff --no-ext-diff --no-textconv --stat cb91725..HEAD` | 4 allowed docs only, +297 / -112 (exit 0) |
| Line counts | `wc -l CLAUDE.md docs/codebase-summary.md common/power_service/README.md docker/README.md` | 241 / 106 (`<= 800`) / 162 / 590 (exit 0) |
| Whitespace | `git -c core.whitespace=cr-at-eol diff --check cb91725..HEAD` | Clean, no output (exit 0) |
| Secret scan | `git diff cb91725..HEAD` regex scan (`evc-tester` + `evc-code-reviewer`) | 0 matches (exit 0) |
| Doc verification | `evc-tester` Cycle 4 (`task_aa8c1a8a2178` / `ctx_5f7241813d4d`) | `PASS` |
| Independent review | `evc-code-reviewer` Cycle 3 (`task_d482c89630ad` / `ctx_5415824548cc`) | `10/10` (0 critical, 0 warnings, 0 suggestions) |

## Unresolved Questions

- None for Task 1. Task 2 (`runtime-acceptance-standby-suite`) remains held pending separate owner go-ahead.
