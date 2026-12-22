# Merge Risk Assessment — Standby Power Service Phase 04 (Cycle 2)

## Diff Scope

- **Plan context**: `plans/261209-0327-standby-power-service/phase-04-web-bridge-and-ui.md`
- **Backend + contract worktree**: `/home/loidinh/orca/workspaces/robo-fleet-dora-rs/standby-phase04-web-bridge` (branch `standby-phase04-web-bridge`)
  - Integration base: `feat/standby-power-service` @ `40e09ac0479d46e22f5c96053cfa84869b54476b` (merge-base with `origin/main` is `c6948ffb32e791fdfb0c60eab26aff12f1d01b7a`, which includes completed Phases 01–03)
  - HEAD: `36df14b820194db15297cadbf6a8728d22db0ad7` (4 commits: `5a8a6ca`, `a4f9924`, `d16612c`, `36df14b`; 11 files, +5269/-148; working tree clean except untracked Cycle 1/2 merge-risk reports in `plans/reports/`)
- **External UI worktree**: `/home/loidinh/orca/workspaces/robo-control-app/standby-phase04-ui-power-controls` (branch `standby-phase04-ui-power-controls`, clean working tree)
  - Base: `main` @ `c43ab0c5ad2e5b4831a5166f2a00c593972f2d99`
  - HEAD: `7d7940a0cdfb227d96ce028fa4ab707131395ece` (2 commits: `e54fdda`, `7d7940a`; 29 files, +2222/-531)
- **Mode**: `--assess-only` (Cycle 2 post-fix assessment)

## Visual Summary

```mermaid
flowchart LR
  UI["robo-control-app (:3030 Socket.IO)\nuseStandbyPower (StrictMode ref) + PowerControlPanel\nRoboRoverControl (zeros velocity on disable)"]
  WB["common/web_bridge/src/main.rs\nJWT + rate-limit + typed validation (W2) + OQ1 guard"]
  PC["power_client.rs\nHTTP >=185s + atomic apply_snapshot (C1/W3) + SSE chunk recovery (W5)"]
  CC["cycle_clip.rs + recording-socket.rs\n20s first-frame + local timer + stop_request_id & release (C2)"]
  PS["power_service (127.0.0.1:3031)"]
  REC["media_recorder + scheduler\n(F1 drain / F10 non-retryable feedback)"]

  UI <-->|"power_command / power_state\npower_command_result / command_rejected"| WB
  WB --> PC --> PS
  WB --> CC --> REC
  PC -->|"deduped PowerStateTransition"| WB
```

## Merge Risk Card

**Merge risk: medium**

**Alignment:** good ✅
- All Phase 04 tasks, owner decisions (`185s` timeout, `busy_transition`, Light Sleep scheduled recordings allowed, `main.rs:5174` manual-stop retry untouched, single `:3030` endpoint, OQ1 `not_selected_rover`, OQ4 replacement incl. W1 stale file deletion), and all 9 owner-authorized Cycle 1 fixes (`C1`, `C2`, `W1`–`W6`, `S4`) verified resolved in Cycle 2 review (`9/10`, 0 critical, 0 warnings).

**Impact:** large ⚠️
- Modifies core authenticated Socket.IO ingress/gating hot path `common/web_bridge/src/main.rs` (+2007/-148), runtime env config `orchestra/orchestra-dataflow.yml:395-396`, `common/web_bridge/Cargo.toml` + `Cargo.lock` (`reqwest 0.12.24` dep edge), and 29 UI files in `robo-control-app` incl. global rover control disabling in `RoboRoverControl.tsx`.

**Verification:** poor ⚠️
- All 7 automated unit/lint/build gates passed 100% via `evc-tester`: `cargo fmt --all -- --check` (exit 0), `cargo clippy -p web_bridge --all-targets -- -D warnings` (exit 0), `cargo test -p web_bridge` (154/154 passed, exit 0), `pnpm type-check` (exit 0), `pnpm lint` (exit 0), `pnpm test:run` (39/39 files, 241/241 passed, exit 0), `pnpm build` (exit 0), covering `C1`/`C2`/`W2`–`W6`/`S4`.
- Missing required UX browser proof: no `/evc-cmd-test-x-ui` before/after screenshots or live browser test of `PowerControlPanel` / Standby control disabling / `VoiceControls` standby badge; live Dora/Zenoh/`power_service` runtime integration deferred to Phase 06.

**Rollback cost:** low ✅
- Reversible two-way door across 4 focused backend commits (`5a8a6ca`, `a4f9924`, `d16612c`, `36df14b`) and 2 UI commits (`e54fdda`, `7d7940a`); no DB/schema migrations or `.env` changes; clean `git revert`.

**Error detection:** good ✅
- Atomic `PowerClient::apply_snapshot` (`power_client.rs:155-197`) prevents silent wake-resync transition loss (`C1`) and stale-snapshot regression (`W3`); `CycleClipManager` tracks `stop_request_id` and releases `recording.internal_results` (`cycle_clip.rs:380-491,871-891`, `recording-socket.rs:148-189`) with `warn!` logging on admission failure (`cycle_clip.rs:334-336,872-874`); malformed SSE blocks recover in-chunk (`power_client.rs:403-448`); typed error reason codes (`InvalidInterval`, `InvalidEntity`, `NotSelectedRover`, `BusyTransition`) and non-retryable scheduler feedback verified.

## Evidence Table

| Area | Evidence | Result |
| --- | --- | --- |
| Backend fmt | `cargo fmt --all -- --check` (`tester-backend-c2`, `ctx_315e91223c28` @ `36df14b`) | Exit 0 (PASS) |
| Backend clippy | `cargo clippy -p web_bridge --all-targets -- -D warnings` (`ctx_315e91223c28`) | Exit 0 (PASS; pre-existing unused `image` manifest warning) |
| Backend tests | `cargo test -p web_bridge` (`ctx_315e91223c28`) | Exit 0 (154 passed, 0 failed, 0 ignored) |
| UI type-check | `pnpm type-check` (`tester-ui-c2-rerun`, `ctx_81d50bf962ba` @ `7d7940a`) | Exit 0 (PASS) |
| UI lint | `pnpm lint` (`ctx_81d50bf962ba`) | Exit 0 (PASS) |
| UI unit tests | `pnpm test:run` (`ctx_81d50bf962ba`, zero concurrent cargo load) | Exit 0 (39/39 files, 241/241 passed, 0 failed, 0 skipped) |
| UI build | `pnpm build` (`ctx_81d50bf962ba`) | Exit 0 (PASS) |
| Code review (Cycle 2) | `evc-code-reviewer` (`ctx_a2041c72ed79`, `gemini-4-neon-high`) | Score 9/10 — 0 Critical, 0 Warnings, 2 new low-priority suggestions |
| Browser/E2E UI proof | `/evc-cmd-test-x-ui` | Not run (evidence gap; Phase 06 runtime E2E) |
| Runtime integration | Live Dora + Zenoh + `power_service` | Not run (deferred to Phase 06) |

## Unresolved Questions

None.
