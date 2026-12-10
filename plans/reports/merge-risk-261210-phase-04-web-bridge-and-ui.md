# Merge Risk Assessment — Standby Power Service Phase 04 (`web_bridge` & UI)

## Diff Scope

- **Plan context**: `plans/261209-0327-standby-power-service/phase-04-web-bridge-and-ui.md`
- **Backend + contract worktree**: `/home/loidinh/orca/workspaces/robo-fleet-dora-rs/standby-phase04-web-bridge` (branch `standby-phase04-web-bridge`, clean working tree)
  - Integration base: `feat/standby-power-service` @ `40e09ac0479d46e22f5c96053cfa84869b54476b` (merge-base with `origin/main` is `c6948ffb32e791fdfb0c60eab26aff12f1d01b7a`, which also includes completed Phases 01–03 on `feat/standby-power-service`)
  - HEAD: `d16612c99e793e24c96ab71aa1b0b546e7c47626` (3 commits: `5a8a6ca`, `a4f9924`, `d16612c`; 11 files, +4178/-56)
- **External UI worktree**: `/home/loidinh/orca/workspaces/robo-control-app/standby-phase04-ui-power-controls` (branch `standby-phase04-ui-power-controls`, clean working tree)
  - Base: `main` @ `c43ab0c5ad2e5b4831a5166f2a00c593972f2d99`
  - HEAD: `e54fdda06ac0960448763aa64fc9b1e2f87c3eb2` (1 commit; 25 files, +2073/-482)
- **Mode**: `--assess-only` (no mitigations applied)

## Visual Summary

```mermaid
flowchart LR
  UI["robo-control-app (:3030 Socket.IO)\nuseStandbyPower + PowerControlPanel"]
  WB["common/web_bridge/src/main.rs\nJWT auth + rate limit + OQ1 guard"]
  PC["power_client.rs\nHTTP >=185s + SSE cache\n(C1 race / W3 / W5)"]
  CC["cycle_clip.rs + recording-socket.rs\n20s first-frame + local timer\n(C2 stop_request_id + leak)"]
  PS["power_service (127.0.0.1:3031)"]
  REC["media_recorder + scheduler\n(F1 drain / F10 feedback)"]

  UI <-->|"power_command / power_state\npower_command_result / command_rejected"| WB
  WB --> PC --> PS
  WB --> CC --> REC
  WB -->|"Wake: video_sequences + MediaDemand\n+ voice_status TTS replay (F8)"| WB
```

## Merge Risk Card

**Merge risk: high**

**Alignment:** decent 👀
- Matches Phase 04 scope & owner decisions: 185s `/v1/power/cmd` timeout (`common/web_bridge/src/power_client.rs:18`), `busy_transition` pre-stop gate (`common/web_bridge/src/power_client.rs:170-185`), Light Sleep scheduled recordings allowed (`common/web_bridge/src/main.rs:5901-5915`), OQ1 `not_selected_rover` guard (`common/web_bridge/src/main.rs:5579-5592`), `main.rs:5183` durable manual-stop sleep untouched, single `:3030` UI endpoint, and `docs/contracts/power-ui-contract.md` parity.
- Gaps from Cycle 1 review: `C1` HTTP-vs-SSE cache race can skip F8/SE8/SE10 wake resync (`power_client.rs:237-243,268-274,311-317`, `main.rs:5872-5899`), `C2` untracked `stop_request_id` breaks `Stopping+NotFound` abort (`cycle_clip.rs:357-390,775-789`), `W1` stale legacy UI E2E/fixture scripts (`robo-control-app/e2e/power-state.spec.ts:1-15`, `scripts/verify-power-fixture.mjs:1-11`), and `W2` collapses `InvalidInterval`/`InvalidEntity` to `InvalidRequest` (`main.rs:5529-5542`).

**Impact:** large ⚠️
- Modifies core Socket.IO auth/command ingress hot path `common/web_bridge/src/main.rs` (+1349/-56), runtime env config `orchestra/orchestra-dataflow.yml:395-396`, `common/web_bridge/Cargo.toml` + `Cargo.lock` (`reqwest 0.12.24` edge), and 25 UI files in `robo-control-app` incl. global rover control disabling in `RoboRoverControl.tsx`.
- `C1` can leave a woken rover without `video_sequences` reset, `MediaDemandRegistry` replay, or `TtsConfigCommand` replay; `C2` can wedge `CycleClipManager` in `Stopping` and wipe concurrent `recording.internal_results` on capacity clear (`recording-socket.rs:167-169`), risking `SetStandby` pre-stop recording drain.

**Verification:** poor ⚠️
- Unit/lint/build checks all passed via `evc-tester`: `cargo fmt --all -- --check` (exit 0), `cargo clippy -p web_bridge --all-targets -- -D warnings` (exit 0), `cargo test -p web_bridge` (147/147 passed, exit 0), `pnpm type-check` (exit 0), `pnpm lint` (exit 0), `pnpm test:run` (39 files / 239/239 passed, exit 0), `pnpm build` (exit 0).
- Required UX browser proof missing: no `/evc-cmd-test-x-ui` before/after screenshots or live browser verification for new `PowerControlPanel`, Standby control disabling, or `VoiceControls` standby state (`e2e/power-state.spec.ts` is stale and unrun); live Dora/Zenoh/`power_service` runtime integration deferred to Phase 06; `C1`/`C2` bug paths and `W6` (`voice_command_audio` handler + 100ms flush delay) lack test coverage.

**Rollback cost:** low ✅
- Two-way door across 3 clean backend commits (`5a8a6ca`, `a4f9924`, `d16612c`) and 1 UI commit (`e54fdda`); no DB migrations, no persistent storage schema changes, no `.env` edits; `git revert` in reverse commit order cleanly restores `40e09ac` / `c43ab0c`.

**Error detection:** decent 👀
- Structured reason codes on `power_command_result` and `command_rejected`, `power_state.last_error` surfacing, SSE reconnect logging, and explicit non-retryable scheduler feedback (`scheduled-recording-coordinator.rs:97-110`).
- Gaps: `C1` silently drops wake-resync transitions without logging an error; `C2` silently leaks `internal_results` and makes `Stopping+NotFound` unreachable; `W5` (`power_client.rs:388-399`) drops trailing valid SSE events in the same chunk after a malformed frame; `admit_internal` failures discarded with `let _ =` (`main.rs:5618`, `cycle_clip.rs:293,777`).

## Evidence Table

| Area | Evidence | Result |
| --- | --- | --- |
| Backend fmt | `cargo fmt --all -- --check` (`tester-backend`, `ctx_d422dc872df5` @ `d16612c`) | Exit 0 (PASS) |
| Backend clippy | `cargo clippy -p web_bridge --all-targets -- -D warnings` (`ctx_d422dc872df5`) | Exit 0 (PASS; pre-existing unused `image` manifest warning) |
| Backend tests | `cargo test -p web_bridge` (`ctx_d422dc872df5`) | Exit 0 (147 passed, 0 failed, 0 ignored) |
| UI type-check | `pnpm type-check` (`tester-ui`, `ctx_97324aa95da4` @ `e54fdda`) | Exit 0 (PASS) |
| UI lint | `pnpm lint` (`ctx_97324aa95da4`) | Exit 0 (PASS) |
| UI unit tests | `pnpm test:run` (`ctx_97324aa95da4`) | Exit 0 (39/39 files, 239/239 passed, 0 skipped) |
| UI build | `pnpm build` (`ctx_97324aa95da4`) | Exit 0 (PASS) |
| Code review (Cycle 1) | `evc-code-reviewer` (`ctx_b8fd95565ee7`, `gemini-4-neon-high`) | Score 7/10 — 2 Critical (`C1`, `C2`), 6 Warnings (`W1`–`W6`), 5 Suggestions |
| Browser/E2E UI proof | `/evc-cmd-test-x-ui` / `e2e/power-state.spec.ts` | Not run (stale legacy spec; evidence gap) |
| Runtime integration | Live Dora + Zenoh + `power_service` | Not run (deferred to Phase 06; evidence gap) |

## Unresolved Questions

1. Should `robo-control-app`'s `scripts/verify-power-fixture.mjs` be backed by a new `test-data/contracts/power-v1.json` in `robo-fleet-dora-rs` (with a Rust parity test), or retired along with `e2e/power-state.spec.ts` / `playwright.power.config.ts` in favor of Phase 06 runtime E2E?
2. Should Phase 04 proceed to a Cycle 2 fix pass for `C1` + `C2` (and `W1`–`W6`) before owner approval?
