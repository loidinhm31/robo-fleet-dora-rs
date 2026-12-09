# Phase 06: Docs & Runtime Acceptance Verification (F5 + F4 Docs + Live Gate)

## Context Links

- Overview: [plan.md](./plan.md)
- Brainstorm report: `plans/reports/brainstorm-261207-2334-deep-sleep-power-mode.md` (§12.1, §12.2, §15, §20)
- Source evidence:
  - `CLAUDE.md` (lines 100–114 Monitoring & Debugging; lines 154–163 Command Priority System showing stale `Emergency (0)`)
  - `robo_rover_lib/src/types/arm_types.rs` (lines 44–50: `Low = 1`, `Normal = 2`, `High = 3`, `Emergency = 4`)
  - Checked for priority drift and found clean: `ARCHITECTURE.md` (only lists `priority=low|normal|high|emergency` at line 696), `docs/codebase-summary.md` (no priority table). `docs/deployment-guide.md` does not exist in this repo.

## Overview

- **Priority**: P1 (Closes documentation drift F5, documents F4 pruning tool, and executes approval-gated build/test/runtime acceptance for all 6 fixes)
- **Status**: In progress — 2026-12-09
- **Effort**: 1.5h (`docs-priority-and-log-pruning`: 0.25h, `runtime-acceptance-verification`: 1.25h)
- **Goal**: Fix `CLAUDE.md` priority drift + add `prune-dora-logs` docs under Monitoring & Debugging (single `CLAUDE.md` writer), then run approval-gated static checks and all 4 live workstation runtime checks.

## Completion notes

- `docs-priority-and-log-pruning`: Done. `runtime-acceptance-verification`: not run; phase remains In progress.

## Key Insights

- `CLAUDE.md:154–162` currently lists `Emergency (0)` while `robo_rover_lib/src/types/arm_types.rs:44–50` defines `Low = 1`, `Normal = 2`, `High = 3`, `Emergency = 4` (with higher numeric value winning).
- Only `CLAUDE.md` carries this drift; `docs/deployment-guide.md` does not exist, so no speculative new doc file is created (YAGNI).
- All build, test, and live runtime checks MUST wait for explicit user approval before execution because the workstation may be busy. Do not claim any runtime metric (e.g., wakeups/s) until measured.

## Requirements

- **`docs-priority-and-log-pruning`** (single writer of `CLAUDE.md`):
  - Update `CLAUDE.md:154–163` (`### Command Priority System`) to match code and Phase 01 behavior:
    - `Low` (1): Voice commands (`command_parser`)
    - `Normal` (2): Manual web UI commands (including UI `Stop`)
    - `High` (3): Visual servo commands (auto-expires after `SERVO_COMMAND_TIMEOUT_MS`, default `500` ms)
    - `Emergency` (4): Emergency stop (reserved highest priority)
  - Update `CLAUDE.md:100–114` (`## Monitoring & Debugging`) to document `make prune-dora-logs` (`KEEP=10`, `DRY_RUN=1`) and `./scripts/prune-dora-out.sh --keep 10 --dry-run` for pruning `rover-kiwi/out/<uuid>/` and `orchestra/out/<uuid>/` (noting `dora clean` does not delete `out/<uuid>/`).
- **`runtime-acceptance-verification`** (verification-only, `allowed_files: []`, strictly approval-gated):
  - Full static verification across all touched packages + bash test suite.
  - 4 live workstation runtime checks (never modify tracked files; delete any temporary local test YAML afterward):
    1. **Keepalive (F3)**: Start orchestra from a temporary same-directory copy `orchestra/orchestra-keepalive-test.local.yml` (so relative `../target/release/*`, `zenoh_bridge/zenoh_config.json5`, and `../models/.cache/sherpa-onnx/asr` resolve intact; delete afterward, never commit) with `recording-scheduler` removed; confirm `dora list` still shows `orchestra` `Running` after `> 180 s` and `web-bridge` log has zero `"Unhandled dora input"` warnings.
    2. **Audio error injection (F2)**: Run rover stack (or `audio-capture` with live workstation mic), revoke/unplug the mic device for an interval (e.g. `15–20 s`), then restore it; verify log lines per error episode `<= 1 + duration / 5 s`, no runaway CPU spin, and stream rebuild succeeds automatically when device returns.
    3. **Web-bridge idle wakeups (F6)**: Measure `pidstat -w -t -p <web_bridge_pid> 10 1` before (baseline commit) vs after (feature branch) with orchestra idle; record actual measured `cswch/s` and `nvcswch/s` (do not pre-claim numbers).
    4. **Log pruning (F4)**: Verify `dora list --status running -q` output on host, run `DRY_RUN=1 make prune-dora-logs KEEP=10`, inspect output, then run `make prune-dora-logs KEEP=10` and verify `<= 10` UUID directories remain in each of `rover-kiwi/out` and `orchestra/out` while any running dataflow dir is untouched.

## Architecture & Non-Goals

- **Non-goals**: Do not create `docs/deployment-guide.md`; do not edit unrelated docs, reports, `.env`, or `models/scripts/setup-models.sh`; do not commit or push without separate user instruction.

## Related Code Files

- **Modify**: `CLAUDE.md` (owned exclusively by `docs-priority-and-log-pruning`)
- **Verification-only**: `runtime-acceptance-verification` (`allowed_files: []`)

## Implementation Steps

### `docs-priority-and-log-pruning`

1. Edit `CLAUDE.md` section `## Monitoring & Debugging` (lines 100–114) to add a concise note and commands for `out/<uuid>/` log pruning:
   - Note that `dora clean` removes coordinator store records only and leaves `out/<uuid>/` run logs on disk.
   - Add `DRY_RUN=1 make prune-dora-logs KEEP=10` and `make prune-dora-logs KEEP=10` (backed by `scripts/prune-dora-out.sh`).
2. Edit `CLAUDE.md` section `### Command Priority System` (lines 154–163) to replace the drifted priority numbers (`Emergency (0)`) with:
   - **Emergency** (4): Emergency stop (reserved highest priority).
   - **High** (3): Visual servo commands — expire automatically after `SERVO_COMMAND_TIMEOUT_MS` (default `500` ms) if tracking stops emitting or crashes.
   - **Normal** (2): Manual web UI commands (including UI `Stop`).
   - **Low** (1): Voice commands (`command-parser`).
   - Higher numeric value overrides lower.
3. Re-grep `CLAUDE.md`, `ARCHITECTURE.md`, and `docs/` for `Emergency (0)` to confirm zero remaining priority drift.

### `runtime-acceptance-verification`

1. Obtain explicit user approval before running ANY build, test, or live stack command.
2. Run static / unit suite and record exact exit codes and counts:
   - `cargo test -p rover_controller`
   - `cargo test -p audio_capture`
   - `cargo test -p web_bridge`
   - `cargo clippy -p rover_controller -p audio_capture -p web_bridge --all-targets -- -D warnings`
   - `cargo fmt --all -- --check`
   - `bash -n scripts/prune-dora-out.sh scripts/tests/prune-dora-out-test.sh`
   - `bash scripts/tests/prune-dora-out-test.sh`
3. Run the 4 live runtime acceptance scenarios (after `dora down` and `DORA_ZENOH_MULTICAST=off dora up` as needed, cleaning up temporary test files and stopping temporary dataflows afterward):
   - **Keepalive (F3)**: Copy `orchestra/orchestra-dataflow.yml` to `orchestra/orchestra-keepalive-test.local.yml` (same directory so relative `../target/release/*`, `BRIDGE_ZENOH_CONFIG`, and `STT_MODEL_ROOT` resolve properly; never commit), remove `recording-scheduler` node and its edges in that temporary copy only, start with `dora start orchestra/orchestra-keepalive-test.local.yml --name orchestra --detach`, wait `> 180 s`, verify `dora list` shows `Running`, verify zero `"Unhandled dora input"` in `web-bridge` log, then `dora stop --name orchestra` and `rm -f orchestra/orchestra-keepalive-test.local.yml`.
   - **Audio recovery (F2)**: Trigger mic revoke/unplug during live `audio-capture` run, observe `log_audio-capture.jsonl` error rate `<= 1 + duration/5 s` and automatic rebuild on reconnect; confirm `AudioAction::Stop` suppresses rebuilds.
   - **Web-bridge idle wakeups (F6)**: Capture `pidstat -w -t -p <web_bridge_pid> 10 1` on baseline vs updated binary at idle; report observed numbers objectively.
   - **Log pruning (F4)**: Check `dora list --status running -q`, run `DRY_RUN=1 make prune-dora-logs KEEP=10`, then `make prune-dora-logs KEEP=10`, verify `<= 10` UUID dirs remain in `rover-kiwi/out` and `orchestra/out` and running UUID dir (if any) survived.
4. Confirm `git status` shows no stray scratch files, `.env` untouched, and `models/scripts/setup-models.sh` untouched.

## Todo List

```evcrate-tasks
[
  {
    "id": "docs-priority-and-log-pruning",
    "title": "Fix CLAUDE.md command priority drift and document Dora out/ log pruning",
    "blocked_by": [
      "rover-controller-safety",
      "dora-out-log-pruning"
    ],
    "allowed_files": [
      "CLAUDE.md"
    ],
    "constraints": [
      "Single writer of CLAUDE.md in this plan.",
      "Do not create docs/deployment-guide.md or edit reports/other plans.",
      "Document CommandPriority numeric values and SERVO_COMMAND_TIMEOUT_MS accurately."
    ],
    "acceptance": [
      "CLAUDE.md lists Low (1), Normal (2), High (3), Emergency (4) matching robo_rover_lib/src/types/arm_types.rs and notes SERVO_COMMAND_TIMEOUT_MS (default 500 ms) stale-servo expiry.",
      "CLAUDE.md Monitoring & Debugging documents make prune-dora-logs (KEEP, DRY_RUN) and scripts/prune-dora-out.sh.",
      "No remaining Emergency (0) priority drift in CLAUDE.md, ARCHITECTURE.md, or docs/."
    ],
    "verification": [
      "Inspect git diff CLAUDE.md and confirm exact alignment with arm_types.rs, rover_controller, and Makefile.",
      "Run grep -rn 'Emergency (0)' CLAUDE.md ARCHITECTURE.md docs/ and verify zero matches."
    ]
  },
  {
    "id": "runtime-acceptance-verification",
    "title": "Run approval-gated unit, clippy, fmt, and live runtime acceptance checks for all six fixes",
    "blocked_by": [
      "rover-controller-safety",
      "audio-capture-recovery",
      "orchestra-keepalive-timer",
      "dora-out-log-pruning",
      "web-bridge-event-loop-recv-async",
      "docs-priority-and-log-pruning"
    ],
    "allowed_files": [],
    "constraints": [
      "Strictly approval-gated: obtain explicit user approval before running cargo, dora, make, pidstat, or live hardware tests.",
      "Verification-only: do not modify tracked files; use orchestra/orchestra-keepalive-test.local.yml for the F3 keepalive test (same directory so relative paths resolve) and delete it immediately after the test without committing.",
      "Do not read or print .env files; do not fabricate or claim unmeasured runtime numbers."
    ],
    "acceptance": [
      "All cargo test (including rover_controller stale-servo timeout boundary and manual drive/Stop recovery tests), cargo clippy -D warnings, cargo fmt --check, and bash self-test commands exit 0.",
      "Orchestra survives >180s without recording-scheduler and logs zero Unhandled dora input warnings.",
      "Audio error injection stays within <=1 + duration/5s log lines per episode and rebuilds stream when mic returns.",
      "Before/after pidstat -w -t measurements recorded for idle web-bridge confirming wakeup reduction.",
      "make prune-dora-logs dry-run and real run preserve running UUIDs and leave <=10 UUID run dirs per out/."
    ],
    "verification": [
      "Approval-gated: cargo test -p rover_controller && cargo test -p audio_capture && cargo test -p web_bridge",
      "Approval-gated: cargo clippy -p rover_controller -p audio_capture -p web_bridge --all-targets -- -D warnings && cargo fmt --all -- --check",
      "Approval-gated: bash scripts/tests/prune-dora-out-test.sh",
      "Approval-gated: live checks for F3 (>180s orchestra without scheduler), F2 (mic error injection + rebuild), F6 (pidstat -w -t -p <pid> 10 1 before vs after), F4 (DRY_RUN=1 make prune-dora-logs KEEP=10 then real run)."
    ]
  }
]
```

- [x] <!-- evcrate-task:docs-priority-and-log-pruning --> Fix CLAUDE.md command priority drift and document Dora out/ log pruning
- [ ] <!-- evcrate-task:runtime-acceptance-verification --> Run approval-gated unit, clippy, fmt, and live runtime acceptance checks for all six fixes

## Success Criteria

- Documentation matches implemented code and operational workflow.
- All static checks and all 4 live runtime acceptance gates pass with recorded evidence, unlocking the downstream Rev 9 standby `power-service` implementation plan.

## Risk Assessment & Security Considerations

- **Workstation load**: Live checks start Dora dataflows and touch the workstation microphone; explicit user approval is mandatory before running them.
- **No secrets**: Never print environment dumps or `.env` contents when capturing test evidence.
- **Rollback**: Docs commit reverts cleanly via `git revert`; verification task writes no tracked files.

## Next Steps

- Once all 6 phases complete and verify, proceed to authoring/implementing the Rev 9 standby `power-service` plan (`plans/reports/brainstorm-261207-2334-deep-sleep-power-mode.md` §20).
