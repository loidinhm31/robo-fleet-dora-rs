# Phase 03: Orchestra Keepalive Timer (F3)

## Context Links

- Overview: [plan.md](./plan.md)
- Brainstorm report: `plans/reports/brainstorm-261207-2334-deep-sleep-power-mode.md` (§12.1, §20.2)
- Simplify review: `plans/reports/agy-review-261208-2208-standby-design-simplify.md` (§3.1)
- Source evidence:
  - `orchestra/orchestra-dataflow.yml` (lines 226–311: `- id: web-bridge` inputs)
  - `common/web_bridge/src/main.rs` (lines 3245–3255 `match id.as_str()`, lines 4571–4573 fallback `other => tracing::warn!("Unhandled dora input: '{}'", other)`)
  - `rover-kiwi/rover-kiwi-direct-dataflow.yml` (lines 7–9, 29–31, 91, 103: already has 4 timer inputs)
  - `docker/scripts/entrypoint-orchestra.sh` (lines 99–105: only rewrites `path:` and deletes `build:` lines)

## Overview

- **Priority**: P1 (Prevents Dora 1.2.0 120 s finish-straggler watchdog from killing quiet Orchestra dataflows)
- **Status**: Done — 2026-12-09
- **Effort**: 0.5h
- **Goal**: Add a `60 s` Dora timer input `power_keepalive` to `web-bridge` in `orchestra/orchestra-dataflow.yml` and handle `"power_keepalive"` explicitly in `web-bridge` without warnings.

## Completion notes

- Implemented and unit/fixture tested. Live >180 s keepalive run was deferred by the user and is NOT verified.

## Key Insights

- Dora 1.2.0 `select_finish_stragglers` (`running_dataflow.rs`) exempts an entire dataflow when any static node has a timer input (`node_never_finishes`).
- Today Orchestra has zero timer inputs and only survives past 120 s because `recording-scheduler` emits reconciliation requests every 30 s. If `recording-scheduler` crashes, is absent, or goes inert (e.g., `POWER_BOOT_MODE=cycle_clip`), Orchestra is killed at 120 s.
- `docker/scripts/entrypoint-orchestra.sh:102–104` runs only `s|path: ../target/release/|path: /app/bin/|g` and `/^[[:space:]]*build:/d`, so `power_keepalive` survives Docker startup intact.
- `rover-kiwi/rover-kiwi-direct-dataflow.yml` already has 4 timers, so it needs no YAML change.

## Requirements

- Add `power_keepalive` timer input (`dora/timer/millis/60000`, `queue_size: 1`) to `- id: web-bridge` in `orchestra/orchestra-dataflow.yml`.
- Handle `"power_keepalive"` explicitly in `common/web_bridge/src/main.rs` (`tracing::trace!` at most; never hit the `Unhandled dora input` warning arm).
- Confirm `docker/scripts/entrypoint-orchestra.sh` needs no modification.

## Architecture & Non-Goals

- 1 wake per 60 s (`~0.017 Hz`) — negligible CPU/power impact while permanently disarming the finish-straggler watchdog for all start paths (native, Docker, future `power-service`).
- **Non-goals**: Do not add `DORA_FINISH_DRAIN_GRACE_SECS=off` overrides; do not edit `rover-kiwi-direct-dataflow.yml` or `docker/scripts/entrypoint-orchestra.sh`.

## Related Code Files

- **Modify**: `orchestra/orchestra-dataflow.yml`
- **Modify**: `common/web_bridge/src/main.rs` (1st task / head of `web_bridge` serial chain; `blocked_by: []`)

## Implementation Steps

### `orchestra-keepalive-timer`

1. In `orchestra/orchestra-dataflow.yml` under `- id: web-bridge` -> `inputs:` (after `command_feedback: command-parser/feedback` at line 310), add:
   ```yaml
      # Disarms Dora 1.2 finish-straggler watchdog (120 s) when scheduler is inert/absent.
      power_keepalive:
        source: dora/timer/millis/60000
        queue_size: 1
   ```
2. In `common/web_bridge/src/main.rs` inside `match id.as_str()` right before line 4571 (`other => { tracing::warn!("Unhandled dora input: '{}'", other); }`), add:
   ```rust
                    "power_keepalive" => {
                        tracing::trace!("Received orchestra power keepalive tick");
                    }
   ```
3. Re-verify `docker/scripts/entrypoint-orchestra.sh` lines 99–105 to confirm neither `sed` pattern matches `power_keepalive`, `source:`, or `queue_size:`.

## Todo List

```evcrate-tasks
[
  {
    "id": "orchestra-keepalive-timer",
    "title": "Add 60s power_keepalive timer input to orchestra web-bridge and handle it without warning",
    "blocked_by": [],
    "allowed_files": [
      "orchestra/orchestra-dataflow.yml",
      "common/web_bridge/src/main.rs"
    ],
    "constraints": [
      "Do not modify rover-kiwi/rover-kiwi-direct-dataflow.yml or docker/scripts/entrypoint-orchestra.sh.",
      "Do not log above trace level on power_keepalive ticks.",
      "Head of common/web_bridge/src/main.rs serial chain (unblocks Phase 05 web-bridge-notify-command-queues); do not run concurrently with other web_bridge tasks.",
      "Approval-gated verification: do not run cargo or dora commands without explicit user approval."
    ],
    "acceptance": [
      "orchestra/orchestra-dataflow.yml declares power_keepalive: { source: dora/timer/millis/60000, queue_size: 1 } on web-bridge.",
      "common/web_bridge/src/main.rs matches \"power_keepalive\" explicitly and never triggers the Unhandled dora input warning.",
      "web_bridge builds and passes existing unit tests."
    ],
    "verification": [
      "Approval-gated: cargo test -p web_bridge",
      "Approval-gated: cargo fmt --all -- --check",
      "Approval-gated (Phase 06 runtime acceptance): run scratch orchestra YAML without recording-scheduler for >180s and confirm dora list still shows it running with zero Unhandled dora input warnings."
    ]
  }
]
```

- [x] <!-- evcrate-task:orchestra-keepalive-timer --> Add 60s power_keepalive timer input to orchestra web-bridge and handle it without warning

## Success Criteria

- YAML valid and preserves Docker entrypoint `sed` rewrites.
- Runtime proof (Phase 06) confirms Orchestra survives `> 180 s` without `recording-scheduler`.

## Risk Assessment & Security Considerations

- **Low risk**: Adding a 60 s no-op timer arm cannot alter command/media routing or auth paths.
- **Rollback**: Revert the single commit.

## Next Steps

- Unblocks Phase 05 (`web-bridge-notify-command-queues`).
- Runtime verification executed in Phase 06 (`runtime-acceptance-verification`).
