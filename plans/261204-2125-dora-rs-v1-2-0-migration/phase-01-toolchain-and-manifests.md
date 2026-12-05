# Phase 01: Toolchain and manifests

## Context
- Overview: [plan.md](plan.md). Evidence: [reports/research-dora-1-2-0-migration-evidence.md](reports/research-dora-1-2-0-migration-evidence.md).
- Upstream guide, "Upgrade steps" 2–3 and the Rust node API section (MSRV 1.95, Arrow feature, `dora-core` unsupported).

## Key insights
- `dora-node-api` 1.2.0 sets `rust-version = 1.95.0`. The repo pins `1.88.0`, so the toolchain must move first or nothing resolves or builds.
- Two Arrow majors (53 and 54) are in the lock today. Arrow 53 no longer compiles against the newer chrono that gets pulled in (`arrow-arith` 53 `quarter` ambiguity). Removing the direct `arrow` deps is required, not cosmetic.
- After this phase the workspace **does not compile**; Phase 02 restores it. Run Phase 01 and Phase 02 on the same branch, back to back.

## Requirements
- Exactly one `dora-node-api` (1.2.0) and one Arrow major (59) in `Cargo.lock`. No direct `dora-core` dependency.
- `rust-toolchain.toml` pins 1.100.1 (current stable; validation 2026-12-05) and keeps `clippy` and `rustfmt`.
- Capture the 0.5.0 HEAD and the workspace test counts before any manifest change, so Phase 02 can prove that no tests were lost. There is no performance baseline; per validation, performance is recorded on 1.2 and not gated.

## Architecture / design
- `[workspace.dependencies]` keeps the single dora pin: `dora-node-api = { version = "1.2.0", features = ["arrow-v59"] }`. Members keep `{ workspace = true }`.
- Crates that need Arrow get it only through `dora_node_api::arrow_v59` (D1, D2).

## Task: capture-0-5-baseline
Steps (on the pre-migration commit, after the user commits the 3 pending DB-name edits):
1. Record `git rev-parse HEAD` and `dora --version` (0.5.0) in `reports/baseline-0-5/README.txt`.
2. Test baseline: `cargo test --workspace 2>&1 | grep 'test result' > reports/baseline-0-5/tests.txt`. The host has the ALSA and GStreamer dev packages (per `SETUP_ENVIRONMENT.md`) and `nasm` (precondition), plus `ORT_STRATEGY=system ORT_LIB_LOCATION=$PWD/models/.runtime/onnxruntime-linux-x64-1.16.3`. No exclusions are expected. If a crate still can't build, stop and record why; don't exclude it silently.

## Task: bump-toolchain-and-workspace-manifests
Modify:
- `rust-toolchain.toml`: `channel = "1.100.1"`.
- `Cargo.toml`: replace the two dora lines with the single `dora-node-api` line above. Delete `dora-core`.
- Delete the `dora-core = { workspace = true }` lines in `common/web_bridge`, `rover-kiwi/arm_controller`, `rover-kiwi/dispatcher_keyboard`, `rover-kiwi/rover_controller` and `rover-kiwi/sim_interface` (`Cargo.toml`).
- Delete the direct `arrow = ...` lines in `orchestra/command_parser`, `orchestra/zenoh_bridge`, `rover-kiwi/visual_servo_controller` and `rover-kiwi/zenoh_bridge` (`Cargo.toml`). Keep `flume` in both zenoh_bridges; they declare it themselves.
- `Cargo.lock`: run `rustup toolchain install 1.100.1 --profile minimal -c clippy -c rustfmt`, then `cargo update -p dora-node-api`, then `cargo metadata --format-version 1 >/dev/null`.
- Record the transitive zenoh version change (1.6.2 → ~1.10.x) in the phase report.

Non-goals: no source edits, no Docker edits, no `cargo update` of unrelated crates beyond what resolution forces.

```evcrate-tasks
[
  {
    "id": "capture-0-5-baseline",
    "title": "Capture dora 0.5.0 baseline: HEAD and workspace test counts",
    "blocked_by": [],
    "allowed_files": [
      "plans/261204-2125-dora-rs-v1-2-0-migration/reports/baseline-0-5"
    ],
    "constraints": [
      "Run on the unmodified pre-migration commit (after the user commits the pending DB-name edits); do not edit source, manifests or scripts.",
      "No video benchmark here (validation 2026-12-05: performance is recorded on 1.2 only, not gated)."
    ],
    "acceptance": [
      "reports/baseline-0-5/README.txt records the HEAD SHA and dora CLI status; user waiver dated 2026-12-05 covers the absent 0.5.0 CLI.",
      "reports/baseline-0-5/tests.txt holds the per-crate `test result` lines for the full workspace, video_encoder included (nasm installed)."
    ],
    "verification": [
      "Run steps 1-2 of this task; record the exit code of `cargo test --workspace` and the output paths."
    ]
  },
  {
    "id": "bump-toolchain-and-workspace-manifests",
    "title": "Pin Rust 1.100.1 and move workspace manifests to dora-node-api 1.2.0 with arrow-v59",
    "blocked_by": [
      "capture-0-5-baseline"
    ],
    "allowed_files": [
      "rust-toolchain.toml",
      "Cargo.toml",
      "Cargo.lock",
      "common/web_bridge/Cargo.toml",
      "rover-kiwi/arm_controller/Cargo.toml",
      "rover-kiwi/dispatcher_keyboard/Cargo.toml",
      "rover-kiwi/rover_controller/Cargo.toml",
      "rover-kiwi/sim_interface/Cargo.toml",
      "orchestra/command_parser/Cargo.toml",
      "orchestra/zenoh_bridge/Cargo.toml",
      "rover-kiwi/visual_servo_controller/Cargo.toml",
      "rover-kiwi/zenoh_bridge/Cargo.toml"
    ],
    "constraints": [
      "Only dependency/toolchain lines change; no source edits.",
      "No direct dora-core or direct arrow dependency may remain in any workspace member.",
      "Do not bump unrelated dependencies intentionally; record any forced transitive bump (e.g. zenoh)."
    ],
    "acceptance": [
      "`cargo tree -i dora-node-api` shows only 1.2.0.",
      "`cargo tree -i arrow-array` shows only 59.x.",
      "`grep -rn 'dora-core\\|^arrow = ' --include=Cargo.toml .` (excluding docker/) returns nothing.",
      "rust-toolchain.toml channel is 1.100.1."
    ],
    "verification": [
      "Run `cargo metadata --format-version 1 >/dev/null`, `cargo tree -i dora-node-api`, `cargo tree -i arrow-array`, and `grep -A1 '^name = \"zenoh\"$' Cargo.lock`; record outputs. Workspace compile is expected to fail until Phase 02."
    ]
  }
]
```

- [x] <!-- evcrate-task:capture-0-5-baseline --> Capture 0.5.0 test baseline
- [x] <!-- evcrate-task:bump-toolchain-and-workspace-manifests --> Bump toolchain and manifests

## Completion (2026-12-05)

Completed at 13:50 (Asia/Saigon).

- Baseline: `cargo test --workspace --no-fail-fast` passed (exit 0; 392 passed, 0 failed, 3 ignored across 42 test binaries) after installing ffmpeg. The first fail-fast run failed because ffmpeg was missing.
- W2 waiver: the dora 0.5.0 CLI was absent and recorded as such; the user approved this waiver on 2026-12-05, replacing the acceptance item requiring CLI version `0.5.0`.
- Dependency update: `zenoh` 1.6.2 → 1.10.2. The `lz4_flex` 0.10.0 advisory (RUSTSEC-2026-0041), pinned by `zenoh-transport` 1.10.2, is recorded for Phase 04 mitigation.
- Review: 8.5/10, 0 critical findings; user approved.

## Success criteria
- Lock resolves to 1.2.0 and Arrow 59, and the toolchain is 1.100.1. The test baseline exists.

## Risks
- **Transitive zenoh 1.6 → 1.10 bump changes the app's cross-machine bridge.**
  - dora 1.2 requires `zenoh ~1.10`, so the bridges can't be pinned back to 1.6.2 within one lock.
  - Both machines must run 1.10 together (lockstep). Phase 04 covers interop and config loading.
- **The 1.100.1 toolchain (12 releases past 1.88) could surface new compiler or clippy warnings.**
  - Warnings are not errors here (no `-D warnings` in CI; CI only runs fmt).

## Security
- No secrets touched. The supply chain stays on crates.io for the dora crates, and `--locked` is used later in Docker.

## Unresolved
- None.
