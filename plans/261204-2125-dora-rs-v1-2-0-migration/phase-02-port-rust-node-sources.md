# Phase 02: Port Rust node sources
**Status:** DONE — 2026-12-05 15:58 (+07)

## Context
- Overview: [plan.md](plan.md). Exact error inventory from a 3-pass compile spike: [reports/research-dora-1-2-0-migration-evidence.md](reports/research-dora-1-2-0-migration-evidence.md).
- Depends on Phase 01 manifests.

## Inputs from Phase 01

- Compile checks require `ORT_STRATEGY=system ORT_LIB_LOCATION=$PWD/models/.runtime/onnxruntime-linux-x64-1.16.3`; without these, the `ort` build script fails first.
- `dora-node-api` 1.2 has no bare `arrow` re-export; use `arrow_v59`. In `command_parser`, add `use dora_node_api::arrow_v59 as arrow;`.
- Regression target: baseline **392 passed / 0 failed / 3 ignored** across **42 test binaries**.

## Key insights
- Every break is mechanical. There are no behavior changes. Four rewrite rules cover ~95% of the sites (75 sites in 25 files):
  1. **R1 import path**
     - `dora_node_api::arrow::…` → `dora_node_api::arrow_v59::…`.
     - In grouped imports `use dora_node_api::{ arrow::…, … }`, rename the `arrow::` segment to `arrow_v59::`.
     - Crates that used the external `arrow` crate (`command_parser`) add `use dora_node_api::arrow_v59 as arrow;` at the crate root and keep their `arrow::…` paths.
  2. **R2 input access**: the `data` bound from `Event::Input { data, .. }` is a `DoraArray` with no Deref.
     - `data.as_any()` → `data.as_array().as_any()`
     - `data.as_ref()` and `&*data` → `data.as_array().as_ref()` (`&dyn Array`)
     - `data.0` → `data.as_array()`
     - `data.as_binary_opt()`, `as_string_opt()`, `as_bytes_opt()` → `data.as_array().as_…_opt()`
     - Watch for multi-line chains (`data\n    .as_any()`, `audio_converter/main.rs:41`).
     - **Do not** rewrite helper parameters already typed `data: &dyn Array` (false positive: `recording_scheduler/src/node_loop.rs:621`).
  3. **R3 type rename**: `dora_node_api::ArrowData` → `dora_node_api::DoraArray` (`orchestra/zenoh_bridge/src/main.rs:177`).
  4. **R4 error type**: where an expression must be `eyre::Result` (an `and_then` chain or tail expression), wrap with `.map_err(eyre::Report::from)` or `Ok(expr?)`. Known sites: `central_speech_recognizer/src/decoder.rs:144` and `status.rs:19`. Do not change function signatures (D6).
  5. **R5 bridge zenoh config env (D9)**
     - In `orchestra/zenoh_bridge/src/main.rs:314` and `rover-kiwi/zenoh_bridge/src/main.rs:34`, change `std::env::var("ZENOH_CONFIG")` to `std::env::var("BRIDGE_ZENOH_CONFIG")`. Keep the same default paths. Do not fall back to `ZENOH_CONFIG`, because dora 1.2 and zenoh read that variable for every node's own session and for the daemon.
     - Rename the YAML env key `ZENOH_CONFIG:` to `BRIDGE_ZENOH_CONFIG:` at `orchestra/orchestra-dataflow.yml:92` and `rover-kiwi/rover-kiwi-dataflow.yml:279`. Keep the `${ORCHESTRA_ZENOH_CONFIG:-…}` and `${ROVER_ZENOH_CONFIG:-…}` values. The 1.2 daemon refuses `ZENOH_CONFIG` in a descriptor's `env:`.
     - Each bridge's source and YAML change in the same task, so the pair never drifts.
- Out of scope: the new 1.2 `Event` variants (`NodeFailed`, `InputRecovered`, `NodeRestarted`, `ParamUpdate`, `ParamDeleted`). Existing `_ =>` arms ignore them; this is a follow-up backlog item.
- `send_output(id, params, BinaryArray/StringArray/Float32Array)` keeps working unchanged once Arrow comes from `arrow_v59`. Do not convert to `Vec<u8>`; that is out of scope.
- `MetadataParameters`, `Parameter`, `Event::{Input,InputClosed,Stop}`, `DataId` via `dora_node_api::dora_core::config` and `init_from_env()` are all unchanged.

## Requirements
- `cargo check --workspace --all-targets` and `cargo test --workspace` pass on toolchain 1.100.1, with no exclusions.
- Zero semantic change apart from R5, which renames one env var. Message bytes on every output are identical, since the `BinaryArray` and JSON payloads are untouched.

## Architecture
- No new modules or abstractions (YAGNI). Edits stay inside existing node source files.
- The four port tasks own disjoint crate directories, so they can run in parallel. The Cargo.lock and manifests from Phase 01 are read-only here.
- Per-crate checks: `cargo check -p <pkg> --all-targets`. Host prerequisites for a full check are `libasound2-dev`, the GStreamer dev packages and `nasm`, plus `ORT_STRATEGY=system ORT_LIB_LOCATION=$PWD/models/.runtime/onnxruntime-linux-x64-1.16.3` for the vision crates. All are installed (precondition), so nothing is excluded.

## Task: port-common-web-bridge
Files: `common/web_bridge/src/main.rs` (import at line 2 plus ~24 `data.as_any()` sites in the event loop, 2885–4090) and `stt_protocol.rs` (import). R1 and R2.

## Task: port-orchestra-nodes
Crates and sites:
- `central_speech_recognizer`: `audio_input.rs`, `audio_input/tests.rs`, `browser_control.rs`, `decoder.rs`, `status.rs` (R1); `runtime.rs:78-84` (R2 `as_ref`); `decoder.rs:144`, `status.rs:19` (R4).
- `command_parser/src/main.rs`: R1 alias; `:639` `data.0` (R2).
- `media_recorder/src/main.rs`: R1 import; `&*data` at 48–69 (R2).
- `recording_scheduler/src/node_loop.rs`: R1; `&*data` at 169/197/228/299 (R2).
- `zenoh_bridge/src/main.rs`: R1; R3 at 177, then `data.0.as_any()` at 180 → `data.as_array().as_any()`; `as_any` at 442–500 (R2); R5 at 314.
- `orchestra/orchestra-dataflow.yml:92`: R5 key rename.

## Task: port-rover-control-nodes
Crates and sites:
- `arm_controller` (R1; R2 at 265, 323)
- `dispatcher_keyboard` (R1; R2 at 50)
- `performance_monitor` (R1)
- `rover_controller` (R1 at 1–2; R2 at 58/91/119)
- `sim_interface` (R1; R2 at 264/357)
- `visual_servo_controller` (R1 at 1–2; R2 at 345)
- `zenoh_bridge` (R1; R2 at 315/373/438/496; R5 at 34)
- `rover-kiwi/rover-kiwi-dataflow.yml:279`: R5 key rename

## Task: port-rover-media-nodes
Crates and sites:
- `audio_capture` (R1 at 8; R2 at 220 and `&*data` at 285)
- `audio_converter` (R1; multi-line R2 at 41)
- `audio_playback` (R1 in `playback-result.rs`, `protocol.rs`, `runtime.rs`, `state.rs`, `tts_result.rs` including `:21`; R2 `as_ref` at `runtime.rs:123,155`)
- `edge_voice` (R1 in `protocol.rs`, `runtime.rs`; R2 at `runtime.rs:59`)
- `kornia_capture` (R1; R2 at 305/336/373)
- `video_encoder` (R2 at 60; not host-checked in the spike; now checked on the host, which has nasm)

## Task: workspace-compile-gate
This is the sequential integration owner. After all four port tasks have finished:
- Run the full workspace check, tests and clippy. No `--exclude`; compare test counts with `reports/baseline-0-5/tests.txt`.
- Compare the test counts with `reports/baseline-0-5/tests.txt`.
- Grep for leftovers: `rg -n 'dora_node_api::arrow::|ArrowData|data\.0\b' --type rust` returns nothing.

Any fix needed here goes back to the owning port task; this task writes nothing.

```evcrate-tasks
[
  {
    "id": "port-common-web-bridge",
    "title": "Port common/web_bridge to dora-node-api 1.2 (arrow_v59 imports, DoraArray input access)",
    "blocked_by": [
      "bump-toolchain-and-workspace-manifests"
    ],
    "allowed_files": [
      "common/web_bridge/src"
    ],
    "constraints": [
      "Apply only rules R1-R4 from this phase; no behavior, payload or signature changes.",
      "Do not edit manifests or Cargo.lock."
    ],
    "acceptance": [
      "`cargo check -p web_bridge --all-targets` succeeds.",
      "`cargo test -p web_bridge` passes with the same `test result` counts as reports/baseline-0-5/tests.txt."
    ],
    "verification": [
      "Run `cargo check -p web_bridge --all-targets` and `cargo test -p web_bridge`; record exit codes and test counts."
    ]
  },
  {
    "id": "port-orchestra-nodes",
    "title": "Port orchestra node crates to dora-node-api 1.2",
    "blocked_by": [
      "bump-toolchain-and-workspace-manifests"
    ],
    "allowed_files": [
      "orchestra/central_speech_recognizer/src",
      "orchestra/command_parser/src",
      "orchestra/media_recorder/src",
      "orchestra/recording_scheduler/src",
      "orchestra/zenoh_bridge/src",
      "orchestra/orchestra-dataflow.yml"
    ],
    "constraints": [
      "Apply only rules R1-R4; keep eyre::Result signatures (D6).",
      "Do not rewrite helper params already typed `&dyn Array`.",
      "Do not edit manifests or Cargo.lock.",
      "R5: bridge reads BRIDGE_ZENOH_CONFIG only (no ZENOH_CONFIG fallback); in orchestra-dataflow.yml change only the bridge env key name."
    ],
    "acceptance": [
      "`cargo check --all-targets` succeeds for central_speech_recognizer, command_parser, media_recorder, recording_scheduler, orchestra_zenoh_bridge.",
      "Their unit tests pass with counts matching reports/baseline-0-5/tests.txt.",
      "`rg -n 'ZENOH_CONFIG' orchestra/zenoh_bridge/src orchestra/orchestra-dataflow.yml` shows only BRIDGE_ZENOH_CONFIG/ORCHESTRA_ZENOH_CONFIG."
    ],
    "verification": [
      "Run `cargo check --all-targets -p central_speech_recognizer -p command_parser -p media_recorder -p recording_scheduler -p orchestra_zenoh_bridge` and `cargo test` for the same packages; record results."
    ]
  },
  {
    "id": "port-rover-control-nodes",
    "title": "Port rover control/bridge node crates to dora-node-api 1.2",
    "blocked_by": [
      "bump-toolchain-and-workspace-manifests"
    ],
    "allowed_files": [
      "rover-kiwi/arm_controller/src",
      "rover-kiwi/dispatcher_keyboard/src",
      "rover-kiwi/performance_monitor/src",
      "rover-kiwi/rover_controller/src",
      "rover-kiwi/sim_interface/src",
      "rover-kiwi/visual_servo_controller/src",
      "rover-kiwi/zenoh_bridge/src",
      "rover-kiwi/rover-kiwi-dataflow.yml"
    ],
    "constraints": [
      "Apply only rules R1-R4; no control-law, priority or payload changes.",
      "Do not edit manifests or Cargo.lock.",
      "R5: bridge reads BRIDGE_ZENOH_CONFIG only (no ZENOH_CONFIG fallback); in rover-kiwi-dataflow.yml change only the bridge env key name."
    ],
    "acceptance": [
      "`cargo check --all-targets` and `cargo test` succeed for arm_controller, dispatcher_keyboard, performance_monitor, rover_controller, sim_interface, visual_servo_controller, rover_zenoh_bridge.",
      "`rg -n 'ZENOH_CONFIG' rover-kiwi/zenoh_bridge/src rover-kiwi/rover-kiwi-dataflow.yml` shows only BRIDGE_ZENOH_CONFIG/ROVER_ZENOH_CONFIG."
    ],
    "verification": [
      "Run `cargo check --all-targets` and `cargo test` with `-p` for each listed package; record results."
    ]
  },
  {
    "id": "port-rover-media-nodes",
    "title": "Port rover audio/video/vision node crates to dora-node-api 1.2",
    "blocked_by": [
      "bump-toolchain-and-workspace-manifests"
    ],
    "allowed_files": [
      "rover-kiwi/audio_capture/src",
      "rover-kiwi/audio_converter/src",
      "rover-kiwi/audio_playback/src",
      "rover-kiwi/edge_voice/src",
      "rover-kiwi/kornia_capture/src",
      "rover-kiwi/video_encoder/src"
    ],
    "constraints": [
      "Apply only rules R1-R4; keep zero-copy access (`as_array()` borrows, never clones the buffer).",
      "Do not edit manifests or Cargo.lock."
    ],
    "acceptance": [
      "`cargo check --all-targets` and `cargo test` succeed for audio_capture, audio_converter, audio_playback, edge_voice, kornia_capture, and video_encoder (nasm installed on host)."
    ],
    "verification": [
      "Run `cargo check --all-targets` and `cargo test` per package with ORT_STRATEGY=system ORT_LIB_LOCATION set."
    ]
  },
  {
    "id": "workspace-compile-gate",
    "title": "Integrated workspace check, tests, clippy and leftover-API grep",
    "blocked_by": [
      "port-common-web-bridge",
      "port-orchestra-nodes",
      "port-rover-control-nodes",
      "port-rover-media-nodes"
    ],
    "allowed_files": [],
    "constraints": [
      "Verification only; route fixes back to the owning port task."
    ],
    "acceptance": [
      "`cargo check --workspace --all-targets` exit 0; exclusions recorded.",
      "`cargo test --workspace` (same exclusions) exit 0 with `test result` counts not below reports/baseline-0-5/tests.txt.",
      "`cargo clippy --workspace --all-targets` introduces no new errors.",
      "`rg -n 'dora_node_api::arrow::|ArrowData|data\\.0\\b|dora_core::(descriptor|topics|build)' --type rust` returns nothing.",
      "`rg -n '\"ZENOH_CONFIG\"' --type rust` returns nothing and `rg -n '^\\s*ZENOH_CONFIG:' orchestra rover-kiwi --glob '*.yml'` returns nothing."
    ],
    "verification": [
      "Run the commands above on toolchain 1.100.1; record exit codes, test counts vs baseline and any clippy diff."
    ]
  }
]
```

- [x] <!-- evcrate-task:port-common-web-bridge --> Port common/web_bridge
- [x] <!-- evcrate-task:port-orchestra-nodes --> Port orchestra nodes
- [x] <!-- evcrate-task:port-rover-control-nodes --> Port rover control nodes
- [x] <!-- evcrate-task:port-rover-media-nodes --> Port rover media nodes
- [x] <!-- evcrate-task:workspace-compile-gate --> Workspace compile gate

## Success criteria
- [x] Full workspace compiles and passes its tests on 1.100.1 against dora 1.2.0, and the leftover grep is clean.

## Completion
Full workspace compile, tests, clippy, and residual scans passed; test counts match baseline. Rustfmt still reports 17 pre-existing hunks outside changed lines. Review cycle 2 scored 9.5/10 with 0 critical findings and 0 warnings.
Evidence: [workspace compile gate](reports/evc-tester-261205-1510-phase-02-workspace-compile-gate.md), [fmt-fix re-verification](reports/evc-tester-261205-1535-phase-02-fmt-fix-reverification.md), [review cycle 1](reports/evc-code-reviewer-261205-1515-phase-02-review.md), [review cycle 2](reports/evc-code-reviewer-261205-1555-phase-02-review-cycle-2.md), [merge-risk assessment](../reports/merge-risk-261205-dora-rs-v1-2-0-migration-phase-02-2.md).

## Risks
- **A blind sed hits a non-dora `data` variable.**
  - Mitigation: rewrite by compiler diagnostics, not a global substitution; the false-positive site is listed above.
- **Uncommitted user edits in these files.**
  - Mitigation: the Phase 01 precondition (commit or stash and branch). Don't run concurrently with the related plans that touch web_bridge or media_recorder.
- **Arrow IPC data plane (#2366) adds receive-side cost.**
  - Measured in Phase 04, not assumed.

## Security
- N/A: no auth, secret or input-validation logic changes. Payload decoding paths keep their existing validation.

## Unresolved
- None.
