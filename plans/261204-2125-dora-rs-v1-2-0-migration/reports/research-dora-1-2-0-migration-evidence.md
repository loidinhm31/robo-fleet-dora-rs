# Evidence: dora 0.5.0 → 1.2.0 migration (2026-12-04)

## Sources
- Upstream guide: https://github.com/dora-rs/dora/blob/main/docs/migration-from-0.x.md (fetched 2026-12-04).
- crates.io: `dora-node-api` 1.2.0, `dora-cli` 1.2.0, `dora-arrow-convert` 1.2.0 exist. `dora-node-api` 1.2.0 has `rust-version = 1.95.0`; features `default=[tracing,metrics]`, `arrow-v58`, `arrow-v59`.
- Registry source read: `dora-node-api-1.2.0/src/lib.rs`, `node/mod.rs`, `error.rs`, `dora-arrow-convert-1.2.0/src/lib.rs`, `dora-message-1.2.0/src/id.rs`.

## Facts that drive the plan
- 1.x is wire-incompatible with 0.x: postcard encoding, WebSocket control on port 6013, coordinator on loopback by default. There is no rolling upgrade, so the CLI, daemon and every node must be rebuilt together on each machine.
- `pub use arrow_v59` is behind feature `arrow-v59`. `DoraArray(ArrayRef)` has a private field and no Deref. `as_array() -> &ArrayRef`, `into_inner()` and `From<ArrayRef>` are gated on `arrow-v59`. `len()` and `is_empty()` are always available.
- `send_output(DataId, MetadataParameters, impl IntoArrow) -> NodeResult<()>`. Arrow arrays implement `IntoArrow` only for Arrow 59 with the feature on.
- `dora_node_api::dora_core::config::{DataId, NodeId, OperatorId}` is still re-exported, so the repo's `DataId` imports keep working.
- `DataId::from(String)` panics on an invalid id. All repo call sites are string literals and valid; there are no dynamic ids.
- `validate_output` drops undeclared outputs with a single `warn!("Ignoring output ...")`. 0.x behaved the same way.
- `NodeError` implements std Error, so `?` into `eyre::Result` works. An expression whose type must be `eyre::Result` (closure, `and_then` chain or tail expression) fails with E0308.

## Dependency probe (scratch crate: dora-node-api 1.2.0 + arrow-v59, zenoh 1.0)
- It resolves: arrow 59.3.3, zenoh **1.10.2** (repo lock today: 1.6.2), flume 0.11 and 0.12 side by side.
- The app's Zenoh bridges move to 1.10.2 transitively. Both machines build from one lock, so their versions match.

## Compile spike (scratch copy of tracked files, toolchain 1.97.1)
Scope: `cargo check --workspace --all-targets --keep-going`.
- The host had no ALSA or GStreamer `-dev` packages, so stub `.pc` files were used.
- The default `ort` download fails (404). `ORT_STRATEGY=system ORT_LIB_LOCATION=models/.runtime/onnxruntime-linux-x64-1.16.3` was set instead.

| Pass | Edits applied | Errors (unique sites) |
|---|---|---|
| 1 | Workspace dep bump, `dora-core` removed | 62. 25 are `dora_node_api::arrow` not found and 29 are `as_any` on `DoraArray`. `command_parser` passes Arrow 54 arrays (E0277). `data.0` is private. Arrow 53 direct deps break `arrow-arith` 53 (chrono `quarter` ambiguity), which blocks both zenoh_bridges and visual_servo. |
| 2 | `arrow`→`arrow_v59` re-export, direct `arrow` deps removed, `command_parser` aliased | Masked errors appear in 16 crates: `&*data` (E0614) in media_recorder ×7 and recording_scheduler ×4, `data.as_ref()`, `as_*_opt`, `ArrowData` type, 2× `NodeError`→`Report` (E0308). |
| 3 | `data.{as_any,as_ref,0,as_*_opt}` and `&*data` → `data.as_array()…`, `ArrowData`→`DoraArray` | 4 left: 2× E0308 (`central_speech_recognizer` decoder.rs:144, status.rs:19). 1 false positive, a helper's `data: &dyn Array` parameter in `recording_scheduler/node_loop.rs:621`, so rewrite only Event-bound `data`. 1 multi-line `data\n.as_any()` in `audio_converter/main.rs:41`. |

- Not type-checked on the host: `video_encoder` (`turbojpeg-sys` needs nasm or cmake, which the Docker builder has). Grep shows one site at `rover-kiwi/video_encoder/src/main.rs:60` (`data.as_any()`).
- **Affected source files (25):**
  - `common/web_bridge/src/{main.rs,stt_protocol.rs}`
  - `orchestra/central_speech_recognizer/src/{audio_input.rs,audio_input/tests.rs,browser_control.rs,decoder.rs,status.rs,runtime.rs}`
  - `orchestra/command_parser/src/main.rs`
  - `orchestra/media_recorder/src/main.rs`
  - `orchestra/recording_scheduler/src/node_loop.rs`
  - `orchestra/zenoh_bridge/src/main.rs`
  - `rover-kiwi/arm_controller/src/main.rs`
  - `rover-kiwi/audio_capture/src/main.rs`
  - `rover-kiwi/audio_converter/src/main.rs`
  - `rover-kiwi/audio_playback/src/{playback-result.rs,protocol.rs,runtime.rs,state.rs,tts_result.rs}`
  - `rover-kiwi/dispatcher_keyboard/src/main.rs`
  - `rover-kiwi/edge_voice/src/{protocol.rs,runtime.rs}`
  - `rover-kiwi/kornia_capture/src/main.rs`
  - `rover-kiwi/performance_monitor/src/main.rs`
  - `rover-kiwi/rover_controller/src/main.rs`
  - `rover-kiwi/sim_interface/src/main.rs`
  - `rover-kiwi/video_encoder/src/main.rs`
  - `rover-kiwi/visual_servo_controller/src/main.rs`
  - `rover-kiwi/zenoh_bridge/src/main.rs`
- Possible further files once grep's unseen re-exports are counted: `audio_converter/src/audio_frame_metadata.rs`, `video_encoder/src/frame_metadata.rs`, `zenoh_bridge/src/walkie-audio.rs` (both bridges), `common/web_bridge/src/walkie-audio*.rs`. They compiled cleanly in the spike but are allowed in the task scope as a safety margin.

## Verified no-ops
- YAML (3 dataflows) uses only `nodes/id/path/build/inputs{source,queue_size}/outputs/env`.
- No `custom:`, `_unstable_*` or `communication:` keys. Node ids are kebab-case. `dora/timer/millis/*` is unchanged.
- No `flume`, `send_typed_output`, `send_output_sample` or `integration_testing` use through dora.
- No `dora_core` use outside the `config::DataId` re-export.
- Docker entrypoints use `dora run <yml>`, which still exists in 1.x. **Corrected by red-team C1:** 1.2 `dora run` builds first, so the entrypoints must strip `build:` (D10).
- No hard-coded ports 6012/53290 and no `dora version` use. `scripts/benchmark-rover-video-pipeline.sh:52` uses `dora --version`, which is fine.

## Pre-existing, unrelated
- rustfmt: 17 diffs in the current tree under both 1.88 and 1.97 (identical), so they are not caused by the toolchain.
- Host build deps missing: `libasound2-dev`, GStreamer dev packages, nasm (for turbojpeg). The ort crate needs `ORT_STRATEGY=system` on the host.

## Infra refs to update
- `rust-toolchain.toml:2` (1.88.0)
- `.github/workflows/rust-format.yml:17,19`
- `docker/Dockerfile.orchestra:4,16`, `docker/Dockerfile.rover-kiwi:4,18`
- `docker/Cargo.orchestra.toml:20-21`, `docker/Cargo.rover.toml:31-32`
- `orchestra/pybullet_sim/pyproject.toml:5,9`
- `CLAUDE.md:98` (`dora logs <df> <node>` → `--node`)
- `ARCHITECTURE.md:250`; docs that mention `dora logs`/`dora-cli` (README, docker/README, SETUP_ENVIRONMENT, BACKLOGS)

## Corrections after red-team review
- C2: dora 1.2 nodes and the daemon open zenoh sessions configured by `ZENOH_CONFIG` (`dora-core-1.2.0/src/topics.rs:100-108`; `zenoh-1.10.2/src/api/config.rs:48`). The daemon refuses that key in a descriptor `env:`. The bridges therefore move to `BRIDGE_ZENOH_CONFIG` (D9).
- M2: a `zenoh =1.6.2` pin is impossible, because dora 1.2 requires `~1.10`.
