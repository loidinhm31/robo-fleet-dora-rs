# Phase 01 Report: bump-toolchain-and-workspace-manifests

- **Plan:** `plans/261204-2125-dora-rs-v1-2-0-migration/phase-01-toolchain-and-manifests.md`
- **Task:** `bump-toolchain-and-workspace-manifests`
- **Status:** PASS
- **Toolchain:** `rustc 1.100.1 (20ddd0171 2026-11-25)` installed (`--profile minimal -c clippy -c rustfmt`)

## Files Changed

- `rust-toolchain.toml`: `channel` `1.88.0` -> `1.100.1` (kept `clippy`, `rustfmt`, `minimal`)
- `Cargo.toml`: replaced `dora-node-api = "0.5.0"` + `dora-core = "0.5.0"` with `dora-node-api = { version = "1.2.0", features = ["arrow-v59"] }`
- Removed `dora-core = { workspace = true }`:
  - `common/web_bridge/Cargo.toml`
  - `rover-kiwi/arm_controller/Cargo.toml`
  - `rover-kiwi/dispatcher_keyboard/Cargo.toml`
  - `rover-kiwi/rover_controller/Cargo.toml`
  - `rover-kiwi/sim_interface/Cargo.toml`
- Removed direct `arrow` dependency (kept `flume = "0.11"` in both `zenoh_bridge` manifests):
  - `orchestra/command_parser/Cargo.toml` (also removed orphaned `# Arrow for data handling` comment)
  - `orchestra/zenoh_bridge/Cargo.toml`
  - `rover-kiwi/visual_servo_controller/Cargo.toml`
  - `rover-kiwi/zenoh_bridge/Cargo.toml`
- `Cargo.lock`: updated via `cargo update -p dora-node-api`

## Cargo Update Command Used

`cargo update -p dora-node-api` (succeeded directly; fallback `@0.5.0` not needed).

## Verification Outputs

### `cargo metadata --format-version 1 >/dev/null`

Exit code: `0`

### `cargo tree -i dora-node-api`

```text
dora-node-api v1.2.0
├── arm_controller v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/rover-kiwi/arm_controller)
├── audio_capture v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/rover-kiwi/audio_capture)
├── audio_converter v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/rover-kiwi/audio_converter)
├── audio_playback v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/rover-kiwi/audio_playback)
├── central_speech_recognizer v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/orchestra/central_speech_recognizer)
├── command_parser v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/orchestra/command_parser)
├── dispatcher_keyboard v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/rover-kiwi/dispatcher_keyboard)
├── edge_voice v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/rover-kiwi/edge_voice)
├── kornia_capture v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/rover-kiwi/kornia_capture)
├── media_recorder v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/orchestra/media_recorder)
├── orchestra_zenoh_bridge v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/orchestra/zenoh_bridge)
├── performance_monitor v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/rover-kiwi/performance_monitor)
├── recording_scheduler v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/orchestra/recording_scheduler)
├── rover_controller v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/rover-kiwi/rover_controller)
├── rover_zenoh_bridge v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/rover-kiwi/zenoh_bridge)
├── sim_interface v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/rover-kiwi/sim_interface)
├── video_encoder v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/rover-kiwi/video_encoder)
├── visual_servo_controller v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/rover-kiwi/visual_servo_controller)
└── web_bridge v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/common/web_bridge)
```

### `cargo tree -i arrow-array`

```text
arrow-array v59.3.3
├── arrow v59.3.3
│   ├── dora-arrow-convert v1.2.0
│   │   └── dora-node-api v1.2.0
│   │       ├── arm_controller v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/rover-kiwi/arm_controller)
│   │       ├── audio_capture v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/rover-kiwi/audio_capture)
│   │       ├── audio_converter v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/rover-kiwi/audio_converter)
│   │       ├── audio_playback v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/rover-kiwi/audio_playback)
│   │       ├── central_speech_recognizer v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/orchestra/central_speech_recognizer)
│   │       ├── command_parser v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/orchestra/command_parser)
│   │       ├── dispatcher_keyboard v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/rover-kiwi/dispatcher_keyboard)
│   │       ├── edge_voice v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/rover-kiwi/edge_voice)
│   │       ├── kornia_capture v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/rover-kiwi/kornia_capture)
│   │       ├── media_recorder v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/orchestra/media_recorder)
│   │       ├── orchestra_zenoh_bridge v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/orchestra/zenoh_bridge)
│   │       ├── performance_monitor v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/rover-kiwi/performance_monitor)
│   │       ├── recording_scheduler v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/orchestra/recording_scheduler)
│   │       ├── rover_controller v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/rover-kiwi/rover_controller)
│   │       ├── rover_zenoh_bridge v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/rover-kiwi/zenoh_bridge)
│   │       ├── sim_interface v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/rover-kiwi/sim_interface)
│   │       ├── video_encoder v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/rover-kiwi/video_encoder)
│   │       ├── visual_servo_controller v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/rover-kiwi/visual_servo_controller)
│   │       └── web_bridge v0.1.0 (/home/loidinh/WS/robo-fleet-dora-rs/common/web_bridge)
│   └── dora-node-api v1.2.0 (*)
├── arrow-arith v59.3.3
│   └── arrow v59.3.3 (*)
├── arrow-cast v59.3.3
│   ├── arrow v59.3.3 (*)
│   └── arrow-json v59.3.3
│       └── dora-node-api v1.2.0 (*)
├── arrow-ipc v59.3.3
│   └── arrow v59.3.3 (*)
├── arrow-json v59.3.3 (*)
├── arrow-ord v59.3.3
│   ├── arrow v59.3.3 (*)
│   ├── arrow-cast v59.3.3 (*)
│   └── arrow-json v59.3.3 (*)
├── arrow-row v59.3.3
│   └── arrow v59.3.3 (*)
├── arrow-select v59.3.3
│   ├── arrow v59.3.3 (*)
│   ├── arrow-cast v59.3.3 (*)
│   ├── arrow-ipc v59.3.3 (*)
│   ├── arrow-json v59.3.3 (*)
│   ├── arrow-ord v59.3.3 (*)
│   └── arrow-string v59.3.3
│       └── arrow v59.3.3 (*)
└── arrow-string v59.3.3 (*)
```

### `grep -A1 '^name = "zenoh"$' Cargo.lock`

- Pre-update: `1.6.2`
- Post-update:
```text
name = "zenoh"
version = "1.10.2"
```

### `grep -rn 'dora-core\|^arrow = ' --include=Cargo.toml . | grep -v '^./docker/'`

Empty (no matches).

### `git diff --stat`

```text
 Cargo.lock                                    | 1971 +++++++++++--------------
 Cargo.toml                                    |    3 +-
 common/web_bridge/Cargo.toml                  |    1 -
 orchestra/command_parser/Cargo.toml           |    3 -
 orchestra/zenoh_bridge/Cargo.toml             |    1 -
 rover-kiwi/arm_controller/Cargo.toml          |    1 -
 rover-kiwi/dispatcher_keyboard/Cargo.toml     |    1 -
 rover-kiwi/rover_controller/Cargo.toml        |    1 -
 rover-kiwi/sim_interface/Cargo.toml           |    1 -
 rover-kiwi/visual_servo_controller/Cargo.toml |    1 -
 rover-kiwi/zenoh_bridge/Cargo.toml            |    1 -
 rust-toolchain.toml                           |    2 +-
 12 files changed, 862 insertions(+), 1125 deletions(-)
```

## Other Notable Forced Transitive Bumps

- `dora-*` internal crates: `dora-arrow-convert`, `dora-core` (transitive only), `dora-metrics`, `dora-tracing` `0.5.0 -> 1.2.0`; `dora-message` `0.8.0 -> 1.2.0`
- `arrow*` crates: `v53.4.1` and `v54.2.1/v54.3.1` removed, consolidated to single `v59.3.3`
- `zenoh*` crates (`zenoh`, `zenoh-config`, `zenoh-protocol`, `zenoh-transport`, etc.): `1.6.2 -> 1.10.2` (added `zenoh-ext`, `zenoh-shm`, `zenoh-stats` `v1.10.2`)
- `flume`: `0.10.14 -> 0.12.0` (`0.11.1` retained alongside for both `zenoh_bridge` manifests)
- `tokio`: `1.48.0 -> 1.54.1`; `futures*`: `0.3.31 -> 0.3.34`
- `chrono`: `0.4.39 -> 0.4.45`; `bytes`: `1.10.1 -> 1.12.2`; `libc`: `0.2.177 -> 0.2.191`; `uuid`: `1.18.1 -> 1.29.3`
- `opentelemetry` / `opentelemetry-otlp` / `opentelemetry_sdk`: `0.30/0.31 -> 0.32.x`; `tracing-opentelemetry`: `0.31/0.32 -> 0.33.0`
- `stabby` / `stabby-abi` / `stabby-macros`: `36.2.2 -> 72.1.16`
- `postcard`: added `v1.2.0` (new dora 1.x wire protocol); `tarpc` / `tarpc-plugins` / `shared_memory_extended` removed
- `reqwest`: added `v0.13.5` (alongside existing `0.12.24` used by `sim_interface`, per `Cargo.lock`)
- `lz4_flex`: downgraded `0.11.5 -> 0.10.0`; `twox-hash`: downgraded `2.1.2 -> 1.6.3`

## Unresolved Questions

None.
