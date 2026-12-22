# Phase 06 Runtime Acceptance Report: Standby Power Service (Rev 9, Variant `a-alt`)

- **Date**: `2026-12-11` (`261211`)
- **Branch**: `standby-phase06-acceptance` (base `eb33006` -> commits `41f673b`, `8223b51`, `bf6e396`, `881cf6e`, `dfdae20`, `c278122`, `2eea6a2`)
- **Host**: Linux x86_64 workstation (`dora-cli 1.2.0`, `lsof`, `ffprobe`, `ffmpeg`, `docker`)
- **Scope**: Option B (Phase 05 infra #1–#5) + Option C1 (`web_bridge` 5 Rust items) + Option C2 (`power_service` 6 FSM/actor/Zenoh items) + SE8 live-discovered wake media-resync fix (`dfdae20`) + Cycle 2 full-workspace Rust 1.100 clippy cleanup (`2eea6a2`, 10 non-standby crates, zero behavior change) + Task 2 live native & Docker workstation acceptance suite (Scenarios 1–7)
- **Safety**: Zero `.env` reads/dumps; `models/scripts/setup-models.sh` untouched; `glean-hub-app` (`:3001`) and `glean-hub-server` (`:3000`) untouched throughout; checked-in defaults (`900 s` / `1800 s`) preserved; temporary symlinks/dirs/containers cleaned up.

## 1. Build, Test, Lint & Format Gate

| Check | Scope | Result | Notes |
|---|---|---|---|
| `cargo test --workspace` | All workspace crates | **PASS** (622 passed, 0 failed, 3 ignored) | Re-verified by `evc-tester` (`ctx_22634f605b22`) at `2eea6a2`; includes 100 `power_service` tests (88 unit, 10 integration, 2 shutdown) + 159 `web_bridge` tests (incl. new SE8 replay test) |
| `cargo clippy --workspace --all-targets -- -D warnings` | All workspace crates | **PASS** (exit 0, 0 diagnostics) | Re-verified by `evc-tester` (`ctx_22634f605b22`) at `2eea6a2` after Cycle 2 clippy cleanup across 10 untouched non-standby crates (only 2 pre-existing Cargo manifest unused-dep notes in `object_tracker` / `web_bridge`) |
| `cargo fmt --all -- --check` | Workspace | **PASS** (exit 0) | — |
| `cargo build --release --workspace` | Workspace | **PASS** (exit 0) | Release binaries built for native Task 2 suite |
| Option B infra checks | `Makefile`, `docker/*` | **PASS** | Zero CRLF in `Makefile`, `docker/Cargo.orchestra.toml`, `docker/Dockerfile.orchestra`, `docker/Dockerfile.rover-kiwi`; `bash -n docker/scripts/entrypoint-rover.sh` exit 0; `docker compose config -q` exit 0 |

## 2. Live Defect Found & Fixed During Task 2 Acceptance

- **SE8 Post-Wake Viewer Auto-Resume Race (`dfdae20`)**: During initial Scenario 2 live run, `Wake` from Standby returned `mode: "active"` in `83 ms` (before `rover_zenoh_bridge` finished booting and peering). `web_bridge::handle_power_transition` emitted `targeted_media_control` once immediately, so `gst-camera` never received `StreamControl::Start` and open viewers did not auto-resume.
- **Fix (`common/web_bridge/src/main.rs`)**: Added bounded post-wake media-demand replay (`spawn_wake_media_resync_with_delays`: `[500, 1000, 2000, 3000, 5000] ms`), stopping immediately once `video_sequences` observes the first post-wake frame or power mode leaves `Active`, plus unit test `wake_media_resync_replays_until_video_resumes`.
- **Re-test**: Open viewer automatically resumed `video_frame` delivery at `1590 ms` post-Wake without re-emitting `stream_control`.

## 3. Native Hardware & Tool Observations

- `fuser` is absent on this host; `/usr/bin/lsof` was used for `/dev/video0` and `/dev/snd/*` verification.
- ALSA playback (`aplay -l`): card 0 HDMI 0/1/2 (`HD-Audio Generic`), card 1 device 0 (`ALC245 Analog`).
- ALSA capture (`arecord -l`): card 1 device 0 (`ALC245 Analog`), card 2 device 0 (`PC-LM1E Camera` USB Audio).
- During active native runs, `audio_capture` opened `/dev/snd/pcmC1D0c` and `audio_playback` opened `/dev/snd/pcmC1D0p` + `/dev/snd/timer` + `/dev/snd/controlC1`; `kornia_capture` opened `/dev/video0`.

## 4. Scenario-by-Scenario Acceptance Evidence

### Scenario 1: Light Sleep (Native) — PASS

- **Native loopback socket check (`ss -tlnp`)**:
  - `127.0.0.1:3031` (`power_service`), `127.0.0.1:3032` (`power_service`), `127.0.0.1:7449` (`power_service`), `127.0.0.1:6013` (`dora`), `127.0.0.1:7447` (`orchestra_zenoh_bridge`), `0.0.0.0:3030` (`web_bridge`).
- **Transition latencies**: `SetLightSleep` = `103 ms` (`accepted: true`, `mode: "light_sleep"`); `Wake` = `53 ms` (`accepted: true`, `mode: "active"`).
- **Device release (`lsof`)**:
  - Before: `/dev/video0` held by `kornia_capture` (PID `1253004`); `/dev/snd/*` held by `audio_capture` (PID `1252962`, `pcmC1D0c`) and `audio_playback` (PID `1252982`, `pcmC1D0p`).
  - During Light Sleep: `lsof /dev/video0` = **empty**; `lsof /dev/snd/*` = **empty**.
  - After Wake: `/dev/video0` reopened by PID `1253004`; `/dev/snd/*` reopened by PIDs `1252962` and `1252982`.
- **RSS & PID stability (unchanged PIDs across Light Sleep -> Wake)**:

| Node | PID (Before / During / After) | RSS Before (KB) | RSS During (KB) | RSS After (KB) | Delta During |
|---|---|---|---|---|---|
| `edge_voice` | `1252998` / `1252998` / `1252998` | `230,204` | `109,916` | `235,384` | **-120,288 KB (-117.5 MiB)** |
| `kornia_capture` | `1253004` / `1253004` / `1253004` | `126,760` | `83,228` | `88,612` | **-43,532 KB (-42.5 MiB)** |
| `audio_capture` | `1252962` / `1252962` / `1252962` | `33,140` | `33,120` | `33,148` | handles released |
| `audio_playback` | `1252982` / `1252982` / `1252982` | `26,300` | `26,032` | `26,340` | handles released |

- **Dora status during Light Sleep**: `rover-kiwi` (`01a262ca-67b6-74f6-a108-43fe965b3542`) stayed `"Running"` (`nodes: 11`), CPU dropped `216.8% -> 3.5%`.
- **Command rejections during Light Sleep**:
  - `rover_command` -> `{"command":"rover_command","entity_id":"rover-kiwi","reason_code":"rover_in_light_sleep"}`
  - `tracking_command` -> `{"command":"tracking_command","entity_id":"rover-kiwi","reason_code":"rover_in_light_sleep"}`
  - `voice_command_audio` -> `{"command":"voice_command_audio","entity_id":"rover-kiwi","reason_code":"rover_in_light_sleep"}`
- **Wake resume**: `voice_status` transitioned `loading -> ready` in `~383 ms`; `video_frame` resumed immediately; all PIDs unchanged.

### Scenario 2: Standby & Instant Wake (Variant `a-alt`, F1 + F3 + F8 + OQ1 + SE8) — PASS

- **OQ1 non-selected rover**: `SetStandby` for `rover-a` returned `{"accepted":false,"reason_code":"not_selected_rover","detail":"Only the currently selected rover is supported"}`.
- **Pre-Standby state**: Custom TTS config applied (`applied_revision: 1`, `speaker_id: 2`, `speed: 1.2`, `volume: 0.7`); viewer streaming active; tracking enabled; manual recording active (`eae25f68-e21a-4830-86bd-61e3bfb57cc0`, `state: "recording"`).
- **Pre-stop concurrency guard**: Concurrent `rover_command` sent `150 ms` after `SetStandby` rejected with `{"command":"rover_command","reason_code":"busy_transition","detail":"rover power transition in progress"}`.
- **Standby completion**: `SetStandby` completed in `1191 ms` (`mode: "standby"`, `cycle_interval_s: 900`, `next_cycle_at_ms` armed).
- **Active manual recording drain**: Finalized cleanly as `state: "completed"` (`duration_ms: 2589`, `bytes_written: 129237`).
- **F3 post-600ms-settle Stop (`rover-kiwi/out/01a262d1-e216-741f-a20c-15703fc48853/log_rover-controller.jsonl`)**:
  - `01:57:46.720Z`: `Received manual rover command (priority Normal)` -> `Processing stop command` (pre-settle Stop)
  - `01:57:47.542Z` (**+822 ms**): `Received manual rover command (priority Normal)` -> `Processing stop command` (post-600ms-settle Stop)
  - `01:57:47.649Z` (**+107 ms**): `STOP EVENT RECEIVED` -> `Rover controller stopping gracefully`
- **Standby isolation**:
  - `rover-kiwi` absent from `dora list`; zero rover PIDs running.
  - `orchestra` stayed `"Running"` (`nodes: 6`); Socket.IO `:3030` disconnect count = **`0`**.
  - `central-speech-recognizer`: `stt_status` reported `state: "standby"`; RSS drop observed across runs (`340,140 -> 194,812 KB`, `-145.3 MiB` in initial run; cold Standby RSS in Scenario 5 was `38,768 KB`).
  - Clip library browsable (`recording_clip_list` returned `accepted: true` with `manual-s2/eae25f68-e21a-4830-86bd-61e3bfb57cc0.mp4`).
  - `rover_command` and `voice_command_audio` rejected with `reason_code: "rover_in_standby"`.
- **Wake & post-wake proofs**:
  - `Wake` accepted in `62 ms` (`mode: "active"`, `POWER_BOOT_MODE=awake`).
  - `stt_status` reloaded `state: "ready"` in `~525 ms`.
  - **SE8**: Open viewer auto-resumed `video_frame` in `1590 ms` with zero new `stream_control`.
  - **F8**: Custom TTS config replayed on `voice_status` (`applied_revision: 1`, `speaker_id: 2`, `speed: 1.2`, `volume: 0.7`).
  - **F1**: New manual recording (`bd914e08-6c3c-4984-94bb-d2f66422b579`) started (`accepted: true`), recorded, and completed (`duration_ms: 2036`, `bytes_written: 118581`) with zero `AlreadyRecording` wedge.

### Scenario 3: Standby Cycle Clip & Wake-During-Clip (F1 + F2 + F6) — PASS

- **Interval validation**: `SetCycleInterval(299)` rejected: `{"accepted":false,"reason_code":"invalid_interval","detail":"cycle_interval_s must be between 300 and 86400"}`.
- **Full 10 s Cycle Clip (`--env POWER_BOOT_MODE=cycle_clip`)**:
  - `edge-voice` log: `edge_voice node initialized in cycle_clip mode; TTS worker skipped`; RSS `42,048 KB` (vs `235,384 KB` awake — zero Supertonic load).
  - `audio-playback` log: `skipping audio output device open for cycle_clip boot; entering explicit silent mode boot_mode="cycle_clip"`; `lsof /dev/snd/*` showed only `audio_capture` (`pcmC1D0c`), zero playback device handles.
  - Returned automatically to `mode: "standby"` (`reason: "standby_cycle"`) in `11,545 ms`; `rover-kiwi` stopped cleanly out of `dora list`.
  - `ffprobe` on `standby-cycles/7d58516e-102c-48a0-8cce-12faab756078.mp4`: **H.264 `640x480` + AAC `16000 Hz`, duration `10.140000 s` (`10 s ± 1 s`), size `1,231,160` bytes**.
- **Mid-Clip UI Wake**:
  - Second cycle clip (`5a1a319a-6672-4a20-9a99-ee0dfbec3f26`) interrupted by UI `Wake` after ~4 s of recording -> `Wake` completed in `469 ms` (`mode: "active"`).
  - `ffprobe` on partial clip `standby-cycles/5a1a319a-6672-4a20-9a99-ee0dfbec3f26.mp4`: **H.264 `640x480` + AAC `16000 Hz`, duration `4.147000 s`, size `264,727` bytes** (valid playable MP4).
  - Rover restarted `--env POWER_BOOT_MODE=awake` (`voice_status` `ready`, `applied_revision: 1`), Orchestra STT `ready`.
  - Subsequent manual recording (`0cc4dae5-e19c-4c7e-b304-6e481a9de529`) succeeded (`completed`, `duration_ms: 2031`, `bytes_written: 121416`) — zero `AlreadyRecording` wedge (F1).

### Scenario 4: Partition Auto-Wake & Orchestra Reconciliation (F5) — PASS

- Started Rover `power_service` with one-shot `POWER_PARTITION_WAKE_SECS=30` (checked-in default `1800` untouched).
- Entered `Standby` (both persisted state files recorded `mode: "standby"`, `next_cycle_at_ms` armed; `rover-kiwi` stopped).
- Killed Orchestra `power_service`; after `38 s`:
  - Rover `/health`: `{"ok":true,"role":"rover","entity_id":"rover-kiwi","mode":"active","dataflow_running":true}`
  - Rover state file: `"mode": "active"`, `"reason": "partition_auto_wake"`, `"next_cycle_at_ms": null`.
  - `dora list`: `rover-kiwi` (`01a262d4-82b7-7f37-bf6b-831a9dca0722`) `"Running"` (`nodes: 11`).
- Restarted Orchestra `power_service` (holding persisted `Standby`):
  - Reconciled automatically from Rover's `Active` heartbeat to `"mode": "active"`, `"reason": "partition_auto_wake"`, `"next_cycle_at_ms": null`.
  - Persisted `Active` to `orchestra-power-state.json`, reloaded STT `state: "ready"`, and unblocked UI `rover_command` (`0` rejections).

### Scenario 5: Native Cold Restart During Standby (OQ2) — PASS

- Entered `Standby`, killed both `power_service` processes, and stopped `orchestra` dataflow (`dora stop --all`).
- Cold-started Orchestra and Rover `power_service` reading persisted `Standby` state files:
  - Orchestra `/health` (`:3031`): `HTTP/1.1 200 OK` `{"ok":true,"role":"orchestra","entity_id":"orchestra","mode":"standby","dataflow_running":true}`
  - Rover `/health` (`:3032`): `HTTP/1.1 200 OK` `{"ok":true,"role":"rover","entity_id":"rover-kiwi","mode":"standby","dataflow_running":false}`
  - `/v1/power/state`: `mode: "standby"`, `next_cycle_at_ms: 1796955384700` (cycle timer re-armed).
  - `dora list`: only `orchestra` `"Running"` (`nodes: 6`), Rover stayed stopped.
  - `central_speech_recognizer`: started with `POWER_BOOT_MODE=standby` in `dataflow_descriptor.env`; RSS = **`38,768 KB` (`37.9 MiB`)** vs `348,052 KB` active — zero ~200 MiB Sherpa load spike.

### Scenario 6: Docker Workstation Restart Keeps Standby (F4 + OQ2 + Phase 05 #6) — PASS

- Stopped all native Dora/`power_service` processes (verified all native ports free), then built & started workstation compose (`docker-compose.yml` + `docker-compose.workstation.yml`, profiles `mongodb`, `orchestra`, `rover-kiwi`). All 3 containers reached `healthy` in `6 s`; `glean-hub-app` and `glean-hub-server` remained untouched.
- **F4 loopback bind verification (`ss -tlnp`)**:
  - `127.0.0.1:3031` (`power_service`), `127.0.0.1:3032` (`power_service`), `127.0.0.1:7449` (`power_service`), `127.0.0.1:7448` (`orchestra_zenoh_bridge`), `127.0.0.1:6013`, `127.0.0.1:6014` — zero `0.0.0.0` exposure on power/workstation Zenoh endpoints.
- **Standby & Phase 05 Follow-Up #6**:
  - `SetStandby` via Socket.IO `:3030` accepted (`mode: "standby"`).
  - `docker exec robo-rover-kiwi env DORA_COORDINATOR_PORT=6014 dora list --format json`: **exit code `0`** (empty output, zero running rover dataflow).
- **Container restart (`docker restart robo-rover-kiwi robo-orchestra`)**:
  - Both containers returned `healthy` in `6.1 s`.
  - Orchestra `/health`: `{"ok":true,"role":"orchestra","entity_id":"orchestra","mode":"standby","dataflow_running":true}`
  - Rover `/health`: `{"ok":true,"role":"rover","entity_id":"rover-kiwi","mode":"standby","dataflow_running":false}`
  - Named volumes preserved `Standby` (`next_cycle_at_ms` preserved); `docker exec robo-rover-kiwi env DORA_COORDINATOR_PORT=6014 dora list --format json` exit `0` (empty); reconnecting Socket.IO client observed `stt_status: "standby"`.
- **UI Wake after Docker restart**:
  - `Wake` completed in `96 ms` (`mode: "active"`), `stt_status` reloaded `"ready"` (host RSS `356,000 KB`), `robo-rover-kiwi` `dora list` confirmed `rover-kiwi` `"Running"` (`nodes: 11`), authenticated Socket.IO viewer received live `video_frame`.

### Scenario 7: Log Pruning Keep 10 (Native & Docker) — PASS

- **Native**: Seeded 14 dummy UUID dirs in `orchestra/out/` (total `17`) and `rover-kiwi/out/` (total `23`). Automatic pre-start pruning before `dora start` pruned down to `10` prior + `1` newly started running dir (`11`); direct `./scripts/prune-dora-out.sh --keep 10` pruned both directories cleanly to exactly **`10`**.
- **Docker**: Seeded 13 dummy UUID dirs in `robo-rover-kiwi:/tmp/out/` (total `14`). Automatic pre-start pruning on Wake pruned down to `11` (`10` kept + `1` new running); direct `docker exec robo-rover-kiwi /app/scripts/prune-dora-out.sh --keep 10 /tmp/out` exited `0` (`kept=10 pruned=1`) leaving exactly **`10`** UUID directories.

## 5. Teardown & Clean State Verification

- Stopped and removed `robo-orchestra`, `robo-rover-kiwi`, and `robo-mongodb` via scoped `docker compose down`.
- Confirmed `glean-hub-app` (`:3001`) and `glean-hub-server` (`:3000`) remained running and untouched.
- Removed temporary `models/.cache`, `models/.runtime`, `out/`, `orchestra/out/`, `rover-kiwi/out/`, `/tmp/phase06-acceptance`, and `/home/loidinh/.tmp-phase06-acceptance-recordings`.

## Unresolved Questions

- None. All 7 workstation acceptance scenarios and Option B/C1/C2 checks passed; ARM64/Pi 5 hardware acceptance remains deferred out of scope per plan.
