# Runtime cutover report — dora 1.2.0

Workstation-only validation; Linux amd64; 2026-12-06. No dataflow YAML edits. Overlay fix was merged by the coordinator before step 9; not edited here. No image push; no `--recreate-store`.

| Step | Result | Evidence |
|---|---|---|
| 1 | PASS | Initial `command -v dora` empty, `pgrep -a dora` empty, `ZENOH_CONFIG` count 0. No 0.x CLI/daemon to stop; this was the coordinator-verified starting state. |
| 2 | PASS | `cargo install dora-cli --version 1.2.0 --locked` exit 0; `dora --version` → `dora-cli 1.2.0`. |
| 3 | PASS with deviation | Exact `cargo build --release` first failed (exit 101): `ort 1.16.3` download URL for ONNX Runtime 1.16.0 returned HTTP 404. Retry with `ORT_STRATEGY=system` and local `ORT_LIB_LOCATION=models/.runtime/onnxruntime-linux-x64-1.16.3/lib` succeeded (exit 0; release profile finished). Two unused-dependency warnings: `pathfinding`, `image`. |
| 4 | PASS | `dora validate` exit 0 for orchestra, rover, rover-direct; wiring, descriptor config and type annotations OK. No YAML changes. |
| 5 | PASS (retry) | Attempt 1: Orchestra failed with missing default recording root and MongoDB. Retry: MongoDB-only Compose service healthy; `RECORDING_ROOT=/home/loidinh/robo-fleet-recordings`; Orchestra 6/6 and Rover 11/11 nodes `Running`. Used detached starts, Orchestra first then Rover ~2 s later. Dora 1.2 `dora start --help` confirms the CLI expands node-level `${VAR:-default}` references from its shell environment; exported shell variables supplied the overrides. `--env` was also passed, but cannot override node-level `env:` values. |
| 5b | PASS (focused re-check) | Attempt 1: initial run had no listener. Attempt 2 (native retry): Orchestra bridge loaded `zenoh_bridge/zenoh_config.json5`, Rover bridge loaded the scratchpad localhost copy of `rover-kiwi/zenoh_bridge/zenoh_config.json5`; `Loading Zenoh config from:` logged by both, 0 parse-error/warning matches under zenoh 1.10.2. Default run: `ss -tnp | grep ':7447'` reported 36 rows / 17 process identities; `ss -ltnp` listener was `orchestra_zenoh_bridge` PID 1364133. With the approved lever, `DORA_ZENOH_MULTICAST=off dora up`, daemon PID 1365860 had the variable and `ss -tnp` fell to 2 rows / 2 bridge PIDs only; Orchestra PID 1365891 held the local `:7447` socket and Rover PID 1366310 the peer socket. A later autonomy run repeated the 2-row/2-bridge result (Orchestra PID 1381392, Rover PID 1370929). See per-node map below. All non-bridge nodes had zero `:7447` sockets with the lever; use this daemon setting as the minimal fix; no bridge JSON5 scouting edit was needed. `ZENOH_CONFIG` remained unset. |
| 6 | PARTIAL (camera/worker proven; servo output unobserved) | Attempt 1 (earlier report): probe disconnected before Orchestra stop, so autonomy was inconclusive. Attempt 2 (native retry): `rover_command` STOP sent via Socket.IO reached Rover — `rover-controller` logged “Processing stop command” twice; video 164 / tracked detections 201. Controlled retry authenticated on `auth_token`, enabled stream and tracking, and observed 115 `video_frame` plus 149 `tracked_detections` before stopping Orchestra UUID `01a247c1-b3c7-733f-8e41-9a6df1c1d9c3`; auth errors 0. Probe stayed connected for 18 s after the stop; events afterward were 0 as web bridge ended, with 117 transport errors. Rover remained Running (11/11). In the 20 s post-stop log window, `gst-camera` had 4 `vision_worker_result` lines (metric counts 66+0+7+67=140) and 4 capture lines (151+92+99+152=494); capture/vision continued. `visual-servo-controller` had 0 telemetry/command log lines. `dora node info` showed `gst-camera/tracking_telemetry` wired to the Running servo controller (both pending_messages=0), but actual message consumption/output was not evidenced by logs. |
| 7 | PASS (retry; 0 matches on all 17 nodes) | Attempt 1: Rover 11/11 queries had 0 matches; Orchestra logs unavailable. Retry counts: Orchestra central-speech-recognizer=0, command-parser=0, media-recorder=0, orchestra-bridge=0, recording-scheduler=0, web-bridge=0 (rc 1/no matches); Rover arm-controller=0, audio-capture=0, audio-converter=0, audio-playback=0, edge-voice=0, gst-camera=0, performance-monitor=0, rover-controller=0, video-encoder=0, visual-servo-controller=0, zenoh-bridge=0. |
| 8 | PARTIAL | Attempt 1: script was non-executable; Bash retry lacked `v4l2-ctl`. Retry tracking logs: `vision_worker_result` p50 99.2 ms / p95 132.5 ms; YOLO p50 71.9 ms / p95 80.4 ms; tracker p50 1 µs / p95 3 µs. Full worker misses the <5 ms budget; no fresh TSV. Existing `reports/after-1-2/preflight.tsv` and `reports/after-1-2/video-pipeline.tsv`: camera-only ~30 fps, capture interval p50 32.9 ms / p95 33.7–33.8 ms / p99 33.8–66.1 ms; capture-stage p50 2 µs / p95 3 µs / p99 4–6 µs. |
| 9 | PASS | After coordinator approval and overlay merge, `docker compose … up -d --build` exit 0. `robo-mongodb`, `robo-orchestra`, `robo-rover-kiwi` all reported `healthy`; `docker top` showed `/app/bin/*` node processes. Orchestra ran as uid 1000 (`dora`); Rover as uid 0 (`root`). Per-container Docker log grep counts: `Ignoring output` 0; `failed to build dataflow` 0; `Address already in use` 0; Dora-error pattern 0. Compose emitted only the obsolete `version` attribute warning. Docker step was not repeated. |
| 10 | PASS (updated) | This report now includes the native retry evidence, deviations, lockstep decision and unresolved items. |

### 5b :7447 socket mapping

`ss -tnp | grep ':7447'` established-socket counts; “local” means this process’s local port is `:7447`, “peer” means its remote port is `:7447`. The separate `ss -ltnp` listener in both runs was only the Orchestra bridge.

| Dora node (PID; process) | Default run | `DORA_ZENOH_MULTICAST=off` run |
|---|---:|---:|
| orchestra / orchestra-bridge (1364133; orchestra_zenoh_bridge) | 19 (18 local, 1 peer) | 1 (local) |
| orchestra / central-speech-recognizer (1364129) | 1 (peer) | 0 |
| orchestra / command-parser (1364131) | 1 (peer) | 0 |
| orchestra / media-recorder (1364132) | 1 (peer) | 0 |
| orchestra / recording-scheduler (1364141) | 1 (peer) | 0 |
| orchestra / web-bridge (1364160) | 1 (peer) | 0 |
| rover-kiwi / zenoh-bridge (1364534; rover_zenoh_bridge) | 2 (peer) | 1 (peer) |
| rover-kiwi / arm-controller (1364373) | 1 (peer) | 0 |
| rover-kiwi / audio-capture (1364374) | 1 (peer) | 0 |
| rover-kiwi / audio-converter (1364389) | 1 (peer) | 0 |
| rover-kiwi / audio-playback (1364394) | 1 (peer) | 0 |
| rover-kiwi / edge-voice (1364466) | 1 (peer) | 0 |
| rover-kiwi / gst-camera (1364472; kornia_capture) | 1 (peer) | 0 |
| rover-kiwi / performance-monitor (1364479) | 1 (peer) | 0 |
| rover-kiwi / rover-controller (1364483) | 1 (peer) | 0 |
| rover-kiwi / video-encoder (1364511) | 1 (peer) | 0 |
| rover-kiwi / visual-servo-controller (1364523) | 1 (peer) | 0 |

With multicast enabled, all 15 non-bridge nodes held a peer socket to `:7447`; the bridges accounted for 21 additional rows, total 36. With the lever enabled, only the two bridge processes remained (2 rows); `/proc` showed the daemon and nodes had `DORA_ZENOH_MULTICAST=off` and daemon-injected localhost `DORA_ZENOH_CONNECT`/`DORA_ZENOH_LISTEN` endpoints. The final autonomy retry still had only the two bridge PIDs on `:7447`; no repo config changes were needed.


## W1, deviations and disposition

- `Cargo.lock`: `zenoh`, `zenoh-config`, `zenoh-transport` are 1.10.2. Both bridge JSON5 files omit compression settings; Zenoh 1.10.2 defaults unicast and multicast compression `enabled=false`. `ZENOH_CONFIG` remained unset; no custom `~/.dora` config existed before startup, so the daemon/node default is compression off.
- `make check-models` failed before script execution: `models/scripts/setup-models.sh: Permission denied` (exit 2; mode 666); no chmod or model installation performed.
- Native build used local ORT env after the upstream 1.16.0 download URL returned 404. Rover started with `/dev/video0` and absolute local YOLO/ReID/ORT paths. Benchmark script ran through Bash because its executable bit was also unavailable.
- Docker verification host `ss` showed web bridge listening on `0.0.0.0:3030`; container env had `ALLOW_DEFAULT_CREDENTIALS=true`. Engine.IO polling returned HTTP 200; no authentication or commands were sent. Native retry also set `ALLOW_DEFAULT_CREDENTIALS=true` for the test window. An attempted `BIND_ADDRESS=127.0.0.1` did not override the node-level YAML literal; `/proc` confirmed the native web bridge bound `0.0.0.0:3030`. Both stacks were stopped after checks.
- Initial cleanup: Docker Compose down exit 0; post-Docker `dora down` exited 1 because no coordinator was running; `pgrep -a dora` was empty. Retry cleanup: first `dora down` refused while Rover ran; `dora stop --all` and subsequent `dora down` exited 0; `pgrep -a dora` empty. MongoDB-only service stop/remove exited 0. No pnpm/dev/helper processes remained. Unrelated `glean-hub-app` and `glean-hub-server` were not touched.
- Native retry used `/dev/video0`, absolute YOLO/ReID/ORT paths, the temporary local Rover Zenoh config, and shell-exported `RECORDING_ROOT=/home/loidinh/robo-fleet-recordings`; the `dora start` CLI expanded node-level `${VAR:-default}` values from its environment. `dora start --env` was also passed but cannot override node-level `env:` values. No repo YAML, Docker, or source files changed; `ZENOH_CONFIG` remained unset.
- Cutover and rollback remain lockstep across both machines; never run 0.x and 1.x daemons concurrently. Rollback requires stopping 1.2 on both machines, reinstalling 0.5.0, and rebuilding both machines.

## Unresolved questions

1. Is Rover's configured `100.91.26.60:7447` endpoint intentional for the actual remote rig? The retry used a temporary localhost override only for this single-host check.
2. Orchestra's node-level `BIND_ADDRESS: "0.0.0.0"` defeats the attempted local bind env; what authorized config change should constrain native web bridge exposure before another default-credential window?
3. Autonomy survives Orchestra shutdown for the camera and vision worker (20 s post-stop capture count 494; worker-result count 140), but `visual-servo-controller` produced no telemetry/command log lines. The Dora node map shows the tracking-telemetry subscription, but a direct message-consumption/output assertion remains unresolved.
4. Provide `v4l2-ctl` if benchmark preflight must verify advertised 640x480@30 camera modes. Tracking-worker retry metrics were captured from Dora logs, not a new benchmark TSV.
