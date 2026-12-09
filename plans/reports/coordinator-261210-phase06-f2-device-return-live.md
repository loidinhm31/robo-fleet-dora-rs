# Phase 06 F2 live: audio_capture returns to AUDIO_DEVICE override (coordinator, inline)

Binary: target/release/audio_capture built from `3925c7f` source. Dataflow: audio-capture only, `AUDIO_DEVICE=CARD=Camera`, `DORA_ZENOH_MULTICAST=off`. USB mic: Vimicro PC-LM1E (`hw:CARD=Camera,DEV=0`). Logs: rover-kiwi/out/01a25afc-183c-7a35-87e0-4a168eda2dc2/log_audio-capture.jsonl (kept).

## Before fix (earlier run, UUID 01a259eb-cfed-...)
Unplug -> rebuilt on fallback `lavrate` in 1.2 s, 71757 errors summarized in one line, CPU 1.1%. After replug stayed on `lavrate` forever (fault-only rebuild). Defect.

## After fix (3925c7f)
| Case | Result |
|---|---|
| Start with mic absent | WARN override unmatched, Using `lavrate` (13:26:40.58Z). Mic plugged ~4 s later; 13:27:00.72Z INFO "override device is available again; switching" (override_value, previous_device=lavrate); 13:27:00.76Z opens `hw:CARD=Camera,DEV=0`; 13:27:00.78Z "Audio stream switched to override device". |
| Hot unplug, then replug | 15:07:43.94Z WARN stream error (POLLERR); 15:07:45.07Z fallback `lavrate` rebuilt (1.1 s); 15:07:48.96Z one error summary (38472 in 5 s); 15:08:15.33Z switch-back INFO; 15:08:15.40Z "switched to override device". |
| Log volume | 8 event lines for the whole outage + return (bound 1 + duration/5). |
| Capture after switch | count 93-101 per 5 s, drops 0, errors 0. |
| CPU / threads | 1.1-1.3 % of one core, 26 threads. |

Static: cargo test -p audio_capture 28/28; clippy rover_controller+audio_capture+web_bridge+robo_rover_lib --all-targets -D warnings exit 0 (after f2a787f); fmt exit 0.

Torn down: dora stop/down, no audio_capture process, temp yml deleted.

## Not verified live / caveats
- AudioAction::Stop suppressing recheck: unit tests only.
- Replug instant not observed (only log timestamps); switch fires on the next 10 s recheck.
- `device_reason="fallback-unmatched-input"` also printed for the override device: describe_device_preference ignores the override; cosmetic, pre-existing.

## Unresolved questions
- Silent backoff when a listed override device persistently fails to open (cycle-3 warning 2): intended policy?
