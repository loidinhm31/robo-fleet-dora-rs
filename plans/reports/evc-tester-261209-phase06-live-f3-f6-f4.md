# Phase 06 live acceptance: F3, F6, F4 (dry run) — BLOCKED

Branch `feat/standby-prereq-fixes`, HEAD `9efb730`. Host: Linux, 16 cores, 2026-12-09 12:29–12:32 +07.

## Verdict

| Check | Status | Reason |
|---|---|---|
| F3 keepalive (no scheduler, >180 s Running, 0 "Unhandled dora input") | **BLOCKED / FAIL-to-start** | web-bridge exits at start, dataflow `Failed` with 0 nodes. Not measured. |
| F6 idle wakeups (baseline vs updated) | **NOT RUN** | Depends on web-bridge running. |
| F4 prune DRY RUN | **PARTIAL** | Dry run done, no deletes. Running-UUID preservation not exercised (no running dataflow). |
| Cleanup | **DONE** | See below. |

## Blocker (first error)

Run A dataflow `01a25948-9536-7619-9f1b-39b8ad6d3a64`, started 12:30:58 (`dora start ... --detach`, exit 0). Status went to `Failed`, 0 nodes.

`orchestra/out/01a25948-9536-7619-9f1b-39b8ad6d3a64/log_web-bridge.jsonl`:
```
12:30:58.940 ERROR FATAL: admin account still uses default password. Change it or set ALLOW_DEFAULT_CREDENTIALS=true
```
Source: `common/web_bridge/src/main.rs:2597,2608`. Default is `false`.

Cause: the brief sets `ALLOW_DEFAULT_CREDENTIALS=false`. The fresh test MongoDB admin still has the default password, so web-bridge exits (`dora` reports `Node web-bridge failed: exited with code 1`).

Secondary errors (after web-bridge exit): `central-speech-recognizer`, `command-parser`, `media-recorder`, `orchestra-bridge` each log `Error: internal error / failed to init event stream`. Log files in `orchestra/out/01a25948-…/`.

Not a missing-model issue. No node logged a model error.

## Decision taken (no coordinator answer)

I asked the coordinator (msg `msg_e9150cf49385`) whether to (a) set `ALLOW_DEFAULT_CREDENTIALS=true` for the test window (web-bridge then binds 0.0.0.0:3030 with the default admin password), (b) change the admin password in the test MongoDB (DB write, not approved), or (c) stop. The coordinator stopped without answering. I chose (c): both (a) and (b) fall outside the approved actions. Live runs stopped; no product code, flag or DB state was changed.

## Setup evidence

| Step | Command | Exit |
|---|---|---|
| Stale daemon | `dora down` | 1 (no coordinator running; expected) |
| Recordings dir | `mkdir -p` then `chmod 700` `/home/loidinh/.cache/robo-fleet-phase06-recordings` | 0 |
| MongoDB dry | `make -n up-mongodb` | 0 |
| MongoDB 1st try | `make up-mongodb` | 2: compose needs `HOST_RECORDING_PATH` for interpolation |
| MongoDB 2nd try | `HOST_RECORDING_PATH=<recordings dir> make up-mongodb` | 0; `127.0.0.1:27017` LISTEN within 1 s |
| dora | `dora up` | 0 (`dora-cli 1.2.0`) |

Env used for dora (`ALLOW_DEFAULT_CREDENTIALS` set to `false` per brief): `DORA_ZENOH_MULTICAST=off ALLOW_DEFAULT_CREDENTIALS=false RECORDING_ROOT=… TMPDIR=…/robo-fleet-phase06-baseline/tmp HOST_RECORDING_PATH=…`.

Port check before start: 3030 and 7447 free. 25010 is another user's dev server (ignored).

Binaries (verified): updated `target/release/web_bridge` sha256 `16fadd5a…`, built 12:05:21. Baseline `…/robo-fleet-phase06-baseline/target/release/web_bridge` sha256 `0fa6c2b0…`.

## Run A: F3 keepalive — edit (`diff -u`, 79 lines, saved at `/home/loidinh/.cache/robo-fleet-phase06-keepalive.diff`)

- Removed node `recording-scheduler` (orig lines 146–187, its `inputs`, `outputs`, `env`).
- Removed 7 web-bridge inputs sourced from `recording-scheduler/*` (orig lines 280–300).
- Kept web-bridge outputs `recording_schedule_command`, `recording_schedule_query`, `recording_scheduler_recorder_feedback`, `recording_reconciliation_snapshot`. They now have no consumer. Not checked whether dora 1.2 tolerates that; the run never got that far.

Result: `dora start` exit 0, but the run failed as above. The "Running after N s" and "Unhandled dora input" counts (F3 expected values) were not produced.

## Run B / Run C: F6 idle wakeups — NOT RUN

Both need web-bridge running with the original dataflow. Blocked by the same credential exit. No `/proc` samples taken, no before/after table. Baseline copy `orchestra-baseline-test.local.yml` was created but never started. Its `path:` was not changed (it was an untouched copy).

## F4 prune DRY RUN (read-only, no real prune)

Before dry run: `dora list --status running -q` returned nothing.
Dir counts before: `rover-kiwi/out=34`, `orchestra/out=34`.

`DRY_RUN=1 make prune-dora-logs KEEP=10` exit 0:
```
out_dir=…/rover-kiwi/out kept=10 skipped_running=0 pruned=24 dry_run=1
out_dir=…/orchestra/out kept=10 skipped_running=0 pruned=24 dry_run=1
```
- Would-delete: 24 + 24 = 48 directories (`[dry-run] prune …` lines).
- New UUID `01a25948-…` in the would-delete list: no (count 0). It is among the newest 10.
- Running UUID preserved: **not verified**. No dataflow was running, so `skipped_running=0` is vacuous.
- Dir counts after dry run: `rover-kiwi/out=34`, `orchestra/out=34`. Unchanged. Script ran with `dry_run=1` and no `rm` executed.

## Cleanup (done)

| Step | Result |
|---|---|
| `dora stop --name orchestra` | exit 1 (dataflow already `Failed`; expected) |
| `dora down` | exit 0, coordinator and daemons destroyed |
| `make down-mongodb` | exit 0; `robo-mongodb` stopped and removed (the only container touched; no `make down`, no other containers) |
| temp ymls | `orchestra/orchestra-keepalive-test.local.yml` and `…-baseline-test.local.yml` removed |
| recordings dir | had only empty `.partial/`; removed |
| `pgrep -af target/release/` (ours) | none |
| `ss -ltn` 3030/7447/27017 | none listening |
| `df -h /tmp` | `tmpfs 12G 11G 1000M 92%` (about 1 GB free, above the 500 MB floor) |
| `git status --short` | same entries as at start; no new tracked changes; `plans/reports/evc-tester-261209-phase06-live-f3-f6-f4.md` (this file) is the only addition |

New `orchestra/out` dirs created by this session: `orchestra/out/01a25948-9536-7619-9f1b-39b8ad6d3a64` (kept, not deleted, per brief).
Baseline dir `/home/loidinh/.cache/robo-fleet-phase06-baseline` untouched.

## Not verified

- F3: keepalive survival >180 s, zero "Unhandled dora input". Not run.
- F6: pidstat-equivalent /proc samples, baseline vs updated. Not run.
- F4: running-UUID preservation. Not exercised.
- Real prune: not run (not approved).
- Whether web-bridge outputs with no consumers are accepted by dora 1.2 after scheduler removal.

## Unresolved questions

1. Approve (a) `ALLOW_DEFAULT_CREDENTIALS=true` for a short local test window, or (b) an admin-password change in the test MongoDB, so F3/F6 can run? Either one needs an explicit go-ahead.
2. Should F3 and F6 be rerun in a fresh session once that is decided? The coordinator needs to re-dispatch.
