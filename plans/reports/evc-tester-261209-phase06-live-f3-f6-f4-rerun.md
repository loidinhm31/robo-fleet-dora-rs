# Phase 06 live acceptance rerun: F3, F6, F4 (dry run)

Branch `feat/standby-prereq-fixes`, HEAD `9efb730`. Host Linux, 16 cores, 2026-12-09, Asia/Saigon. Prior attempt: `evc-tester-261209-phase06-live-f3-f6-f4.md` (blocked by `ALLOW_DEFAULT_CREDENTIALS=false`).

## Verdict

| Check | Status | Evidence |
|---|---|---|
| F3 keepalive: `orchestra` Running at 190 s, 0 `Unhandled dora input` | **PASS (window)** | Running at 190 s, 5 nodes, 0 matches. One run, not extended past 190 s. |
| F6 idle wakeups: baseline vs updated | **Measured, single pair** | Updated ~47 cswch/s, baseline ~635 cswch/s. Gap unexplained; no order-control run. See table. |
| F4 prune DRY RUN while running | **PASS (dry run)** with caveat | Running UUID not in any prune line; dir counts unchanged. `skipped_running` branch NOT exercised (UUID inside KEEP window). |
| Real prune | **Not run** (not approved) | |
| Cleanup | **DONE** | All steps rc=0, see Cleanup. |

## Request and authority

- Approved live actions only: MongoDB test container, dora coordinator, three orchestra runs, `DRY_RUN=1` prune, cleanup.
- `ALLOW_DEFAULT_CREDENTIALS=true` exported for the window (user-approved). Web-bridge bound `0.0.0.0:3030` with default admin password, no rover connected. Window: 15:19:49 MongoDB start to 15:27:34 cleanup, about 8 min.
- Test-principles loaded: `~/.claude/skills/test/references/test-principles.md`. Procedure: brief's explicit steps (no `run`/`code-validation` pass; this is live acceptance).
- No tracked files edited. No git add/commit/checkout. No cargo builds.

## Setup

| Step | Command | Exit / result |
|---|---|---|
| Stale daemon | `dora down` | 1 (no coordinator; expected) |
| Recordings dir | `mkdir -p`, `chmod 700` `/home/loidinh/.cache/robo-fleet-phase06-recordings` | 0 (chmod mirrors prior run; brief said mkdir only) |
| MongoDB | `make up-mongodb` (env per brief) | 0 at 15:19:49; 127.0.0.1:27017 open after 1 s |
| dora | `dora up` | 0 |
| Port check before each start | `ss -ltn` for 3030/7447 | free each time |

Env in every dora shell: `DORA_ZENOH_MULTICAST=off ALLOW_DEFAULT_CREDENTIALS=true RECORDING_ROOT=… HOST_RECORDING_PATH=… TMPDIR=…/robo-fleet-phase06-baseline/tmp`. Values not printed; no `set -x`.

Dataflow confirmed the flag reaches web-bridge: start log shows `ALLOW_DEFAULT_CREDENTIALS: Bool(true)`. Prior attempt's fatal `admin account still uses default password` did not recur (Run A, B, C all reached Running).

## Run A: F3 keepalive (updated binary, scheduler removed)

Temp copy `orchestra/orchestra-keepalive-test.local.yml`. Diff: 79 lines, saved at `/home/loidinh/.cache/robo-fleet-phase06-keepalive-rerun.diff`. Same hunks as prior attempt:

```
sed -e '146,187d' -e '280,300d' orchestra-dataflow.yml > orchestra-keepalive-test.local.yml
diff -u orchestra-dataflow.yml orchestra-keepalive-test.local.yml   # exit 1 (differences)
```

- Removed `recording-scheduler` node (orig 146–187) and its 7 web-bridge inputs `recording-scheduler/*` (orig 280–300).
- Kept the 4 scheduler-only web-bridge outputs. Dora 1.2 accepted them: start rc 0, no rejection.
- Copy has 5 nodes (orig 6); `recording-scheduler/` references in copy: 0.

| Item | Value |
|---|---|
| `dora start … --name orchestra --detach` | rc 0, 15:20:07 +07 |
| UUID | `01a259e3-7222-79e2-9a2f-db9e8ba3a91c` |
| Running at 30 s / 190 s | Running, 5 nodes (`dora list`) |
| Running at 190 s (15:23:17) | `Running 5 1.5% 430 MB`; elapsed 190 s |
| `Unhandled dora input` (`dora logs --node web-bridge`) | **0** |
| `Unhandled dora input` (`orchestra/out/<uuid>/log_web-bridge.jsonl`) | **0** |
| WARN lines in web-bridge (whole run; only WARN/ERROR lines present, no ERROR) | 3: `JWT_SECRET not set — auto-generated ephemeral secret`; `Scouting delay elapsed before start conditions are met`; an `init{node_config=…}` WARN (message truncated in log) |
| Stop: `dora stop --name orchestra` | rc 0, 15:24:09; state `Finished`, 0 nodes; ports 3030/7447 closed |

Note: the 190 s wait ran as a background task (tool 120 s limit). Check time was still 190 s after start.

## F4: prune dry run while running (Run A live)

Running UUID at 15:20:33: `01a259e3-7222-79e2-9a2f-db9e8ba3a91c` (only running dataflow).

| Dir counts | rover-kiwi/out | orchestra/out |
|---|---|---|
| Before dry run | 35 | 37 |
| After dry run | 35 | 37 |

Command: `DRY_RUN=1 make prune-dora-logs KEEP=10` → rc 0. Output: `/home/loidinh/.cache/robo-fleet-phase06-prune-dryrun.txt`.

```
out_dir=…/rover-kiwi/out kept=10 skipped_running=0 pruned=24 dry_run=1
out_dir=…/orchestra/out  kept=10 skipped_running=0 pruned=25 dry_run=1
```

- Would-delete: 49 `[dry-run] prune` lines (24 + 25).
- Running UUID in any `[dry-run] prune` line: **no** (0 matches).
- Running UUID preserved: **yes**, but not by the running guard. `scripts/prune-dora-out.sh` sorts by mtime and applies the running check only to dirs past the KEEP window. The running dir is the newest, so it sits inside KEEP=10. The brief's expected `skipped_running=1` did not occur (observed 0 in orchestra/out).
- Extra dry run `./scripts/prune-dora-out.sh --keep 0 --dry-run` to force the running branch: **rejected**, rc 2 (`--keep must be a positive integer >= 1`). No deletions, dir counts unchanged (35/37). KEEP minimum is 1, so the `skipped_running` branch cannot be reached while the running dir is newest. **Not verified.**
- Real prune: not run.

## Run B: F6 updated binary, original dataflow (scheduler kept)

| Item | Value |
|---|---|
| Start | `dora start orchestra/orchestra-dataflow.yml --name orchestra --detach`, 15:24:21 |
| UUID | `01a259e7-51bc-761f-9ad0-a9548605cedb`, 6 nodes Running at 45 s |
| web_bridge PID | 10761; `readlink /proc/10761/exe` = `/home/loidinh/WS/robo-fleet-dora-rs/target/release/web_bridge` |
| Settle | 45 s, no UI clients |
| `Unhandled dora input` | 0 |
| Load at sampling (uptime) | `0.18 0.21 0.12` |
| Stop | `dora stop 01a259e7-…` (by UUID) rc 0; ports closed |

Sampler: `/home/loidinh/.cache/robo-fleet-phase06-sample.sh` (plain bash; reads `/proc/<pid>/task/*/status` and `/proc/<pid>/stat`; CLK_TCK 100). Each sample = 10 s window.

| Sample | dt (s) | threads | cswch/s | nvcswch/s | CPU % of one core |
|---|---|---|---|---|---|
| 1 | 10.01 | 26→26 | 46.25 | 0.40 | 0.300 |
| 2 | 10.01 | 26→26 | 48.25 | 0.70 | 0.300 |
| 3 | 10.01 | 26→26 | 45.75 | 0.40 | 0.400 |

## Run C: F6 baseline binary, original dataflow (scheduler kept)

Temp copy `orchestra/orchestra-baseline-test.local.yml`. Diff (only the web-bridge `path:`):

```
-    path: ../target/release/web_bridge
+    path: /home/loidinh/.cache/robo-fleet-phase06-baseline/target/release/web_bridge
```

Baseline sha256 prefix `0fa6c2b0` verified before start.

| Item | Value |
|---|---|
| Start | 15:25:55, rc 0 |
| UUID | `01a259e8-bea2-7d2c-8268-22344f21665d`, 6 nodes Running at 45 s |
| web_bridge PID | 11706; exe = baseline path (verified) |
| Load at sampling | `0.18 0.21 0.12` (machine not busy; no other CPU-heavy process checked beyond load average) |
| `Unhandled dora input` | **2** (expected: baseline lacks `power_keepalive`; 60 s timer) |
| web-bridge jsonl lines (whole run) | 41 |
| Stop | `dora stop 01a259e8-…` rc 0; ports closed |

| Sample | dt (s) | threads | cswch/s | nvcswch/s | CPU % of one core |
|---|---|---|---|---|---|
| 1 | 10.01 | 26→26 | 626.51 | 7.69 | 4.795 |
| 2 | 10.01 | 26→26 | 641.97 | 6.39 | 4.995 |
| 3 | 10.01 | 26→26 | 635.23 | 5.49 | 4.695 |

## F6 before/after table

| Metric | Updated (`01a259e7`) mean [range] | Baseline (`01a259e8`) mean [range] | Ratio base/updated |
|---|---|---|---|
| cswch/s | 46.75 [45.75–48.25] | 634.57 [626.51–641.97] | ~13.6× |
| nvcswch/s | 0.50 [0.40–0.70] | 6.52 [5.49–7.69] | ~13× |
| CPU % of one core | 0.333 [0.30–0.40] | 4.828 [4.695–4.995] | ~14.5× |
| Threads | 26 | 26 | same |

What the numbers show: under the same idle conditions (same dataflow except web-bridge binary, same 45 s settle, same load average), the baseline binary shows about 13× more voluntary context switches and about 14× more CPU time than the updated binary. Both were sampled once. The gap is large relative to sample spread (within-run ranges are small). Cause not established.

Limits of this pair:
- One run per binary, no counterbalancing. Baseline ran second; an ordering or drift effect is not ruled out.
- Baseline log volume is low (41 lines, 2 unhandled inputs), so logging does not explain the switches.
- 30 s total sampled per binary. Idle-only; no UI clients.

## Cleanup

| Step | Command | Result |
|---|---|---|
| Dataflows | (all stopped before cleanup) | `dora list --status running -q` empty |
| dora | `dora down` | rc 0, coordinator and daemons destroyed |
| MongoDB | `make down-mongodb` (same env) | rc 0; only `robo-mongodb` stopped and removed |
| Temp ymls | `rm -f` keepalive and baseline copies | rc 0 |
| Recordings dir | listed: only `.partial/` (empty); `rm -rf` | rc 0 |
| Baseline dir | `/home/loidinh/.cache/robo-fleet-phase06-baseline` | kept |
| New `orchestra/out` dirs | | `01a259e3-7222-79e2-9a2f-db9e8ba3a91c` (Run A), `01a259e7-51bc-761f-9ad0-a9548605cedb` (Run B), `01a259e8-bea2-7d2c-8268-22344f21665d` (Run C). Not deleted. (Prior attempt's `01a25948-…` still present.) |
| Docker | `docker ps` after | `glean-hub-app`, `glean-hub-server` (not ours, untouched) |
| Ports | `ss -ltn` 3030/7447/27017 | closed (rc 1) |
| Our processes | `pgrep -x web_bridge central_speech_recognizer command_parser media_recorder orchestra_zenoh_bridge recording_scheduler` | none (rc 1) |
| `git status --short` | | identical to starting status; only new entry is this report |

Earlier `pgrep -af 'target/release/'` matched only the harness shell (its own command text), not project processes.

Artifacts outside the repo (in `~/.cache`): `robo-fleet-phase06-keepalive-rerun.diff`, `robo-fleet-phase06-prune-dryrun.txt`, `robo-fleet-phase06-prune-keep0-dryrun.txt` (the rejected KEEP=0 attempt), `robo-fleet-phase06-runC-start.txt`, `robo-fleet-phase06-sample.sh`.

## Observations (not part of the checks)

- Run B start output: command-parser logged `failed to create zenoh SHM provider (Unable to create POSIX shm segment: OS error 12 …); falling back to heap-buffered publishes`. Not investigated; it is a fallback, not a failure.
- Run A start output was only partly reviewed; the SHM line was not checked for there.

## Not verified

- F3 beyond 190 s.
- Prune `skipped_running` branch and the running-UUID skip path (KEEP minimum 1, running dir newest).
- Real prune (not approved).
- F6 under ordering control, repeat runs, or with UI clients.
- Whether baseline's high switch rate depends on its `power_keepalive` handling (not tested; the 2 unhandled inputs are the only difference seen in logs).

## Unresolved questions

1. Approve a short counterbalanced F6 repeat (updated after baseline, and a second pass for each) to confirm the ~13× gap? It needs roughly 5 more minutes of live time.
2. For the prune running-skip branch: accept the KEEP-window evidence, or approve a dry run with an extra newer dir (test fixture in a temp out dir, not `orchestra/out`)?
3. Is the 190 s F3 window enough, or should a longer keepalive run (e.g. 10 min) be scheduled?
