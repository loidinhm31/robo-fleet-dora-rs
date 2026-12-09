# Phase 06 static acceptance and binaries (feat/standby-prereq-fixes, HEAD 9efb730)

**Status: PASS for scoped steps 1–3.** Step 3 first attempt blocked by full `/tmp`; redone on root volume and passed.

## Authority

- Operation: `run` (code-validation), scope = plan phase 06 static gates and release binaries.
- Loaded: `~/.claude/skills/test/references/test-principles.md`, `code-validation.md`.
- Allowed: cargo test/clippy/fmt, release builds, two bash checks, git archive into scratch. No dora/docker/make, no running binaries, no tracked-file edits.
- Only write: this report.

## Step 1 — static suite

| Check | Command | Exit | Result |
| --- | --- | --- | --- |
| Tests | `cargo test -p rover_controller -p audio_capture -p web_bridge -p robo_rover_lib` | 0 | web_bridge 132/132, audio_capture 25/25, rover_controller 7/7, robo_rover_lib 52/52 unit + 1/1 doc. 0 failed. |
| Clippy | `cargo clippy -p rover_controller -p audio_capture -p web_bridge --all-targets -- -D warnings` | 0 | No lint errors. One non-blocking cargo manifest warning: `web_bridge` unused dependency `image`. |
| Fmt | `cargo fmt --all -- --check` | 0 | No diff. |
| Bash syntax | `bash -n scripts/prune-dora-out.sh scripts/tests/prune-dora-out-test.sh` | 0 | — |
| Prune self-test | `bash scripts/tests/prune-dora-out-test.sh` | 0 | 8/8 passed. |
| Stale priority | `grep -rn 'Emergency (0)' CLAUDE.md ARCHITECTURE.md docs/` | 1 | No match (expected). |

## Step 2 — release binaries

Each package built with `cargo build --release -p <pkg>`, one at a time. All exit 0. No ort 404, so no ORT fallback was needed.

HEAD commit 9efb730 time: 2026-12-09T04:58:21Z (epoch 1796792301).

| Binary | Package | mtime (UTC) | Newer than HEAD |
| --- | --- | --- | --- |
| command_parser | command_parser | 2026-12-09T05:01:33Z | yes |
| media_recorder | media_recorder | 2026-12-09T05:01:41Z | yes |
| recording_scheduler | recording_scheduler | 2026-12-09T05:02:43Z | yes |
| orchestra_zenoh_bridge | orchestra_zenoh_bridge | 2026-12-09T05:02:54Z | yes |
| central_speech_recognizer | central_speech_recognizer | 2026-12-09T05:03:52Z | yes |
| web_bridge | web_bridge (`common/web_bridge`) | 2026-12-09T05:05:21Z | yes |
| audio_capture | audio_capture | 2026-12-09T05:05:25Z | yes |
| audio_converter | audio_converter | 2026-12-09T05:05:28Z | yes |
| rover_controller | rover_controller | 2026-12-09T05:05:31Z | yes |

Sizes in bytes: command_parser 40285536; media_recorder 39779168; recording_scheduler 52969424; orchestra_zenoh_bridge 45347984; central_speech_recognizer 73546472; web_bridge 57347016; audio_capture 39453192; audio_converter 39140400; rover_controller 39332408.

Updated web_bridge sha256 (full): `16fadd5ab865e9f65c8b03411d9cb6e7ed691bc10c6e30d7cd370707e45aee9c`

## Step 3 — baseline web_bridge: PASS (redone on root volume)

- First attempt BLOCKED: `git archive` into `/tmp/claude-1000/...` failed with `Disk full` (tmpfs `/tmp` at 0 MB free).
- Redo per coordinator: `BASE=/home/loidinh/.cache/robo-fleet-phase06-baseline` (root volume, 296 GB free). Deleted only the partial 29 MB `/tmp/claude-1000/s/185245393182/scratchpad/phase06/baseline-src`.
- Export: `git archive cc77c7a | tar -x -C $BASE/src`, exit 0.
- Build: `cd $BASE/src && TMPDIR=$BASE/tmp CARGO_TARGET_DIR=$BASE/target cargo build --release -p web_bridge`, exit 0, 2m 20s. Same single manifest warning (unused `image`). No ort 404, no fallback used.
- Baseline binary: `/home/loidinh/.cache/robo-fleet-phase06-baseline/target/release/web_bridge` (57405920 bytes).

| Binary | sha256 (full) |
| --- | --- |
| baseline `cc77c7a` | `0fa6c2b08fb623382e3abe434726c74c1dae1a751aac0c18f43b89797a9af15c` |
| updated `9efb730` (`target/release/web_bridge`) | `16fadd5ab865e9f65c8b03411d9cb6e7ed691bc10c6e30d7cd370707e45aee9c` |

Hashes differ, so the two builds are distinct binaries.

## Unresolved / not verified

1. Behavioural before/after comparison (pidstat, idle wakeups) not run: out of scope, needs live runs.
2. Clippy's `image` unused-dependency warning in web_bridge's manifest was not addressed (not in scope).
3. Not run per brief: dora, docker, make, running binaries, live hardware.
4. Baseline build dir `/home/loidinh/.cache/robo-fleet-phase06-baseline` left in place (not deleted).
