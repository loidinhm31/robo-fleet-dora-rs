# Merge risk: feat/standby-prereq-fixes (assess-only, review cycle 3)

Scope: working tree vs merge-base `cc77c7a` (main); 16 commits, 48 files, +7743/-3064. HEAD `3925c7f`. Plan: plans/261209-0239-standby-prereq-fixes/plan.md. Not pushed.

## Visual

```text
main cc77c7a
 └─ 16 commits
     ├─ phases 02-05 + docs (reviewed 9/10, cycle 2)
     ├─ 93bf6cd 0ca9625 9efb730  clippy style fixes (behavior-neutral, verified)
     └─ 3925c7f  audio_capture: switch back to AUDIO_DEVICE override
          tick: fallback stream + override_miss
            every 10s list names -> match? -> drop fallback -> open (backoff path)
```

## Card

**Merge risk: medium**

**Alignment:** decent 👀
- Phase 06 acceptance is covered; `3925c7f` is a user-requested fix found by the live F2 test, outside the original six fixes (plans/reports/evc-tester-261209-phase06-live-f3-f6-f4-rerun.md; F2 run log rover-kiwi/out/01a25afc-.../log_audio-capture.jsonl).

**Impact:** medium 👀
- 48 files across audio_capture, web_bridge, robo_rover_lib, rover_controller, scripts. Sensitive: web_bridge auth defaults/rate limiting (common/web_bridge/src/security.rs), ALSA capture path. Style commits verified behavior-neutral (plans/reports/evc-code-reviewer-261209-phase06-cycle3.md).

**Verification:** decent 👀
- cargo test audio_capture 28/28 exit 0; clippy (rover_controller, audio_capture, web_bridge) exit 0; fmt exit 0; prune self-test 8/8; live F3 pass, F4 dry run, F2 start-absent and hot-unplug round trip pass (8 event lines, CPU 1.1%, 0 drops).
- Gaps: clippy `-p robo_rover_lib --all-targets` exits 101 (robo_rover_lib/src/types/tts_types/tests.rs:69-70, test-only); F6 is one uncontrolled pair; AudioAction::Stop and prune `skipped_running` only unit/self-tested.

**Rollback cost:** low ✅
- Local, unpushed, plain commits; no migrations or data changes; `git revert 3925c7f` isolates the new behavior.

**Error detection:** decent 👀
- Switch logs one INFO line; failed reopen logs via existing rebuild-failure path; a listed-but-unopenable override retries silently at backoff up to 30 s (main.rs:204, reviewer warning 2).

## Unresolved questions
- Fix the test-only robo_rover_lib clippy warning now (one line)?
- Is silent backoff the desired policy for a persistently unopenable override?
