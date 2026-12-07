# Code Review Cycle 2: Phase 02 "Port Rust node sources" (dora-rs 0.5 → 1.2.0)

## Scope
- Diff: uncommitted working tree vs HEAD bb43b92. 32 files, now +207/-110 (cycle 1 was +110/-104; the growth is rustfmt line-wrapping). `git diff -w --stat` gives +206/-109. Untracked plans/ reports ignored.
- Spec: `phase-02-port-rust-node-sources.md` (R1–R5, D6, zero-copy, no manifest edits), `plan.md`, `phase-03-*.md` (C2/D9).
- Prior: cycle-1 report `evc-code-reviewer-261205-1515-phase-02-review.md` (8.5/10, 1 warning: 46 rustfmt hunks). Fix re-verification: `evc-tester-261205-1535-phase-02-fmt-fix-reverification.md`.
- Updated plans: none. The assignment is read-only except this report. Phase-02 todo boxes (`phase-02-*.md:218-222`) are still `[ ]`; the coordinator ticks them.

## Score: 9.5/10
Cycle-1 warning resolved. The reformat introduced no semantic change. No critical issues, no warnings. The remaining 0.5 covers known items deferred outside Phase 02: Docker compose `ZENOH_CONFIG` waits for Phase 03, and the eyre-logging and BACKLOGS suggestions are on the backlog.

## Verification

**Cycle-1 warning (rustfmt drift): RESOLVED**
- `cargo fmt --all --check` (read-only) exits 1 with exactly 17 `Diff in` hunks, the same set as the pre-existing baseline listed in the tester report.
- I intersected the hunks with the new-side changed ranges from `git diff -U0 -- '*.rs'`, widened by ±3 lines: **0 overlaps**.
- Sanity check: HEAD versions of `common/web_bridge/src/main.rs` and `recording_scheduler/src/node_loop.rs`, piped through `rustfmt --check`, give 4 hunks each, the same count as in the current tree. So all 17 hunks are pre-existing.

**No accidental semantic change from the reformat: CONFIRMED**
- Method: I ran every changed `.rs` file at HEAD and in the working tree through `rustfmt --edition 2021 --emit stdout` (stdin, in the scratchpad; no repo writes), then word-diffed the normalized pairs at token level.
- Every residual token change belongs to an R1–R5 category:
  - R1 `arrow::` → `arrow_v59::`
  - R2 `.as_any()`/`&*data`/`data.as_ref()`/`data.0` → `data.as_array().…`
  - R3 `ArrowData` → `DoraArray`
  - R4 `.map_err(eyre::Report::from)`, 2 sites
  - R5 `"ZENOH_CONFIG"` → `"BRIDGE_ZENOH_CONFIG"`, 2 sites
- The only other token deltas are rustfmt artifacts:
  - `central_speech_recognizer/src/runtime.rs:81-85`: the `"audio_browser"` arm is wrapped in a `{ … }` block and its trailing comma dropped. Same expression, same value type, no semantic difference.
  - `media_recorder/src/main.rs:50-67`: three `{ handle_*(…)? }` block arms become multi-line call arms. Arguments are identical apart from R2, and `?` is preserved.
  - `command_parser/src/main.rs:1-3`: `use dora_node_api::arrow_v59 as arrow;` now sorts after `use arrow::array::…`. Rust `use` order is irrelevant. The crate has no direct `arrow` dependency (`Cargo.toml` has none), so the alias cannot be ambiguous.
  - `command_parser/src/main.rs:639-642`: a method chain split across lines. No change.
- Zero-copy semantics are unchanged from cycle 1. `DoraArray::as_array()` borrows `&self.0`, with no clone and no Arc bump.

**R4 / R5 / leftover 0.x API: unchanged from cycle 1, OK**
- R4 sites `decoder.rs:151` and `status.rs:26` are untouched by the reformat.
- R5:
  - Source: `orchestra/zenoh_bridge/src/main.rs:314` and `rover-kiwi/zenoh_bridge/src/main.rs:34` read `BRIDGE_ZENOH_CONFIG`.
  - YAML: each file has a 1-line key rename only and keeps its `${ORCHESTRA_/ROVER_ZENOH_CONFIG:-…}` value.
- `ZENOH_CONFIG` remains only at `docker/docker-compose.yml:47,141`. This is **planned for Phase 03** (`phase-03-*.md:12-14,34`). Nothing else in docker/, the Makefile, scripts, docs or `.github` reads or sets it.
- Legacy-API rg scan and YAML `ZENOH_CONFIG:` scan both come back empty.

## Critical Issues
None.

## Warnings
None.

## Suggestions (carried over, backlog, not re-raised)
1. eyre `{:#}` logging for `NodeError::Internal` cause chains (deferred by user).
2. BACKLOGS.md superseded note for the `ZENOH_CONFIG` remediation (deferred by user).
3. Operational note: do not run the Docker compose flow on this branch until Phase 03 removes compose `ZENOH_CONFIG` (D9 port clash).

## Positive observations
- The fmt fix was surgical: only Phase-02 lines were reformatted, and all 17 pre-existing hunks were left alone, as instructed.
- The diff stays strictly mechanical (R1–R5). There are no manifest, lockfile, toolchain or CI edits.

## Reviewed files
- common/web_bridge/src/{main.rs, stt_protocol.rs}
- orchestra/central_speech_recognizer/src/{audio_input.rs, audio_input/tests.rs, browser_control.rs, decoder.rs, runtime.rs, status.rs}
- orchestra/{command_parser, media_recorder, zenoh_bridge}/src/main.rs, orchestra/recording_scheduler/src/node_loop.rs, orchestra/orchestra-dataflow.yml
- rover-kiwi/{arm_controller, audio_capture, audio_converter, dispatcher_keyboard, kornia_capture, performance_monitor, rover_controller, sim_interface, video_encoder, visual_servo_controller, zenoh_bridge}/src/main.rs
- rover-kiwi/audio_playback/src/{playback-result.rs, protocol.rs, runtime.rs, state.rs, tts_result.rs}, rover-kiwi/edge_voice/src/{protocol.rs, runtime.rs}, rover-kiwi/rover-kiwi-dataflow.yml
- Cross-check: docker/docker-compose.yml, phase-03 spec, command_parser/Cargo.toml

## Validation commands / results
| Command | Result |
|---|---|
| `git diff --stat` / `git diff -w --stat` | 32 files +207/-110 / +206/-109 |
| rustfmt-normalized HEAD vs work, token word-diff (scratchpad) | only R1–R5 tokens plus rustfmt block/brace/use-order artifacts |
| `cargo fmt --all --check` (read-only) | exit 1, 17 hunks, 0 overlaps (±3) with changed lines |
| HEAD web_bridge/node_loop piped through `rustfmt --check` | 4 + 4 hunks, same as current (pre-existing) |
| `git diff --name-only \| grep Cargo.(toml\|lock)\|rust-toolchain\|.github` | empty |
| `rg 'dora_node_api::arrow::\|ArrowData\|data\.0\b\|dora_core::(descriptor\|topics\|build)\|"ZENOH_CONFIG"' --type rust .` | exit 1 (none) |
| `rg '^\s*ZENOH_CONFIG:' orchestra rover-kiwi --glob '*.yml'` | exit 1 (none) |
| `rg ZENOH_CONFIG docker Makefile scripts docs …` | compose:47,141 only (Phase 03) |
| cargo check/test/clippy | not rerun. Tester 1535 report accepted (check 0, tests 392/0/3 = baseline, clippy 0 on changed lines); no contradiction found |

## Unresolved questions
1. Who ticks the Phase-02 todo boxes (`phase-02-*.md:218-222`), given that the review is read-only?
