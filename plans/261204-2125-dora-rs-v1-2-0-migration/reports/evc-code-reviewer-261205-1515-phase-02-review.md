# Code Review — Phase 02 "Port Rust node sources" (dora-rs 0.5 → 1.2.0)

## Scope
- Diff: uncommitted working tree vs HEAD bb43b92, 32 files, +110/-104. Untracked plans/ reports ignored.
- Spec: `phase-02-port-rust-node-sources.md` (R1–R5), `plan.md` D6/D7/D9, phase-03/04 for deferred items.
- Updated plans: none (assignment is read-only except this report; phase-02 checkboxes still `[ ]` — coordinator/owner to tick).

## Score: 8.5/10
Mechanical port is correct, minimal, zero-copy and in scope. Only real defect: 46 new rustfmt hunks on changed lines.

## Verification of focus areas

**(a) Semantics / zero-copy — OK**
- `dora-arrow-convert-1.2.0/src/lib.rs:133,188`: `DoraArray(ArrayRef)`; `as_array(&self) -> &ArrayRef` returns `&self.0`. Pure borrow, no clone, no Arc bump.
- `data.as_array().as_any()` resolves to `impl Array for ArrayRef` (`arrow-array-59.2.0/src/array/mod.rs:432-435`), which delegates to `self.as_ref().as_any()`. Same path 0.5 `data.as_any()`/`data.0.as_any()` took via Deref → downcasts unchanged.
- `data.as_array().as_ref()` → `&dyn Array` of the inner array. Old `&*data` produced `&Arc<dyn Array>` coerced to `&dyn Array`. All Array methods delegate, so behavior is the same and one vtable hop shorter.
- `as_binary_opt`/`as_string_opt`/`as_bytes_opt`: `AsArray` is implemented for `ArrayRef` (`cast.rs:1071`). Same semantics.
- R3 `orchestra/zenoh_bridge/src/main.rs:177` `DoraArray` by-value param, same ownership as old `ArrowData`. Signature otherwise unchanged (D6 OK).
- Helper `recording_scheduler/src/node_loop.rs:621` `decode(data: &dyn Array)` untouched (false positive correctly avoided).
- No payload/output changes; `send_output` call sites untouched apart from the R4 wraps. Manifests/Cargo.lock untouched (`git diff --stat -- '*Cargo.toml' Cargo.lock` empty). All edits inside the allowed_files dirs.

**(b) R4 `.map_err(eyre::Report::from)` — OK**
- `central_speech_recognizer/src/decoder.rs:151` (inside `and_then` closure tail) and `status.rs:26` (fn tail). Both are equivalent to the implicit `From<NodeError> for eyre::Report` that every other `?` site uses. Signatures stay `eyre::Result` (D6).
- Upstream note, not a diff defect: `NodeError::Internal` Displays as `"internal error"` (`dora-node-api-1.2.0/src/error.rs:16-17`), and `send_output` daemon failures go through `.wrap_err("failed to send output")?` → `Internal`. So `tracing::error!(%error, …)` at `decoder.rs:154` now logs only "internal error" and drops the cause (0.5 logged "failed to send output"). The same applies workspace-wide wherever errors are logged with `%`/`{}`. See Suggestions.

**(c) R5 `BRIDGE_ZENOH_CONFIG` — OK in scope**
- Source: `orchestra/zenoh_bridge/src/main.rs:314`, `rover-kiwi/zenoh_bridge/src/main.rs:34`. Default paths are kept and there is no `ZENOH_CONFIG` fallback.
- YAML: `orchestra/orchestra-dataflow.yml:92`, `rover-kiwi/rover-kiwi-dataflow.yml:279`. Only the key changed (1 line each); the `${ORCHESTRA_ZENOH_CONFIG:-…}`/`${ROVER_ZENOH_CONFIG:-…}` values are kept. The entrypoints still export these (`docker/scripts/entrypoint-orchestra.sh:61,93`, `entrypoint-rover.sh:235`), so the chain is intact.
- Other `ZENOH_CONFIG` references remaining in the repo (`rg --no-ignore`, excluding target/plans/robo-control-app/models):
  - `docker/docker-compose.yml:47,141` sets it container-wide. **Planned in Phase 03** (C2/D9, task step 6). Until Phase 03 lands, the Docker flow on 1.2 would give the daemon and every node the bridge zenoh config (7447 clash, per D9), so do not run the Docker flow between Phase 02 and Phase 03.
  - `BACKLOGS.md:317-318,324`: historical entry, and its remediation text recommends `ZENOH_CONFIG: ${ZENOH_CONFIG:-…}`, which is now harmful under 1.2. Phase 04 explicitly says not to edit BACKLOGS history, so this is **not covered**. See Suggestions.
  - No Makefile, script, Rust or docs (README/ARCHITECTURE/CLAUDE.md/docs) reads or sets `ZENOH_CONFIG`. Nothing missed.

**(d) Remaining 0.x API — none**
- `rg -n 'dora_node_api::arrow::|ArrowData|data\.0\b|dora_core::(descriptor|topics|build)|"ZENOH_CONFIG"' --type rust` → empty.
- `rg -n '^\s*ZENOH_CONFIG:' orchestra rover-kiwi --glob '*.yml'` → empty.
- New 1.2 Event variants fall into the existing `_ =>` arms (out of scope per spec).

**(e) rustfmt drift — introduced**
- `cargo fmt --all --check` gives 63 hunks. Intersected with the diff's changed lines: **46 introduced by Phase 02, 17 pre-existing** (the pre-existing 17 match the known baseline exactly).

## Critical Issues
None.

## Warnings (should fix)
1. **rustfmt drift on 46 changed lines**: `cargo fmt --check` (CI `.github/workflows/rust-format.yml:19`) fails on more lines. Cause: adding `.as_array()` pushes lines past 100 cols, plus 3 import-order hunks. Sites:
   - `common/web_bridge/src/main.rs`: 2885, 3132, 3271, 3311, 3353, 3396, 3422, 3506, 3531, 3587, 3617, 3664, 3733, 3754, 3785, 3816, 3840, 3873, 3897, 3929, 3950, 3984, 4043, 4090
   - `orchestra/central_speech_recognizer/src/runtime.rs:81`
   - `orchestra/command_parser/src/main.rs:2` (alias `use` ordering)
   - `orchestra/media_recorder/src/main.rs`: 51, 54, 56, 64, 69
   - `orchestra/recording_scheduler/src/node_loop.rs`: 169, 197, 228, 299
   - `rover-kiwi/arm_controller/src/main.rs`: 265, 323
   - `rover-kiwi/audio_capture/src/main.rs:220`
   - `rover-kiwi/audio_playback/src/runtime.rs`: 4, 123
   - `rover-kiwi/kornia_capture/src/main.rs`: 305, 336, 373
   - `rover-kiwi/rover_controller/src/main.rs`: 58, 91, 119
   - `rover-kiwi/visual_servo_controller/src/main.rs`: 2, 345

   Fix: run `cargo fmt -p <pkg>` for the touched crates, or wrap these lines by hand. A whole-file fmt also rewrites the 17 pre-existing hunks in web_bridge/main.rs, media_recorder, recording_scheduler/node_loop.rs and others; decide whether that is acceptable. Hand-wrapping only the changed lines keeps the diff pure. Behavior is not affected.

## Suggestions (optional, out of Phase 02 scope)
1. Error observability (upstream change): log eyre errors with `{error:#}` or `?error` instead of `%error` (e.g. `decoder.rs:154`), so the `NodeError::Internal` cause chain ("failed to send output: …") is not reduced to "internal error". Backlog item, not a port fix.
2. `BACKLOGS.md:324`: add a one-line note (not a history rewrite) that the `ZENOH_CONFIG` remediation is superseded by D9 / `BRIDGE_ZENOH_CONFIG`, or let the coordinator decide given Phase 04's no-edit rule.
3. The redundant `data.as_array()` calls in `orchestra/zenoh_bridge/src/main.rs:500-501` (`is::<>` then `downcast_ref`) are the same as before and cost nothing (field borrow). No change needed; listed for completeness.

## Positive observations
- Strict adherence to R1–R5: no helper rewrites, no signature changes, no payload edits, no manifest edits.
- R1 alias in command_parser (`use dora_node_api::arrow_v59 as arrow;`) keeps the `arrow::…` paths untouched, so the diff stays minimal.
- Each R5 source/YAML pair changed together, with no fallback, which matches D9.

## Reviewed files
- common/web_bridge/src/{main.rs, stt_protocol.rs}
- orchestra/central_speech_recognizer/src/{audio_input.rs, audio_input/tests.rs, browser_control.rs, decoder.rs, runtime.rs, status.rs}
- orchestra/command_parser/src/main.rs
- orchestra/media_recorder/src/main.rs
- orchestra/recording_scheduler/src/node_loop.rs
- orchestra/zenoh_bridge/src/main.rs
- orchestra/orchestra-dataflow.yml
- rover-kiwi/{arm_controller, audio_capture, audio_converter, dispatcher_keyboard, kornia_capture, performance_monitor, rover_controller, sim_interface, video_encoder, visual_servo_controller, zenoh_bridge}/src/main.rs
- rover-kiwi/audio_playback/src/{playback-result.rs, protocol.rs, runtime.rs, state.rs, tts_result.rs}
- rover-kiwi/edge_voice/src/{protocol.rs, runtime.rs}
- rover-kiwi/rover-kiwi-dataflow.yml
- Upstream sources inspected: dora-node-api-1.2.0 (`lib.rs`, `error.rs`, `node/mod.rs:1669+`), dora-arrow-convert-1.2.0 (`lib.rs:133-221`), arrow-array-59.2.0 (`array/mod.rs:432`, `cast.rs:1000,1071`)
- Cross-check: docker/docker-compose.yml, docker/scripts/entrypoint-*.sh, BACKLOGS.md, phase-03/phase-04 specs

## Validation commands / results
| Command | Result |
|---|---|
| `git diff --stat` | 32 files, +110/-104 |
| `git diff --stat -- '*Cargo.toml' Cargo.lock` | empty (no manifest edits) |
| `git diff --stat -- '*.yml'` | 2 files, 1 line each (key rename only) |
| `rg -n 'dora_node_api::arrow::\|ArrowData\|data\.0\b\|dora_core::(descriptor\|topics\|build)\|"ZENOH_CONFIG"' --type rust` | empty |
| `rg -n '^\s*ZENOH_CONFIG:' orchestra rover-kiwi --glob '*.yml'` | empty |
| `rg -n --no-ignore 'ZENOH_CONFIG' .` (excl. target/plans/app/models) | only compose:47,141 (Phase 03), BACKLOGS.md (history), entrypoint ORCHESTRA_/ROVER_ vars |
| `cargo fmt --all --check -- --color never` (read-only) | exit 1; 63 hunks = 46 introduced + 17 pre-existing |
| cargo check/test/clippy | not rerun; evc-tester gate report accepted (check exit 0, tests 392/0/3 = baseline, clippy clean on changed lines). No contradiction found. |

## Unresolved questions
1. Fix the fmt drift by whole-file `cargo fmt` on the touched crates (also clears the 17 pre-existing hunks) or by hand-wrapping only the changed lines? Note that CI fmt is pinned to 1.88 until Phase 03.
2. Should Phase 03 land before anyone runs the Docker flow on this branch? Compose still sets `ZENOH_CONFIG` container-wide, so the Docker flow stays broken under 1.2 until then.
3. Should BACKLOGS.md get a superseded note despite Phase 04's no-edit rule?
4. Who ticks the phase-02 checkboxes, given that this review was read-only?
