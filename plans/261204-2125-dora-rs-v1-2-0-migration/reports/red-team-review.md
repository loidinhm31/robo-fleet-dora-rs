# Red-team review: dora-rs 0.5.0 → 1.2.0 migration plan

Scope: plan.md, phase-01..04, reports/research-dora-1-2-0-migration-evidence.md. Checked against repo source, `~/.cargo/registry` (dora-* 1.2.0, zenoh-config 1.10.2) and upstream `docs/migration-from-0.x.md` + `binaries/cli/src/command/{run.rs,start/mod.rs}` @ v1.2.0.
Read-only review; no plan files edited.

Counts: **critical 2 · high 2 · medium 5 · low 4** (13 total).

Verified OK (no finding): R1–R4 port rules (only `command_parser` uses the external `arrow` crate; `Metadata.parameters`/`Parameter` unchanged in 1.2; `Event` is now `#[non_exhaustive]` but every repo match already has `_ =>`); `${VAR:-default}` YAML expansion still works (shellexpand `env_with_context`); no repo use of renamed `DORA_*` env vars; no `tests/`/`benches/` dir outside `src` uses the dora API; disjoint `allowed_files` across the four Phase 02 port tasks.

---

## C1 (critical): `dora run` in 1.2 builds every node first, so both containers fail at start
- **Evidence:**
  - Upstream v1.2.0 `binaries/cli/src/command/run.rs` calls `build_dataflow(BuildConfig{ force_local: true, .. }).context("failed to build dataflow before run")?` before `Daemon::run_dataflow_with`. In v0.5.0 `run.rs:6` said "Use `dora build --local` or manual build commands".
  - `dora-core-1.2.0/src/build/mod.rs:115` (`if let Some(build) = &n.build`) → `run_build_command` (build_command.rs:48).
  - Every node in the 3 YAMLs has `build: cargo build --release -p X`.
  - `docker/scripts/entrypoint-orchestra.sh:99-123` and `entrypoint-rover.sh:245-288` rewrite only `path:` and then `exec dora run /tmp/...yml`.
  - The runtime stage is `debian:bookworm-slim` with no cargo and no source tree.
  - `dora run` has no skip-build flag; its flags are uv, stop_after, log_*, allow_shell_nodes, debug, locked, lockfile, working_dir, hub_override, env, exit_when_nodes_finish.
  - The research report (line 60) says "`dora run <yml>`, which still exists in 1.x". Phase 03 constraint (line 50): "Do not change … entrypoints".
- **Failure:** `cargo: not found` (cwd /tmp) during the pre-run build → `dora run` exits → container restart loop and unhealthy healthcheck.
- **Impact:** Docker path (the Phase 10 verification flow) is dead on arrival. Phase 04 step 9 discovers it, but no task owns the files to fix it.
- **Confidence:** high (source-verified, not executed).
- **Correction:**
  - Phase 03 `update-docker-images-and-ci`: add both entrypoints to `allowed_files`; amend the constraint to allow one sed line per entrypoint, `sed -i '/^[[:space:]]*build:/d' "$DATAFLOW_TMP"`.
  - Add acceptance: "both containers reach healthy; `docker logs` shows no `failed to build dataflow`".

## C2 (critical): dora 1.2 nodes open their own zenoh session from `ZENOH_CONFIG`, which collides with the app bridges
- **Evidence:**
  - `dora-node-api-1.2.0/src/node/mod.rs:1303-1351`: every standard-mode node opens a zenoh data-plane session at `init_from_env`.
  - `peering.rs`: static nodes call `open_zenoh_session()`.
  - `dora-core-1.2.0/src/topics.rs:505`: "If `ZENOH_CONFIG` … is set, it replaces the entire configuration wholesale".
  - zenoh-config 1.10.2 `defaults.rs` `listen::exit_on_failure = true`.
  - Repo side:
    - `orchestra/orchestra-dataflow.yml:92` and `rover-kiwi/rover-kiwi-dataflow.yml:279` set `ZENOH_CONFIG` on the bridge node.
    - `orchestra/zenoh_bridge/zenoh_config.json5:7-9` listens on `tcp/0.0.0.0:7447`.
    - `orchestra/zenoh_bridge/src/main.rs:311` calls `DoraNode::init_from_env()` before opening its own session from the same file (:314-325).
    - `docker/docker-compose.yml:47,141` set `ZENOH_CONFIG` container-wide, so every node (and possibly the daemon) inherits it.
  - 0.5 nodes opened no zenoh session.
  - Not covered anywhere in plan/research (grep `ZENOH_CONFIG` in plan dir: 0 hits).
- **Failure:**
  - Orchestra: dora's node session binds :7447 first → the bridge's `zenoh::open` fails with address-in-use → bridge exits. In Docker every orchestra node tries :7447, and all but one fail.
  - Rover: every node's dora data plane uses a connect-only peer config pointing at the orchestra Tailscale IP, so the local node-to-node plane depends on the WAN. This breaks the "autonomy if network drops" design and the latency budget.
- **Impact:** cross-machine bridge down, or local pipeline degraded. E2E (Phase 04 step 6) fails with no owned fix path, because YAML edits are allowed only on a `dora validate` failure and bridge src is closed after Phase 02.
- **Confidence:** high on the mechanism, medium on the exact bind order and rover effect (not executed).
- **Correction:**
  - Phase 02 `port-orchestra-nodes` and `port-rover-control-nodes`: read `BRIDGE_ZENOH_CONFIG` (falling back to `ZENOH_CONFIG`) in `*/zenoh_bridge/src/main.rs`.
  - Phase 04 `runtime-cutover-validation`: rename the key at both YAML lines; relax the "YAML edits only when validate fails" constraint for this item.
  - Phase 03: add `docker/docker-compose.yml` to `allowed_files` and rename the env at :47/:141.
  - Acceptance: `ss -ltnp | grep 7447` shows only the bridge; the rover pipeline keeps running with orchestra stopped.

## H1 (high): runtime-cutover task can't fix what it is told to verify in Docker
- **Evidence:**
  - Phase 04 step 9: "Confirm that `dora run` works as the non-root `dora` user".
  - The rover image runs as root (`docker/Dockerfile.rover-kiwi:219` `# USER dora`); only orchestra has `USER dora` (Dockerfile.orchestra:113).
  - Risk line 87: "the fix is a Dockerfile `WORKDIR`…". But `runtime-cutover-validation.allowed_files` = reports + 3 YAMLs, with no `docker/`.
  - 1.2 `dora run` writes its session `out/` next to the descriptor (/tmp, writable), so the stated risk is mostly moot. The real container risks are C1/C2.
- **Failure:** a Docker failure found in step 9 has no task that may edit Dockerfiles or entrypoints, so the gate stalls or the worker exceeds scope.
- **Impact:** blocked cutover, or out-of-contract edits.
- **Confidence:** high.
- **Correction:**
  - Phase 04 step 9: per image, "orchestra non-root; rover root (unchanged)".
  - Add `docker/scripts/entrypoint-*.sh` and `docker/Dockerfile.*` to `allowed_files`, limited to dora-run fixes, or loop back to Phase 03.

## H2 (high): Phase 02 compile gate and Phase 03 `video_encoder` proof are circular
- **Evidence:**
  - Phase 02 `workspace-compile-gate` acceptance (line 136): "`cargo check --workspace --all-targets` exit 0".
  - `port-rover-media-nodes` (lines 127-128) lets `video_encoder` be deferred to the Docker builder (nasm). Phase 03 is `blocked_by: ["workspace-compile-gate"]` (line 40).
- **Failure:** on a host without nasm the gate can never pass, so Phase 03 never starts. Or the worker silently narrows the check.
- **Impact:** the plan deadlocks at the gate, or the gate is weakened ad hoc.
- **Confidence:** high.
- **Correction:**
  - `workspace-compile-gate.acceptance`: "`cargo check --workspace --all-targets --exclude video_encoder` exit 0 when nasm is absent (record it); `video_encoder` proven in Phase 03 builder".
  - Phase 03 acceptance: name the `video_encoder` compile explicitly.

## M1 (medium): rollback order uses the 0.5 CLI to stop a 1.x daemon
- **Evidence:** plan.md:59: "`git checkout main`, then `cargo install dora-cli --version 0.5.0 --locked`, `dora down`". The upstream guide says the 1.x control plane is WebSocket on 6013 with postcard, which is incompatible with the 0.5 CLI.
- **Failure:** the 0.5 `dora down` can't reach the 1.x coordinator, so 1.x daemons stay alive and hold ports. Then 0.5 `dora up` conflicts.
- **Impact:** a failed or mixed rollback.
- **Confidence:** medium-high.
- **Correction:** plan.md Rollback: run `dora down` with the 1.2 CLI first, verify with `pgrep -a dora` (empty), then install 0.5 and rebuild. Same for phase-04 Rollback (line 95).

## M2 (medium): zenoh 1.6.2 → 1.10.2 has no interop check or rollback lever
- **Evidence:**
  - `Cargo.lock`: zenoh 1.6.2, used only by the two bridges. `dora-node-api-1.2.0` and `dora-core-1.2.0` require `zenoh ~1.10`.
  - Phase 04 risk (line 85) offers an `=1.6.2` pin, which is unsatisfiable with dora 1.2 in one lock.
  - Research line 19 assumes "Both machines build from one lock".
- **Failure:** a protocol or config change (json5 keys, scouting, QoS) breaks orchestra↔rover. With a physical ARM rover on its own image or build cadence, versions mismatch during cutover.
- **Impact:** fleet link down; the only rollback is the full 0.5 revert on both machines.
- **Confidence:** medium.
- **Correction:**
  - Phase 04 `runtime-cutover-validation`: add a step that loads both `zenoh_config.json5` with the 1.10 bridge and records any config warnings.
  - Add an acceptance line: "cutover is lockstep; rollback must revert both machines".
  - Delete the `=1.6.2` pin suggestion.

## M3 (medium): Docker builds may resolve a different dependency set than the tested host lock
- **Evidence:**
  - Phase 03 line 10: "`cargo build` … is not `--locked`. Cargo prunes the lock".
  - `docker/Dockerfile.rover-kiwi:91-95` pre-build ends in `|| true`.
  - The subset manifests' `[workspace.dependencies]` differ from root.
  - Phase 01 line 32 `cargo update -p dora-node-api` lifts shared transitive deps (tokio ≥1.52, flume 0.12, arrow 59).
- **Failure:** the builder re-resolves an entry the host lock lacks, so the image runs untested versions. The `|| true` masks real dependency-build errors until the main build.
- **Impact:** a "passes on host, differs in image" class of bugs.
- **Confidence:** medium.
- **Correction:** Phase 03 `update-docker-images-and-ci.verification`: in each builder, record `cargo tree -i zenoh -i dora-node-api -i arrow` and diff it against the host. Acceptance: same versions.

## M4 (medium): "same test count as before" has no captured baseline
- **Evidence:** Phase 02 lines 79 and 136 ("no test-count drop versus pre-migration"). Phase 01 `capture-0-5-baseline` captures only the video benchmark.
- **Failure:** after Phase 01 the workspace is uncompilable until Phase 02, so the pre-migration count can't be measured later.
- **Impact:** the acceptance is unobservable, and lost tests go unnoticed.
- **Confidence:** high.
- **Correction:** Phase 01 `capture-0-5-baseline`: add "`cargo test --workspace 2>&1 | grep 'test result'` saved to reports/baseline-0-5/tests.txt" to acceptance and verification.

## M5 (medium): uncommitted-tree premise is stale; baseline commit undefined
- **Evidence:**
  - plan.md:48: "`main` has a large uncommitted tree".
  - On 261204 the tree was 353 files of filemode-only noise (100644→100755), which has now been reset with `chmod a-x`. 3 real edits remain: `gleanOak`→`gleanHub` in Makefile, docker-compose.yml and rover-kiwi-direct-dataflow.yml.
  - Phase 01 line 23 runs the baseline "On the pre-migration commit".
- **Failure:** the worker stashes, branches or checks out against a misleading premise. If the 3 edits aren't committed, the "pre-migration commit" baseline differs from what's deployed (DB name).
- **Impact:** baseline or env drift; risky stash of real edits.
- **Confidence:** high.
- **Correction:** plan.md Preconditions: "commit the 3 DB-name edits (or record them), then branch". Phase 01 `capture-0-5-baseline`: record `git rev-parse HEAD` in the report.

## L1 (low): `make status` and docs grep miss Makefile dora usage
- **Evidence:** `Makefile:209,212` `docker exec … dora list`. Under 1.2, `dora list` with the redb store also lists finished dataflows (upstream guide) and is not meaningful under `dora run` (no coordinator). The Phase 04 docs-task grep (line 72) excludes the Makefile.
- **Correction:** Phase 04 docs task: add the Makefile to `allowed_files` and the grep, and switch `status` to `docker ps`/healthcheck.

## L2 (low): pybullet_sim metadata-only bump is under-specified
- **Evidence:** `orchestra/pybullet_sim/pyproject.toml:5,9`. `requirements.txt` lacks dora-rs. README:63/389 say `pip install dora-rs` unpinned. `quickstart.sh:24` prints the version but has no ≥3.11 check. Upstream: Python ≥3.11 and numpy is a hard dependency. The Python node API was not reviewed for 1.x changes.
- **Correction:** Phase 03 task: pin `dora-rs>=1.2,<2` in README/quickstart too. Add an Unresolved item "Python node API 1.x diff not reviewed (sim disabled)".

## L3 (low): new 1.2 `Event` variants silently ignored
- **Evidence:** 1.2 adds `NodeFailed`, `InputRecovered`, `NodeRestarted`, `ParamUpdate` and `ParamDeleted`. Repo matches use `_ => {}`.
- **Impact:** no breakage, but upstream-failure signals are dropped (e.g. visual servo keeps the last command).
- **Correction:** Phase 02 note "out of scope; follow-up backlog item".

## L4 (low): Phase 01 baseline task runs a long benchmark but reports only its exit code
- **Evidence:** Phase 01 line 46 verification records only exit code and path. Phase 04 compares FPS/latency at ≤10%.
- **Correction:** `capture-0-5-baseline.acceptance`: record the run duration, camera source and model set so that Phase 04 conditions match.

---

## Unresolved questions
1. Does `--allow-shell-nodes` in 1.2 `dora run` gate `build:` commands too? If so, C1 surfaces as a different error, but the fix is the same.
2. Does the dora 1.2 daemon itself (in-process under `dora run`) also honor a container-wide `ZENOH_CONFIG`? That would make C2 fail even earlier.
3. Is the ARM64 rover image in acceptance scope (Phase 03 Unresolved)? M2 and M3 are worse if the rover builds separately.
4. Should `core.fileMode=false` be set repo-locally to stop recurrence (likely Syncthing or a copy)? Not set; it's the user's call.
5. Has the Python `dora-rs` 1.x node API changed for `pybullet_sim`? Not reviewed.
