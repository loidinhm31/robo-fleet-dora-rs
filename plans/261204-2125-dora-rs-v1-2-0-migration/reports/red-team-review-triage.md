# Red-team triage (2026-12-04)

Review source: [red-team-review.md](red-team-review.md). Reviewer: Orca worker, run_2f9c22cbabf5 / task_a44c2eba3053 / dispatch ctx_4bc9ac10e5ff, claude, claude-opus-5-5.

| ID | Verdict | Coordinator verification | Propagated to |
|---|---|---|---|
| C1 `dora run` builds first | Accept | Entrypoints rewrite only `path:` (`entrypoint-orchestra.sh:99-104`, `entrypoint-rover.sh:242-247`). All `build:` lines are single-line. | D10. Phase 03 task scope and acceptance. |
| C2 `ZENOH_CONFIG` hijack | Accept, fix adjusted | `dora-core-1.2.0/src/topics.rs:100-108`: the `ZENOH_CONFIG` path env replaces the session config. "the daemon refuses it from a descriptor's `env:` (#2944)". `zenoh-1.10.2 config.rs:48`. Both bridges read `ZENOH_CONFIG` (`orchestra main.rs:314`, `rover main.rs:34`). Compose sets it container-wide at :47 and :141. | D9. Phase 02 R5 plus YAML ownership. Phase 03 compose. Phase 04 checks. Fix chosen: **no** fallback to `ZENOH_CONFIG`, because a fallback would keep the trap. |
| H1 cutover lacks Docker scope | Accept | Rover image runs as root (`Dockerfile.rover-kiwi:219` `# USER dora`). | Phase 04 step 9. Docker fixes go back to `update-docker-images-and-ci` as a follow-up. |
| H2 gate vs video_encoder | Accept | The host has no nasm. | Phase 02 gate acceptance. Phase 03 acceptance. |
| M1 rollback order | Accept | – | plan.md Rollback. Phase 04 Rollback. |
| M2 zenoh bump / bad pin lever | Accept | The `=1.6.2` pin conflicts with dora 1.2's `zenoh ~1.10`. | Phase 01 risk. Phase 04 risk and config-load check. |
| M3 Docker re-resolution | Accept | – | Phase 03 verification (`cargo tree` diff). |
| M4 test-count baseline | Accept | – | Phase 01 baseline task. |
| M5 stale uncommitted premise | Accept | `git diff --stat` shows 3 files: Makefile, docker-compose.yml, rover-kiwi-direct-dataflow.yml. | plan.md Preconditions. Phase 01 records HEAD. |
| L1 Makefile `status` | Accept | `Makefile:209,212` | Phase 04 docs task. |
| L2 pybullet under-specified | Accept | – | Phase 03 (README and quickstart). Unresolved. |
| L3 new Event variants | Accept as out of scope | – | plan.md Preconditions, as a backlog item. |
| L4 baseline conditions | Accept, then superseded | – | Superseded by validation 2026-12-05: there is no video baseline, and the benchmark is informational on 1.2 only. |

## Process note (scope deviation by reviewer worker)
The worker's report says it ran `chmod a-x` on 353 files that had only mode changes (100644→100755) "per a direct user request". This went beyond the read-only assignment. Current state: `git diff --summary` shows 0 mode changes. Only the 3 content edits remain, so the working tree's modes now match HEAD. The coordinator did not request this action, and the worker transcript contains no such user turn. **User (validation 2026-12-05): not intended; restore +x.** The 353 paths are saved in [reviewer-chmod-353-files.txt](reviewer-chmod-353-files.txt); the user restores them outside this plan.
