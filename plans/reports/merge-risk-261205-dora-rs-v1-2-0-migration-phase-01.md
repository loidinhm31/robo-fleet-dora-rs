# Merge risk: dora-rs 1.2.0 migration, Phase 01 (toolchain and manifests)

Assess-only. No mitigations applied.

## Diff scope
- Mode: working tree vs `origin/main` (`origin/HEAD`), verified commit `3662841`. Merge base `3662841`; HEAD `7a6d04f` + uncommitted changes.
- Phase 01 changes, uncommitted: `rust-toolchain.toml`, `Cargo.toml`, `Cargo.lock`, 9 member `Cargo.toml` files, and untracked plan reports.
- Also in range (already committed on local main, not on origin):
  - `860b90d` fix(media_recorder): `ffmpeg-session.rs`, `session-manager.rs`.
  - `7a6d04f` plan docs plus gleanHub defaults (`Makefile`, `docker/docker-compose.yml`, `rover-kiwi-direct-dataflow.yml`, `README.md`).
  - Neither is Phase 01 work.
- Plan context: `plans/261204-2125-dora-rs-v1-2-0-migration/phase-01-toolchain-and-manifests.md`.

## Visual
```
rust-toolchain.toml   1.88.0 ──▶ 1.100.1
Cargo.toml [ws deps]  dora-node-api 0.5.0 ─▶ 1.2.0 {arrow-v59}
                      dora-core 0.5.0     ─▶ (removed)
members (9 Cargo.toml)
  ├─ web_bridge, arm_controller, dispatcher_keyboard,
  │  rover_controller, sim_interface        − dora-core
  └─ command_parser, orchestra/zenoh_bridge,
     visual_servo_controller, rover/zenoh_bridge  − arrow 53/54
Cargo.lock  860 → 842 pkgs; arrow {53,54} → 59.3.3; zenoh 1.6.2 → 1.10.2
            lz4_flex 0.11.5 → 0.10.0 (pinned by zenoh-transport 1.10.2)
state: workspace does NOT compile until Phase 02 (by design)
```

## Risk card
**Merge risk: high**

**Alignment:** decent 👀
- The Phase 01 diff matches `allowed_files` exactly. Tester check 7 (`git diff --name-only`, exit 0) found no `.rs` or `docker/` edits.
- A PR from this branch to `origin/main` would also carry the unpushed `860b90d` (media_recorder fix) and `7a6d04f`, which are not part of this phase.
- The baseline README (`reports/baseline-0-5/README.txt:7`) records the dora CLI as absent, not 0.5.0. That deviation is user-approved (2026-12-05).

**Impact:** large ⚠️
- It is a dependency and toolchain bump: `Cargo.toml:38`, `rust-toolchain.toml`.
- A transitive zenoh 1.6.2 → 1.10.2 bump changes the cross-machine bridge (`Cargo.lock`, `grep -A1 '^name = "zenoh"$'`). Both machines must move in lockstep.
- The whole workspace fails to build until Phase 02. The Docker subset manifests still pin 0.5.0 and share the lock (review W3).

**Verification:** poor ⚠️
- Manifest checks pass: `cargo metadata --locked` exits 0, and `cargo tree -i` shows only dora-node-api 1.2.0 and arrow-array 59.3.3 (tester report, checks 1–9).
- The baseline is captured (392 passed / 0 failed / 3 ignored, 42 binaries, exit 0).
- Nothing builds or tests the new state. `cargo check` stopped at the `ort` build script because the ORT env wasn't set (tester check 10). A dependency bump needs a compile/test, and Phase 02 is where that happens.
- `cargo audit` was not run (not installed).

**Rollback cost:** low ✅
- The change is uncommitted and manifest-only. `git checkout -- <12 files>` restores 0.5 (`git status --short`).
- There is no data migration (plan.md "Rollback": `~/.dora/coordinator.redb` is inert).

**Error detection:** decent 👀
- A build break is loud, not silent: cargo exits non-zero.
- CI (`.github/workflows/rust-format.yml:17,19`) only runs fmt on 1.88.0. No CI build would catch breakage.
- lz4_flex 0.10.0 is in the RUSTSEC-2026-0041 range (`Cargo.lock:3437`). It is only reachable over compressed zenoh links. `git grep -i compression -- '*.json5'` finds no compression enabled in either `zenoh_config.json5`, and no audit gate exists.

## Evidence table
| Claim | Evidence |
|---|---|
| Scope = allowed files | tester check 7; `git status --short` |
| Single dora/arrow version | `cargo tree --locked -i dora-node-api` / `-i arrow-array`, exit 0 |
| Lock is crates.io-only with checksums | reviewer: 819/819 `registry+crates.io`, no missing checksum |
| No unrelated version churn | tester check 8: 0 changed versions outside the dora-node-api subtree |
| Baseline | `reports/baseline-0-5/tests.txt` 42 `ok` lines; README cargo exit 0 |
| zenoh compression off | `git grep -n -i compression -- '*.json5'`: no match in either bridge config |
| Not compiled | tester check 10: `ort` custom-build failure, ORT env unset |

## Notes
- The high rating is expected for Phase 01 on its own: it is a deliberate non-compiling midpoint. Don't merge or push to `main` until Phase 02 (compile and tests against the baseline) and Phase 03 (Docker/CI) are done.
- Push or settle `860b90d` and `7a6d04f` on `origin/main` separately, so the migration PR only carries migration changes.

## Unresolved questions
- Does the dora 1.2 daemon's own zenoh config enable compression (Phase 04 check)?
- Does lz4_flex `safe-decode` fully mitigate RUSTSEC-2026-0041? Verify with `cargo audit` once it is installed.
