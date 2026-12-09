# Phase 04: Dora `out/<uuid>/` Log Pruning (F4)

## Context Links

- Overview: [plan.md](./plan.md)
- Brainstorm report: `plans/reports/brainstorm-261207-2334-deep-sleep-power-mode.md` (§15 SE11, §20.2)
- Source evidence:
  - `.gitignore` (line 17: `**/out` already ignored)
  - `Makefile` (lines 7–10 `.PHONY`, lines 59–61 Cleanup help, lines 215–223 Cleanup targets)
  - `scripts/benchmark-audio-video-stream-test.sh` (existing bash self-test pattern using `mktemp -d` + `trap`)
  - `dora-cli-1.2.0/src/command/list.rs` (lines 38–49, 185–189: `dora list --status running -q` prints one running dataflow UUID per line)

## Overview

- **Priority**: P1 (Prevents unbounded disk growth under `rover-kiwi/out` [currently 1.7 GiB / 35 runs] and `orchestra/out` [60 MiB / 34 runs] before standby cycling starts)
- **Status**: Done — 2026-12-09
- **Effort**: 1.5h
- **Goal**: Add safe, UUID-scoped `scripts/prune-dora-out.sh` with `--keep N`, `--dry-run`, running-dataflow protection, and realpath containment; add fixture self-test `scripts/tests/prune-dora-out-test.sh`; wire `make prune-dora-logs`.

## Key Insights

- `dora clean` removes coordinator store rows only and never deletes `out/<uuid>/log_<node>.jsonl` directories (SE11).
- `dora list --status running -q` outputs one UUID per line in Dora 1.2.0 (`dora-cli-1.2.0/src/command/list.rs:38–49`). Allowing a `DORA_BIN` env override (default `dora`) lets unit tests deterministically verify active-UUID skipping without a live daemon.
- GNU Make intercepts `--dry-run` / `-n` itself, so the Makefile target should expose `KEEP ?= 10` and `DRY_RUN ?= ` (e.g., `DRY_RUN=1 make prune-dora-logs KEEP=10`) while the script itself supports `--dry-run` directly.

## Requirements

- `scripts/prune-dora-out.sh` (`#!/usr/bin/env bash`, `set -euo pipefail`, no `set -x`, executable `chmod +x`):
  - Flags: `--keep N` (default `10`; reject `N < 1` or non-integer with exit code `2`), `--dry-run`, `-h`/`--help`.
  - Positional args: target `out` directories; defaults to `<repo-root>/rover-kiwi/out` and `<repo-root>/orchestra/out` when omitted. Missing directories are skipped cleanly (exit 0).
  - Scope: ONLY direct child directories (`! -L` and `-d`, never following symlinks) whose basename matches strict UUID regex `^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$`.
  - Retention: Keep the newest `N` matching UUID directories by mtime (`LC_ALL=C sort -rn`); additionally skip any UUID reported by `"${DORA_BIN:-dora}" list --status running -q 2>/dev/null || true`, comparing lowercased UUIDs (`${uuid,,}`) on both sides (graceful fallback to newest-`N` only when `dora` is absent or daemon stopped).
  - Containment guard before `rm -rf --`: require BOTH `[ -d "$target" ] && [ ! -L "$target" ]` AND `out_real="$(realpath -e -- "$target")"` with `out_real != "/"` and `out_real != "$REPO_ROOT"`; for each child assert `[[ ! -L "$child" ]]`, `child_real="$(realpath -e -- "$child")"`, `[[ "$child_real" == "$out_real/$name" ]]`, and `[[ "$name" =~ $UUID_REGEX ]]`.
  - Empty-dir & `pipefail` safety: filter `UUID_REGEX` inside a bash `while IFS= read -r` loop (never pipe through `grep` under `set -euo pipefail`, which exits 1 on zero matches).
- `scripts/tests/prune-dora-out-test.sh` (`#!/usr/bin/env bash`, `set -euo pipefail`, executable `chmod +x`):
  - Temp fixture (`mktemp -d` + `trap` cleanup) with aged fake UUID dirs (`touch -d`), a non-UUID dir, a UUID-named regular file, a UUID-named symlink pointing outside `out/`, and a stub `DORA_BIN` reporting the oldest UUID as running.
- `Makefile`: add `prune-dora-logs` target (`KEEP ?= 10`, `DRY_RUN ?= `) to `.PHONY`, `help`, and Cleanup section.
- **Docker handoff (not wired here)**: Container `/tmp/out` is container-ephemeral; the downstream standby `power-service` plan will call log pruning before each `dora start`.

## Architecture & Non-Goals

- Pure bash using standard Linux coreutils (`realpath`, `find`, `sort`, `rm`); zero Python/jq dependency.
- **Non-goals**: Do not modify Docker entrypoints or Dockerfiles; do not run pruning on real `rover-kiwi/out` or `orchestra/out` during authoring (deferred to approval-gated Phase 06).

## Related Code Files

- **Create**: `scripts/prune-dora-out.sh`
- **Create**: `scripts/tests/prune-dora-out-test.sh`
- **Modify**: `Makefile`

## Implementation Steps

### `dora-out-log-pruning`

1. Create `scripts/prune-dora-out.sh` (`chmod +x`):
   - `#!/usr/bin/env bash` and `set -euo pipefail` (no `set -x`, never read `.env`).
   - Parse `--keep N` (validate `[[ "$keep" =~ ^[1-9][0-9]*$ ]]`, else print usage to stderr and exit 2), `--dry-run`, `--`, `-h|--help`, and positional dirs.
   - Resolve `REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"`; default targets `("$REPO_ROOT/rover-kiwi/out" "$REPO_ROOT/orchestra/out")` if no positional dirs supplied.
   - Collect active UUIDs via `"${DORA_BIN:-dora}" list --status running -q 2>/dev/null || true` inside a bash `while IFS= read -r line` loop (no `grep` under `pipefail`), storing lowercased `${line,,}` keys matching `UUID_REGEX` in `declare -A running_uuids=()`.
   - For each target dir:
     - If `[ ! -e "$target" ] && [ ! -L "$target" ]`: print info skip and continue.
     - Require BOTH `[ -d "$target" ] && [ ! -L "$target" ]` (reject symlinked or non-directory targets with non-zero exit) AND `out_real="$(realpath -e -- "$target")"` with `[[ "$out_real" != "/" && "$out_real" != "$REPO_ROOT" ]]`.
     - Enumerate direct real subdirectories with `LC_ALL=C`: `while IFS= read -r _mtime name; do [[ "$name" =~ $UUID_REGEX ]] || continue; ...; done < <(find "$out_real" -maxdepth 1 -mindepth 1 -type d -printf '%T@ %f\n' | LC_ALL=C sort -rn)` (no `grep` pipe; empty `out/` yields zero iterations and exits 0).
     - Iterate sorted newest-first: first `N` entries are kept; for entries beyond `N`:
       - Lowercase `uuid_lc="${name,,}"`; if `[[ -n "${running_uuids[$uuid_lc]+x}" ]]`, increment `skipped_running` and continue.
       - Verify containment: `child="$out_real/$name"`, `[[ ! -L "$child" ]]`, `child_real="$(realpath -e -- "$child")"`, `[[ "$child_real" == "$out_real/$name" ]]`, `[[ "$name" =~ $UUID_REGEX ]]`. Abort with non-zero exit if any guard fails.
       - If `dry_run == 1`, print `[dry-run] prune $child_real`; else `rm -rf -- "$child_real"`.
     - Print per-dir summary: `out_dir=<path> kept=<k> skipped_running=<r> pruned=<p> dry_run=<0|1>`.
2. Create `scripts/tests/prune-dora-out-test.sh` (`chmod +x`):
   - Set up `TMP_DIR=$(mktemp -d)` + `trap 'rm -rf "$TMP_DIR"' EXIT`.
   - Create `$TMP_DIR/out` with:
     - 12 fake UUID directories (`abcdef00-0000-4000-8000-000000000001` .. `0012`) with strictly increasing mtimes via `touch -d "2026-01-01 00:00:XX UTC"`.
     - Non-UUID dir `$TMP_DIR/out/keep-me-not-uuid`.
     - Regular file with UUID name `$TMP_DIR/out/abcdef00-0000-4000-8000-000000000099`.
     - External victim dir `$TMP_DIR/outside-victim/marker` and symlink `$TMP_DIR/out/abcdef00-0000-4000-8000-000000000000 -> $TMP_DIR/outside-victim`.
     - Empty directory `$TMP_DIR/empty-out` and symlinked target `$TMP_DIR/symlink-out -> $TMP_DIR/out`.
     - Stub executable `$TMP_DIR/fake-dora` echoing UPPERCASE `ABCDEF00-0000-4000-8000-000000000001` (oldest UUID) for `list --status running -q`.
   - Assert:
     - `--keep 0`, `--keep -1`, `--keep abc` exit non-zero.
     - `DORA_BIN="$TMP_DIR/fake-dora" "$SCRIPT" --keep 5 --dry-run "$TMP_DIR/out"` exits 0 and deletes nothing (all 12 UUID dirs remain).
     - `DORA_BIN="$TMP_DIR/fake-dora" "$SCRIPT" --keep 5 "$TMP_DIR/out"` keeps newest 5 (`0008`..`0012`), keeps running oldest (`0001`, proving uppercase/lowercase UUID matching), keeps `keep-me-not-uuid`, keeps regular UUID file, keeps `$TMP_DIR/outside-victim/marker`, and deletes `0002`..`0007` (exact count 6).
     - Empty directory `$TMP_DIR/empty-out` exits 0 without `pipefail` errors.
     - Symlinked target `$TMP_DIR/symlink-out` exits non-zero and leaves `$TMP_DIR/out` untouched.
     - Running against nonexistent `$TMP_DIR/missing-out` exits 0.
     - Running with `DORA_BIN=/nonexistent/dora` (unavailable dora fallback) still prunes safely keeping newest `N`.
3. Update `Makefile`:
   - Add `prune-dora-logs` to `.PHONY` (lines 7–10).
   - Add help entry under Cleanup (lines 59–61):
     `make prune-dora-logs [KEEP=10] [DRY_RUN=1] - Prune old Dora out/<uuid>/ run logs`
   - Add target under Cleanup section (lines 215–223):
     ```makefile
     KEEP ?= 10
     DRY_RUN ?=
     prune-dora-logs:
     	@./scripts/prune-dora-out.sh --keep "$(KEEP)" $(if $(filter 1 true yes,$(DRY_RUN)),--dry-run,)
     ```

## Todo List

```evcrate-tasks
[
  {
    "id": "dora-out-log-pruning",
    "title": "Add UUID-scoped Dora out/ log pruning script, self-test fixture, and Makefile target",
    "blocked_by": [],
    "allowed_files": [
      "scripts/prune-dora-out.sh",
      "scripts/tests/prune-dora-out-test.sh",
      "Makefile"
    ],
    "constraints": [
      "Strict bash safety: set -euo pipefail, no set -x, never read .env; filter UUIDs in bash while-read (no grep under pipefail) and use LC_ALL=C for sort.",
      "Require BOTH [ -d ] && [ ! -L ] AND realpath -e containment (rejecting / and repo root) on targets, and only delete direct real subdirectories matching strict UUID regex with case-insensitive (lowercased) running-UUID comparison.",
      "Reject --keep < 1 or non-integer values with non-zero exit.",
      "Do not wire into Docker entrypoints/Dockerfiles in this plan (handed off to standby power-service plan).",
      "Approval-gated verification: do not execute test or pruning commands without explicit user approval."
    ],
    "acceptance": [
      "scripts/prune-dora-out.sh supports --keep N (default 10), --dry-run, positional out dirs (default rover-kiwi/out orchestra/out), LC_ALL=C mtime sorting, and lowercased running-UUID skipping via dora list --status running -q with graceful fallback.",
      "scripts/tests/prune-dora-out-test.sh validates invalid --keep rejection, --dry-run no-op, mtime newest-N retention, uppercase running-UUID preservation, empty out/ handling, symlinked target rejection, non-UUID dir preservation, child symlink non-traversal, and unavailable-dora fallback.",
      "Makefile exposes prune-dora-logs with KEEP ?= 10 and DRY_RUN ?= support and documents it in make help."
    ],
    "verification": [
      "Approval-gated: bash -n scripts/prune-dora-out.sh scripts/tests/prune-dora-out-test.sh",
      "Approval-gated: bash scripts/tests/prune-dora-out-test.sh",
      "Approval-gated (Phase 06 runtime acceptance): confirm dora list --status running -q on host, run DRY_RUN=1 make prune-dora-logs KEEP=10, then real make prune-dora-logs KEEP=10 and verify <=10 UUID dirs remain per out/."
    ]
  }
]
```

- [x] <!-- evcrate-task:dora-out-log-pruning --> Add UUID-scoped Dora out/ log pruning script, self-test fixture, and Makefile target

## Success Criteria

- Fixture self-test passes with 0 failures and proves containment, symlink safety, non-UUID preservation, and running-UUID protection.
- Host dry-run + real run (Phase 06) reduces `rover-kiwi/out` and `orchestra/out` to `<= 10` run dirs without touching running dataflows.

## Risk Assessment & Security Considerations

- **Destructive `rm -rf`**: Multi-layered defense — strict UUID basename regex, `! -L` (no symlink follow), `realpath -e` prefix containment check, root/repo-root refusal, `--keep >= 1`, and `--dry-run`.
- **Dora CLI flag drift**: Verified `dora list --status running -q` in `dora-cli-1.2.0/src/command/list.rs:38–49`; confirm live output during Phase 06 runtime check.
- **Rollback**: Remove `scripts/prune-dora-out.sh`, `scripts/tests/prune-dora-out-test.sh`, and revert `Makefile` hunk.

## Next Steps

- Unblocks Phase 06 (`docs-priority-and-log-pruning` and `runtime-acceptance-verification`).
- Downstream standby `power-service` plan will invoke `prune-dora-out.sh` (or equivalent Rust helper) before each `dora start`.
