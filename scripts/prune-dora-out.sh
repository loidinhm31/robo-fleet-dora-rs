#!/usr/bin/env bash
set -euo pipefail

UUID_REGEX='^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$'
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT_REAL="$(realpath -e -- "$REPO_ROOT")"

usage() {
  cat <<'EOF'
Usage: prune-dora-out.sh [--keep N] [--dry-run] [-h|--help] [OUT_DIR ...]

Prune old Dora out/<uuid>/ run log directories while preserving:
  - the newest N UUID run directories (default: 10, minimum: 1)
  - any UUID currently reported by `dora list --status running -q`
  - non-UUID directories, regular files, and symlinks

Defaults to <repo-root>/rover-kiwi/out and <repo-root>/orchestra/out when no
OUT_DIR arguments are given.
EOF
}

keep=10
dry_run=0
targets=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --keep)
      if [[ $# -lt 2 ]]; then
        printf 'Error: --keep requires a positive integer argument\n' >&2
        usage >&2
        exit 2
      fi
      keep="$2"
      shift 2
      ;;
    --keep=*)
      keep="${1#--keep=}"
      shift
      ;;
    --dry-run)
      dry_run=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      targets+=("$@")
      break
      ;;
    -*)
      printf 'Error: unknown option: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
    *)
      targets+=("$1")
      shift
      ;;
  esac
done

if [[ ! "$keep" =~ ^[1-9][0-9]*$ ]]; then
  printf 'Error: --keep must be a positive integer >= 1 (got: %q)\n' "$keep" >&2
  usage >&2
  exit 2
fi

if [[ ${#targets[@]} -eq 0 ]]; then
  targets=("$REPO_ROOT/rover-kiwi/out" "$REPO_ROOT/orchestra/out")
fi

# Collect running dataflow UUIDs (lowercased). Graceful fallback if dora is absent or stopped.
declare -A running_uuids=()
while IFS= read -r line; do
  line="${line#"${line%%[![:space:]]*}"}"
  line="${line%"${line##*[![:space:]]}"}"
  if [[ "$line" =~ $UUID_REGEX ]]; then
    running_uuids["${line,,}"]=1
  fi
done < <("${DORA_BIN:-dora}" list --status running -q 2>/dev/null || true)

for target in "${targets[@]}"; do
  if [[ -z "$target" ]]; then
    printf 'Error: empty target directory path\n' >&2
    exit 2
  fi

  # Normalize lexically without following symlinks so trailing slashes, '/.',
  # and 'link/sub/..' collapse to the symlink itself before -L / type checks.
  logical_target="$(realpath -m -s -- "$target")"

  if [[ -L "$logical_target" || ( -e "$logical_target" && ! -d "$logical_target" ) ]]; then
    printf 'Error: target must be a real directory, not a symlink or file: %s\n' "$target" >&2
    exit 1
  fi

  if [[ ! -e "$target" ]]; then
    printf 'out_dir=%s kept=0 skipped_running=0 pruned=0 dry_run=%d status=missing\n' "$target" "$dry_run"
    continue
  fi

  if [[ ! -d "$target" ]]; then
    printf 'Error: target must be a real directory, not a symlink or file: %s\n' "$target" >&2
    exit 1
  fi

  out_real="$(realpath -e -- "$target")"
  if [[ "$logical_target" != "/" ]]; then
    parent_dir="${logical_target%/*}"
    [[ -n "$parent_dir" ]] || parent_dir="/"
    base_name="${logical_target##*/}"
    parent_real="$(realpath -e -- "$parent_dir" 2>/dev/null || true)"
    if [[ -z "$parent_real" || "$out_real" != "${parent_real%/}/$base_name" ]]; then
      printf 'Error: target must be a real directory, not a symlink or file: %s\n' "$target" >&2
      exit 1
    fi
  fi

  if [[ "$out_real" == "/" || "$out_real" == "$REPO_ROOT" || "$out_real" == "$REPO_ROOT_REAL" ]]; then
    printf 'Error: refusing to prune protected directory: %s\n' "$out_real" >&2
    exit 1
  fi

  uuids=()
  while IFS=' ' read -r _mtime name; do
    [[ "$name" =~ $UUID_REGEX ]] || continue
    uuids+=("$name")
  done < <(find "$out_real" -maxdepth 1 -mindepth 1 -type d -printf '%T@ %f\n' | LC_ALL=C sort -rn)

  kept=0
  skipped_running=0
  pruned=0
  idx=0

  for name in "${uuids[@]+"${uuids[@]}"}"; do
    if (( idx < keep )); then
      kept=$((kept + 1))
      idx=$((idx + 1))
      continue
    fi
    idx=$((idx + 1))

    uuid_lc="${name,,}"
    if [[ -n "${running_uuids[$uuid_lc]+x}" ]]; then
      skipped_running=$((skipped_running + 1))
      continue
    fi

    child="$out_real/$name"
    if [[ -L "$child" || ! -d "$child" ]]; then
      printf 'Error: child guard failed (symlink or non-directory): %s\n' "$child" >&2
      exit 1
    fi
    child_real="$(realpath -e -- "$child")"
    if [[ "$child_real" != "$out_real/$name" ]]; then
      printf 'Error: containment guard failed: %s != %s/%s\n' "$child_real" "$out_real" "$name" >&2
      exit 1
    fi
    if [[ ! "$name" =~ $UUID_REGEX ]]; then
      printf 'Error: UUID guard failed: %s\n' "$name" >&2
      exit 1
    fi

    if (( dry_run == 1 )); then
      printf '[dry-run] prune %s\n' "$child_real"
    else
      rm -rf -- "$child_real"
    fi
    pruned=$((pruned + 1))
  done

  printf 'out_dir=%s kept=%d skipped_running=%d pruned=%d dry_run=%d\n' \
    "$out_real" "$kept" "$skipped_running" "$pruned" "$dry_run"
done
