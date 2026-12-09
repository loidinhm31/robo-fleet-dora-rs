#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPT="${PRUNE_SCRIPT:-$REPO_ROOT/scripts/prune-dora-out.sh}"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

passed=0

fail() {
  printf 'FAIL: %s\n' "$*" >&2
  exit 1
}

pass() {
  passed=$((passed + 1))
  printf 'PASS: %s\n' "$1"
}

assert_exists() {
  local path="$1"
  [[ -e "$path" || -L "$path" ]] || fail "expected path to exist: $path"
}

assert_not_exists() {
  local path="$1"
  [[ ! -e "$path" && ! -L "$path" ]] || fail "expected path to be deleted: $path"
}

uuid_for() {
  printf 'abcdef00-0000-4000-8000-%012d' "$1"
}

# Build main fixture
OUT_DIR="$TMP_DIR/out"
mkdir -p "$OUT_DIR"

for i in $(seq 1 12); do
  u="$(uuid_for "$i")"
  mkdir -p "$OUT_DIR/$u"
  printf 'log %d\n' "$i" > "$OUT_DIR/$u/log_node.jsonl"
  ts="$(printf '2026-01-01 00:00:%02d UTC' "$i")"
  touch -d "$ts" "$OUT_DIR/$u/log_node.jsonl"
  touch -d "$ts" "$OUT_DIR/$u"
done

# Non-UUID directory (older than newest N so a broken UUID filter would try to prune it)
mkdir -p "$OUT_DIR/keep-me-not-uuid"
printf 'keep\n' > "$OUT_DIR/keep-me-not-uuid/note.txt"
touch -d '2025-12-31 00:00:00 UTC' "$OUT_DIR/keep-me-not-uuid"

# Regular file with UUID name (older than newest N)
REG_UUID_FILE="$OUT_DIR/$(uuid_for 99)"
printf 'not a directory\n' > "$REG_UUID_FILE"
touch -d '2025-12-31 00:00:00 UTC' "$REG_UUID_FILE"

# External victim and symlink inside out/ with UUID name (older than newest N)
mkdir -p "$TMP_DIR/outside-victim"
printf 'victim\n' > "$TMP_DIR/outside-victim/marker"
touch -d '2025-12-31 00:00:00 UTC' "$TMP_DIR/outside-victim"
SYMLINK_CHILD="$OUT_DIR/$(uuid_for 0)"
ln -s "$TMP_DIR/outside-victim" "$SYMLINK_CHILD"
touch -h -d '2025-12-31 00:00:00 UTC' "$SYMLINK_CHILD"

# Empty dir, symlinked target, dangling symlink, and symlink-plus-dotdot jump
mkdir -p "$TMP_DIR/empty-out" "$TMP_DIR/jump-base"
ln -s "$OUT_DIR" "$TMP_DIR/symlink-out"
ln -s "$TMP_DIR/does-not-exist" "$TMP_DIR/dangling-out"
ln -s "$OUT_DIR/keep-me-not-uuid" "$TMP_DIR/jump-base/via-link"

# Stub dora binary reporting oldest UUID (0001) in UPPERCASE
FAKE_DORA="$TMP_DIR/fake-dora"
cat > "$FAKE_DORA" <<'EOF'
#!/usr/bin/env bash
if [[ "${1:-}" == "list" && "${2:-}" == "--status" && "${3:-}" == "running" && "${4:-}" == "-q" ]]; then
  printf 'ABCDEF00-0000-4000-8000-000000000001\n'
  exit 0
fi
exit 1
EOF
chmod +x "$FAKE_DORA"

# 1. Invalid --keep values must exit non-zero
for bad_keep in 0 -1 abc ""; do
  if DORA_BIN="$FAKE_DORA" "$SCRIPT" --keep "$bad_keep" "$OUT_DIR" >"$TMP_DIR/bad-keep.log" 2>&1; then
    fail "expected --keep '$bad_keep' to fail"
  fi
done
if DORA_BIN="$FAKE_DORA" "$SCRIPT" --keep >"$TMP_DIR/bad-keep-missing.log" 2>&1; then
  fail "expected bare --keep to fail"
fi
pass "invalid --keep rejected"

# 2. --dry-run must exit 0 and delete nothing
dry_out="$(DORA_BIN="$FAKE_DORA" "$SCRIPT" --keep 5 --dry-run "$OUT_DIR")"
printf '%s\n' "$dry_out" | grep -q '^\[dry-run\] prune ' || fail "expected [dry-run] output"
for i in $(seq 1 12); do
  assert_exists "$OUT_DIR/$(uuid_for "$i")"
done
assert_exists "$OUT_DIR/keep-me-not-uuid/note.txt"
assert_exists "$REG_UUID_FILE"
assert_exists "$SYMLINK_CHILD"
assert_exists "$TMP_DIR/outside-victim/marker"
pass "--dry-run deletes nothing"

# 3. Real prune on temp fixture: keep newest 5 (0008..0012) + running oldest (0001)
prune_out="$(DORA_BIN="$FAKE_DORA" "$SCRIPT" --keep 5 "$OUT_DIR")"
printf '%s\n' "$prune_out" | grep -q 'kept=5 skipped_running=1 pruned=6 dry_run=0' \
  || fail "unexpected prune summary: $prune_out"

for i in $(seq 8 12); do
  assert_exists "$OUT_DIR/$(uuid_for "$i")"
done
assert_exists "$OUT_DIR/$(uuid_for 1)"
for i in $(seq 2 7); do
  assert_not_exists "$OUT_DIR/$(uuid_for "$i")"
done
assert_exists "$OUT_DIR/keep-me-not-uuid/note.txt"
assert_exists "$REG_UUID_FILE"
assert_exists "$SYMLINK_CHILD"
assert_exists "$TMP_DIR/outside-victim/marker"
pass "newest-5 + running-UUID + non-UUID + symlink/file preservation"

# 4. Empty directory (including trailing slash/dot spelling) exits 0 without pipefail errors
for empty_target in "$TMP_DIR/empty-out" "$TMP_DIR/empty-out//" "$TMP_DIR/empty-out/."; do
  empty_out="$(DORA_BIN="$FAKE_DORA" "$SCRIPT" --keep 5 "$empty_target")"
  printf '%s\n' "$empty_out" | grep -q 'kept=0 skipped_running=0 pruned=0 dry_run=0' \
    || fail "unexpected empty-out summary for '$empty_target': $empty_out"
done
pass "empty directory handled cleanly"

# 5. Symlinked targets (all trailing slash/dot/.. spellings) and regular files must fail safely
for bad_target in \
  "$TMP_DIR/symlink-out" \
  "$TMP_DIR/symlink-out/" \
  "$TMP_DIR/symlink-out//" \
  "$TMP_DIR/symlink-out///" \
  "$TMP_DIR/symlink-out/." \
  "$TMP_DIR/symlink-out/./" \
  "$TMP_DIR/symlink-out//." \
  "$TMP_DIR/symlink-out/.//./" \
  "$TMP_DIR/symlink-out/keep-me-not-uuid/.." \
  "$TMP_DIR/jump-base/via-link/.." \
  "$TMP_DIR/dangling-out" \
  "$TMP_DIR/dangling-out//" \
  "$TMP_DIR/dangling-out/." \
  "$REG_UUID_FILE" \
  "$REG_UUID_FILE/"; do
  if DORA_BIN="$FAKE_DORA" "$SCRIPT" --keep 1 "$bad_target" >"$TMP_DIR/bad-target.log" 2>&1; then
    fail "expected non-dir/symlink target '$bad_target' to fail"
  fi
  grep -q 'not a symlink or file' "$TMP_DIR/bad-target.log" \
    || fail "expected symlink/file rejection for '$bad_target', got: $(cat "$TMP_DIR/bad-target.log")"
done
# Verify rejected symlink targets did not touch real OUT_DIR
for i in 1 8 9 10 11 12; do
  assert_exists "$OUT_DIR/$(uuid_for "$i")"
done
pass "symlinked and non-directory targets rejected without touching real dir"

# 6. Nonexistent directory exits 0 cleanly
missing_out="$(DORA_BIN="$FAKE_DORA" "$SCRIPT" --keep 5 "$TMP_DIR/missing-out")"
printf '%s\n' "$missing_out" | grep -q 'status=missing' || fail "expected status=missing: $missing_out"
pass "nonexistent directory skipped cleanly"

# 7. Unavailable dora fallback still prunes safely keeping newest N
FALLBACK_DIR="$TMP_DIR/out-fallback"
mkdir -p "$FALLBACK_DIR"
for i in $(seq 1 4); do
  u="$(uuid_for "$i")"
  mkdir -p "$FALLBACK_DIR/$u"
  touch -d "$(printf '2026-01-01 00:00:%02d UTC' "$i")" "$FALLBACK_DIR/$u"
done
fallback_out="$(DORA_BIN=/nonexistent/dora "$SCRIPT" --keep 2 "$FALLBACK_DIR")"
printf '%s\n' "$fallback_out" | grep -q 'kept=2 skipped_running=0 pruned=2 dry_run=0' \
  || fail "unexpected fallback summary: $fallback_out"
assert_not_exists "$FALLBACK_DIR/$(uuid_for 1)"
assert_not_exists "$FALLBACK_DIR/$(uuid_for 2)"
assert_exists "$FALLBACK_DIR/$(uuid_for 3)"
assert_exists "$FALLBACK_DIR/$(uuid_for 4)"
pass "unavailable dora fallback prunes safely"

# 8. Protected directories (/ and repo root) must be refused (always --dry-run)
for protected_target in "/" "///" "/./" "$REPO_ROOT" "$REPO_ROOT/" "$REPO_ROOT//" "$REPO_ROOT/."; do
  if DORA_BIN="$FAKE_DORA" "$SCRIPT" --keep 1 --dry-run "$protected_target" >"$TMP_DIR/protected.log" 2>&1; then
    fail "expected protected target '$protected_target' to fail"
  fi
  grep -q 'refusing to prune protected directory' "$TMP_DIR/protected.log" \
    || fail "expected protected-dir error for '$protected_target', got: $(cat "$TMP_DIR/protected.log")"
done
pass "protected directories (/ and repo root) refused"

printf 'All %d prune-dora-out self-tests passed\n' "$passed"
