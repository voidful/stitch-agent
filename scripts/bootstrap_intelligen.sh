#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INTELLIGEN_DIR="${INTELLIGEN_DIR:-$ROOT_DIR/IntelliGen}"
INTELLIGEN_REPO="${INTELLIGEN_REPO:-https://github.com/andybi7676/IntelliGen.git}"
INTELLIGEN_COMMIT="${INTELLIGEN_COMMIT:-6a8e2692bd7a88e7389fa15e14633d904fa64f2c}"
PATCH_FILE="$ROOT_DIR/patches/intelligen-transformers5-unit-decoder.patch"

if [[ ! -d "$INTELLIGEN_DIR/.git" ]]; then
  git clone "$INTELLIGEN_REPO" "$INTELLIGEN_DIR"
fi

git -C "$INTELLIGEN_DIR" fetch origin "$INTELLIGEN_COMMIT"
git -C "$INTELLIGEN_DIR" checkout --detach "$INTELLIGEN_COMMIT"

if git -C "$INTELLIGEN_DIR" apply --check "$PATCH_FILE" 2>/dev/null; then
  git -C "$INTELLIGEN_DIR" apply "$PATCH_FILE"
elif git -C "$INTELLIGEN_DIR" apply --reverse --check "$PATCH_FILE" 2>/dev/null; then
  printf 'IntelliGen compatibility patch is already applied.\n'
else
  printf 'Cannot apply %s cleanly; inspect IntelliGen local changes.\n' "$PATCH_FILE" >&2
  exit 1
fi

printf 'IntelliGen is ready at %s (%s).\n' "$INTELLIGEN_DIR" "$INTELLIGEN_COMMIT"
