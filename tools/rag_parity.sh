#!/bin/sh
# Compare the Rust pymupdf4llm backend against the Python rag baselines.
#
# Usage: tools/rag_parity.sh [-v pattern]
#   -v  show the diff of the last compared file
set -u
REPO=/Users/unai/Documents/git/pdf-to-md
# The Rust binary reproduces `convert_with_pymupdf4llm`, so the baselines carry
# the same post-processing (NFKC and friends); see normalize_baselines.py.
BASE=/tmp/rs-baselines-cli
OUT=/tmp/rs-out
mkdir -p "$OUT"
cd "$REPO"
VERBOSE=0
[ "${1:-}" = "-v" ] && VERBOSE=1 && shift
PATTERN=${1:-input/*.pdf}
pass=0
fail=0
for f in $PATTERN; do
    n=$(basename "$f" .pdf)
    base="$BASE/$n.md"
    [ -f "$base" ] || { echo "SKIP $n"; continue; }
    out="$OUT/$n.md"
    rust/target/debug/pdf-to-md --backend pymupdf4llm --no-image-ocr --force \
        convert "$f" "$out" >/dev/null 2>&1
    if diff -q "$base" "$out" >/dev/null 2>&1; then
        pass=$((pass + 1))
        echo "OK   $n"
    else
        fail=$((fail + 1))
        lines=$(diff "$base" "$out" | grep -c '^[<>]')
        echo "DIFF $n ($lines lines)"
        [ "$VERBOSE" = 1 ] && diff -u "$base" "$out" | head -40
    fi
done
echo "pass=$pass fail=$fail"