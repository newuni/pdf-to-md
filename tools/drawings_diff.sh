#!/bin/zsh
# Diff the Rust `get_drawings` dump of one PDF against the Python probe.
#
#   rust/tools/drawings_diff.sh 'Back*' 80
#
set -e
cd "$(dirname "$0")/../.."
name="$(ls input/ | grep -m1 -- "$1")"
[[ -n "$name" ]] || { echo "no PDF matches $1" >&2; exit 1; }
( cd rust && DRAWINGS_PDF="$name" cargo test -q --test drawings_dump -- --nocapture 2>/dev/null ) \
  | grep -E '^(input/|  )' > /tmp/rs.txt
docker run --rm --entrypoint python3 -v "$PWD":/repo -w /repo pdf-to-md:full \
  rust/tools/drawings_probe.py "input/$name" 2>/dev/null > /tmp/py.txt
diff -u /tmp/py.txt /tmp/rs.txt | head -"${2:-60}"