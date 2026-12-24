#!/bin/bash
# Bring ~/models/WTM-regions to origin/region-layout without touching its symlinked submodules (the pattern of
# ~/models/WTM-data/split/sync.sh: the files that differ are checked out by path, then HEAD is moved; a hard reset
# would put the submodules' empty directories back in place of the links).
set -euo pipefail
cd "$HOME/models/WTM-regions"
git fetch -q --no-recurse-submodules origin region-layout
T=$(git rev-parse FETCH_HEAD)
files=$(git diff --name-only HEAD "$T" -- . ':!common')
[ -n "$files" ] && git checkout "$T" -- $files
git reset -q --soft "$T"
for s in fmt richdem yaml-cpp; do
  if [ ! -L "common/$s" ]; then rmdir "common/$s" 2>/dev/null || true; ln -s "$HOME/models/WTM/common/$s" "common/$s"; fi
done
git log --oneline -1
