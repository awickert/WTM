#!/usr/bin/env bash
# Query what the test suites ASSUME. See tests/ASSUMES_VOCABULARY.md.
#
#   assumes.sh                 list every suite and its declared assumptions
#   assumes.sh <tag>           list the suites whose checks depend on <tag>
#   assumes.sh --undeclared    list suites with no ASSUMES line (these are GAPS)
#
# WHY: so "I changed X, which tests depend on X?" is a lookup and not a memory exercise. A change
# verified against tests that assume nothing related has not been verified.
set -uo pipefail
cd "$(dirname "$0")"

decl() {  # suite -> its ASSUMES tags, or empty
    # strip any trailing "(note)" so the LAST tag is not glued to it -- that bug hid most of the set
    sed -n 's/^# *ASSUMES: *//p' "$1/run.sh" 2>/dev/null | head -1 | sed 's/[(].*//'
}

case "${1:-}" in
  --undeclared)
    n=0
    for d in */; do s=${d%/}; [ -f "$s/run.sh" ] || continue
        [ -z "$(decl "$s")" ] && { echo "  UNDECLARED  $s"; n=$((n+1)); }
    done
    echo "$n suites carry no ASSUMES line -- each is a gap in the change->test lookup, not a pass."
    ;;
  "")
    for d in */; do s=${d%/}; [ -f "$s/run.sh" ] || continue
        printf "  %-24s %s\n" "$s" "$(decl "$s")"
    done
    ;;
  *)
    tag="$1"; hits=0
    for d in */; do s=${d%/}; [ -f "$s/run.sh" ] || continue
        case ",$(decl "$s" | tr -d ' ')," in *",$tag,"*) echo "  $s"; hits=$((hits+1));; esac
    done
    echo "$hits suites depend on '$tag'."
    if [ "$hits" -eq 0 ]; then
      echo "  NOTE: zero hits may mean nothing tests it, OR that the declarations are incomplete -- check assumes.sh --undeclared."
    fi
    ;;
esac
