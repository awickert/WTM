#!/bin/bash
# cell_profile_report.sh <profile dir> : the reports agate_cell_profile.sbatch's first ones could not give (results.txt,
# section 62). perf demangles FormFunctionLocal._omp_fn.0 and ._omp_fn.1 to the same name, so the symbols are listed
# MANGLED here; then, for each of FormFunctionLocal's functions, its source lines by share of its samples (srcline,
# inlined code at the line it was inlined from and at its own) and its annotated instructions. Run it in a job.
set -uo pipefail
d=$1
perf report -i "$d/flat.perf" --no-children --no-demangle --sort dso,sym --stdio --percent-limit 0.01 2> /dev/null > "$d/flat_symbols_mangled.txt"
grep -v '^#' "$d/flat_symbols_mangled.txt" | grep -v '^$' | head -60 | sed 's/^/CELLREP symbols /' | cut -c1-200
for f in $(grep -o '_ZN19FanDarcyGroundwater17FormFunctionLocal[A-Za-z0-9_.]*' "$d/flat_symbols_mangled.txt" | sort -u); do
  perf report -i "$d/flat.perf" --no-children --no-demangle --symbols="$f" --sort srcline --stdio --percent-limit 0.05 2> /dev/null > "$d/lines_$f.txt"
  perf annotate -i "$d/flat.perf" --stdio --no-demangle "$f" 2> /dev/null > "$d/annotate_$f.txt"
  echo "CELLREP $f: $(grep -v '^#' "$d/lines_$f.txt" | grep -c .) source lines, $(wc -l < "$d/annotate_$f.txt") annotate lines"
done
if [ -f "$d/graph.perf" ]; then
  perf report -i "$d/graph.perf" --children --no-demangle --sort sym --stdio -g none --percent-limit 0.3 2> /dev/null > "$d/graph_children_mangled.txt"
  # the libm functions and who calls them
  perf report -i "$d/graph.perf" --no-children --no-demangle --dsos libm-2.28.so --sort sym --stdio -g caller,0.5,callee,function,percent 2> /dev/null > "$d/graph_libm_callers.txt"
  echo "CELLREP graph reports: $(wc -l < "$d/graph_children_mangled.txt") and $(wc -l < "$d/graph_libm_callers.txt") lines"
fi
