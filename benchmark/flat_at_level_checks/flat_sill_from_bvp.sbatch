#!/bin/bash -l
#SBATCH --job-name=fal-frombvp
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8gb
#SBATCH --time=1:00:00
# bowl_spilling_flat_sill: THE TIME RUN STARTED FROM THE BVP's SPILL ANSWER (the 7 crest cells held at the lake's
# level, 12.0 m). Does the lake hold the crest there? The time model's own books say: the give trace of the first
# evaluations (WTM_TRACE_GIVE with WTM_TRACE_GIVE_APPEND) holds the lake's rate R and what the crest lacks at its
# surface, and the run then settles where it settles. Also the model's own leaf label of every cell
# (build-region/hierarchy_export.x), for the seepage that reaches the lake in flat_sill_budget.py.
#   TREE    a built tree that carries WTM_TRACE_GIVE_APPEND
#   YAML    the time run's config (the diagnosis run A's: saturated start, equilibrium stop 1e-8)
#   START   the BVP answer, <...>_spill_tight_st_000000000_0yr.tif
#   REF     the time run's own settled table from saturation, to compare the end with
#   OUT     a work dir
#     sbatch --output=<dir>/frombvp-%j.out --export=ALL,TREE=..,YAML=..,START=..,REF=..,OUT=.. flat_sill_from_bvp.sbatch
set -u
for v in TREE YAML START REF OUT; do [ -n "${!v:-}" ] || { echo "$v needed"; exit 1; }; done
mkdir -p "$OUT/network" || exit 1
cd "$TREE" || exit 1
source ./scripts/msi_env.sh test > /dev/null
export OMP_NUM_THREADS=1
echo "FROMBVP job ${SLURM_JOB_ID:-none} tree $TREE $(git rev-parse HEAD) $(git diff --stat -- src | tail -1)"
IN=$(grep -a "^  source:" "$YAML" | awk '{print $2}' | tr -d "'")
"$TREE/build-region/hierarchy_export.x" "$IN/bowl_spilling_flat_sill_t0_topography.tif" "$IN/bowl_spilling_flat_sill_t0_mask.tif" "$OUT/network" > "$OUT/export.out" 2>&1
echo "FROMBVP hierarchy_export exit $?: $(tail -1 "$OUT/export.out")"
OLD=$(grep -a "outfile_prefix:" "$YAML" | awk '{print $2}' | tr -d "'"); OLD=${OLD%A_}
[ -n "$OLD" ] || { echo "no prefix in $YAML"; exit 1; }
sed -e "s|$OLD|$OUT/|g" -e "s|^  initial_water_table: .*|  initial_water_table: '$START'|" "$YAML" > "$OUT/A.yaml"
grep -q "outfile_prefix: $OUT/A_" "$OUT/A.yaml" && grep -q "initial_water_table: '$START'" "$OUT/A.yaml" || { echo "SETUP FAILED"; exit 1; }
rm -f "$OUT/A.give"
t0=$SECONDS
WTM_TRACE_GIVE="$OUT/A.give" WTM_TRACE_GIVE_APPEND=1 srun --mpi=pmi2 --cpu-bind=cores -n 1 "$TREE/build/wtm.x" "$OUT/A.yaml" > "$OUT/A.log" 2>&1 < /dev/null
echo "FROMBVP run exit $? wall $((SECONDS - t0)) s; $(grep -a '^residual evaluations' "$OUT/A.log")"
echo "FROMBVP give trace: $(grep -ac '^GIVECALL' "$OUT/A.give") calls. GIVELAKE of calls 1, 2, 3, 10, 100 and the last (rates per second; R and lack in m3/s):"
python3 - "$OUT/A.give" "$REF" "$OUT" <<'PY'
import glob, sys
import numpy as np, rasterio
Y = 31536000.0
calls, cur = [], None
for line in open(sys.argv[1]):
    t = line.split()
    if t[0] == "GIVECALL":
        cur = dict(call=int(t[1].split("=")[1]), tau=float(t[2].split("=")[1]), lakes=[], cells=[]); calls.append(cur)
    elif t[0] == "GIVELAKE":
        cur["lakes"].append(dict(x.split("=", 1) for x in t[1:]))
    elif t[0] == "GIVECELL":
        cur["cells"].append(dict(x.split("=", 1) for x in t[1:]))
want = sorted(set([0, 1, 2, 9, 99, len(calls) - 1]) & set(range(len(calls))))
for i in want:
    c = calls[i]
    for L in c["lakes"]:
        R, lack = float(L["R"]), float(L["lack"])
        pins = sum(int(x["pin"]) for x in c["cells"]); helds = sum(int(x["held"]) for x in c["cells"])
        room = sum(1 for x in c["cells"] if float(x["S_minus_surf"]) < 0)
        print(f"  call {c['call']} tau {c['tau']:.6e} s: regime {L['regime']} mg {L['mg']} of ng {L['ng']} level {float(L['level']):.12f} "
              f"R {R * Y:.6e} m3/yr, lack of the cells at their surface {lack * Y:.6e} m3/yr, R - lack {(R - lack) * Y:.6e} m3/yr, "
              f"room_area {float(L['room_area']):.2f} m2, s {float(L['s']) * Y:.6f} m/yr, to_ocean {float(L['to_ocean']):.6e} m3 in the stage; "
              f"ground cells {len(c['cells'])}: pinned {pins}, held {helds}, below their surface {room}")
    if not c["lakes"]:
        print(f"  call {c['call']} tau {c['tau']:.6e} s: no lake with a ground above its water")
f = sorted(glob.glob(sys.argv[3] + "/A_0*.tif"))
a = rasterio.open(f[-1]).read(1).astype(float); b = rasterio.open(sys.argv[2]).read(1).astype(float)
d = np.abs(a - b)
print(f"FROMBVP end {f[-1]} against the run from saturation {sys.argv[2]}: max |dh| {d.max():.6e} m, median {np.median(d):.3e} (all cells of the raster)")
print("FROMBVP end, the crest (rows 4 to 10 of column 10), water table against the ground (m): " + " ".join(f"{a[r, 10]:.4f}" for r in range(4, 11)))
PY
