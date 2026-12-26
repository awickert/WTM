#!/bin/bash
#SBATCH --job-name=wtm-patchflip
#SBATCH --partition=msismall
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
# THE 76-CELL PATCH THAT THE BOX DECIDES (job 11223802: in the outlet's watershed on the box W1116 E216 S144 N198, not on
# W1980 E648 S450 N504 nor on the box cut from the first). Builds patch_hierarchy.x and runs it on each box for one cell of
# the patch: the chain of depressions above it and the outlets each could take. Boxes:
#   w1     $D/w1_1m_mod/topography.tif
#   w2     $D/w2_1m_mod/topography.tif
#   cut1   w1's ground cut as dem_watershed_crop.py cuts it, margin 20 (made here, in $OUT/cut1)
#   cut2   the box cut from w2 (job 11224869), $D/data_1m_mod/dem_watershed_1m/topography_dem_3600.tif
#     sbatch --output=$G/patchflip/patchflip-%j.out benchmark/minneopa/patch_flip/agate_patch_flip.sbatch
set -uo pipefail
G=/projects/standard/awickert/awickert/claude-wtm
ROOT=${ROOT:-$G/WTM-patchflip}
D=$G/dem_watershed
OUT=$G/patchflip
mkdir -p "$OUT/cut1/tool"
cd "$ROOT"
source scripts/msi_env.sh >/dev/null
echo "node $(hostname); source $(git rev-parse --short HEAD) + benchmark/minneopa/patch_flip"
cmake -S benchmark/minneopa/patch_flip -B build-patch -DCMAKE_BUILD_TYPE=Release >build-patch.log 2>&1 || { tail -30 build-patch.log; exit 1; }
cmake --build build-patch -j 4 --target patch_hierarchy.x >>build-patch.log 2>&1 || { tail -40 build-patch.log; exit 1; }
source scripts/msi_env.sh test >/dev/null
export PROJ_NETWORK=OFF
X=$ROOT/build-patch/patch_hierarchy.x
WO=$G/WTM-dem1m-mod/build-region/watershed_of_outlet.x

# the patch, the cut of w1, and each box's outlet and query cell
python3 - "$D" "$OUT" > "$OUT/cells.txt" <<'PY'
import sys, os, numpy as np, rasterio
from rasterio.windows import Window
D, OUT = sys.argv[1:]
def shed(p):
    with rasterio.open(p) as s:
        return s.read(1) > 0, s.tags(), s.transform
s1, t1, T1 = shed(f"{D}/w1_1m_mod/watershed.tif")
s2, t2, T2 = shed(f"{D}/w2_1m_mod/watershed.tif")
dy, dx = int(t2["outlet_row"]) - int(t1["outlet_row"]), int(t2["outlet_column"]) - int(t1["outlet_column"])
ny, nx = s1.shape
s2on1 = s2[dy:dy + ny, dx:dx + nx]
diff = s1 != s2on1
ys, xs = np.nonzero(diff)
print(f"# w2 offset from w1: {dy} rows, {dx} columns; cells that differ on w1's box {diff.sum()}: in w1 only {(s1 & ~s2on1).sum()}, "
      f"in w2 only {(~s1 & s2on1).sum()}; rows {ys.min()}-{ys.max()}, columns {xs.min()}-{xs.max()}", file=sys.stderr)
np.save(f"{OUT}/patch_w1_rows_cols.npy", np.array([ys, xs]))
qy, qx = int(round(ys.mean())), int(round(xs.mean()))
if not diff[qy, qx]:
    k = np.argmin((ys - ys.mean())**2 + (xs - xs.mean())**2); qy, qx = int(ys[k]), int(xs[k])
# the cut of w1, as dem_watershed_crop.py makes it, margin 20
M = 20
wy, wx = np.nonzero(s1)
y0, y1, x0, x1 = wy.min() - M, wy.max() + M + 1, wx.min() - M, wx.max() + M + 1
with rasterio.open(f"{D}/w1_1m_mod/topography.tif") as s:
    win = Window(x0, y0, x1 - x0, y1 - y0)
    z = s.read(1, window=win); prof = s.profile; prof.update(width=x1 - x0, height=y1 - y0, transform=s.window_transform(win))
with rasterio.open(f"{OUT}/cut1/topography.tif", "w", **prof) as d:
    d.write(z, 1)
c2 = rasterio.open(f"{D}/data_1m_mod/dem_watershed_1m/watershed_dem_3600.tif").tags()
r2, k2 = (int(v.split("-")[0]) for v in (c2["rows"], c2["columns"]))
o1y, o1x = int(t1["outlet_row"]), int(t1["outlet_column"])
print(f"# cut1 = w1 rows {y0}-{y1-1} cols {x0}-{x1-1}; cut2 = w2 rows {c2['rows']} cols {c2['columns']}", file=sys.stderr)
for name, tif, oy, ox, sy, sx in (
        ("w1", f"{D}/w1_1m_mod/topography.tif", o1y, o1x, 0, 0),
        ("w2", f"{D}/w2_1m_mod/topography.tif", o1y + dy, o1x + dx, dy, dx),
        ("cut1", f"{OUT}/cut1/topography.tif", o1y - y0, o1x - x0, -y0, -x0),
        ("cut2", f"{D}/data_1m_mod/dem_watershed_1m/topography_dem_3600.tif", o1y + dy - r2, o1x + dx - k2, dy - r2, dx - k2)):
    print(name, tif, oy, ox, qy + sy, qx + sx, sy, sx)
PY
cat "$OUT/cells.txt"
echo "=== watershed_of_outlet.x on cut1 (expect 411856, as job 11223802 found)"
read -r _ T OY OX _ < <(grep '^cut1 ' "$OUT/cells.txt")
"$WO" "$T" "$OY" "$OX" "$OUT/cut1/tool" | tr -d '\033' | sed 's/\[2K//g'
while read -r NAME T OY OX QY QX SY SX; do
    case "$NAME" in \#*) continue;; esac
    t0=$SECONDS
    echo "===== $NAME: $T outlet r$OY c$OX, query r$QY c$QX (w1 + $SY rows, $SX columns)"
    "$X" "$T" "$OY" "$OX" "$QY" "$QX" 1e-3 | tr -d '\033' | sed 's/\[2K//g'
    echo "=== $NAME exit ${PIPESTATUS[0]}, wall $((SECONDS - t0)) s"
done < "$OUT/cells.txt"
