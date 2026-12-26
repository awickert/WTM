#!/bin/bash
#SBATCH --job-name=wtm-patchcensus
#SBATCH --partition=msismall
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
# HOW MANY PATCHES THE BOX CAN DECIDE. (1) patch_hierarchy.x's census on w1, w2 and cut1 (agate_patch_flip.sbatch's
# boxes, cells.txt there): every depression whose spill ties bit for bit with a link that leads another way. (2) The
# watershed on cuts of w1's ground with other margins (top left bottom right, in cells beyond the watershed's rows and
# columns), each against w2's, cell by cell, and the patches where they differ.
#     sbatch --output=$G/patchflip/census-%j.out benchmark/minneopa/patch_flip/agate_patch_census.sbatch
set -uo pipefail
G=/projects/standard/awickert/awickert/claude-wtm
ROOT=${ROOT:-$G/WTM-patchflip}
D=$G/dem_watershed
OUT=$G/patchflip
cd "$ROOT"
source scripts/msi_env.sh >/dev/null
cmake --build build-patch -j 4 --target patch_hierarchy.x >>build-patch.log 2>&1 || { tail -40 build-patch.log; exit 1; }
source scripts/msi_env.sh test >/dev/null
export PROJ_NETWORK=OFF
X=$ROOT/build-patch/patch_hierarchy.x
WO=$G/WTM-dem1m-mod/build-region/watershed_of_outlet.x
while read -r NAME T OY OX QY QX SY SX; do
    [ "$NAME" = cut2 ] && continue
    t0=$SECONDS
    echo "===== CENSUS $NAME: $T outlet r$OY c$OX (w1 + $SY rows, $SX columns)"
    "$X" "$T" "$OY" "$OX" -1 -1 | tr -d '\033' | sed 's/\[2K//g' > "$OUT/census_$NAME.txt"
    grep -v 'CENSUS dep' "$OUT/census_$NAME.txt"
    grep 'CENSUS dep.*OUTLET' "$OUT/census_$NAME.txt" | head -40
    echo "=== $NAME wall $((SECONDS - t0)) s"
done < "$OUT/cells.txt"

python3 - "$D" "$OUT" "$WO" <<'PY'
import sys, os, subprocess, numpy as np, rasterio
from rasterio.windows import Window
D, OUT, WO = sys.argv[1:]
def shed(p):
    with rasterio.open(p) as s:
        return s.read(1) > 0, s.tags()
s1, t1 = shed(f"{D}/w1_1m_mod/watershed.tif")
s2, t2 = shed(f"{D}/w2_1m_mod/watershed.tif")
dy, dx = int(t2["outlet_row"]) - int(t1["outlet_row"]), int(t2["outlet_column"]) - int(t1["outlet_column"])
ny, nx = s1.shape
ref = s2[dy:dy + ny, dx:dx + nx]   # w2's watershed on w1's box
o1y, o1x = int(t1["outlet_row"]), int(t1["outlet_column"])
wy, wx = np.nonzero(s1)
with rasterio.open(f"{D}/w1_1m_mod/topography.tif") as s:
    z1 = s.read(1); prof = s.profile; T = s.transform
def lab8(m):
    from collections import deque
    lab = np.zeros(m.shape, np.int32); k = 0; out = []
    for y0, x0 in zip(*np.nonzero(m)):
        if lab[y0, x0]: continue
        k += 1; lab[y0, x0] = k; q = deque([(y0, x0)]); cells = []
        while q:
            y, x = q.popleft(); cells.append((y, x))
            for yy in (y-1, y, y+1):
                for xx in (x-1, x, x+1):
                    if 0 <= yy < m.shape[0] and 0 <= xx < m.shape[1] and m[yy, xx] and not lab[yy, xx]:
                        lab[yy, xx] = k; q.append((yy, xx))
        c = np.array(cells); out.append((len(cells), c[:, 0].mean(), c[:, 1].mean()))
    return sorted(out, reverse=True)
print(f"w1 watershed {int(s1.sum())} cells, w2's on w1's box {int(ref.sum())}; they differ in {int((s1 != ref).sum())}")
for top, left, bottom, right in ((20, 20, 20, 20), (21, 20, 20, 20), (20, 21, 20, 20), (21, 21, 21, 21), (25, 25, 25, 25),
                                 (30, 30, 30, 30), (20, 40, 20, 40), (40, 20, 40, 20), (47, 53, 59, 61), (64, 64, 64, 64),
                                 (100, 100, 100, 100), (33, 17, 44, 29)):
    y0, y1 = wy.min() - top, wy.max() + bottom + 1
    x0, x1 = wx.min() - left, wx.max() + right + 1
    d = f"{OUT}/cuts/m{top}_{left}_{bottom}_{right}"
    os.makedirs(f"{d}/tool", exist_ok=True)
    win = Window(x0, y0, x1 - x0, y1 - y0)
    p = dict(prof); p.update(width=x1 - x0, height=y1 - y0, transform=rasterio.windows.transform(win, T))
    with rasterio.open(f"{d}/topography.tif", "w", **p) as o:
        o.write(z1[y0:y1, x0:x1], 1)
    r = subprocess.run([WO, f"{d}/topography.tif", str(o1y - y0), str(o1x - x0), f"{d}/tool"], capture_output=True, text=True)
    cut = np.fromfile(f"{d}/tool/leaves_by.u8", np.uint8).reshape(y1 - y0, x1 - x0) == 3
    full = np.zeros_like(s1); full[y0:y1, x0:x1] = cut
    vs2, vs1 = full != ref, full != s1
    pv = lab8(vs2)
    print(f"cut margins top {top} left {left} bottom {bottom} right {right}: {y1-y0} x {x1-x0}, exit {r.returncode}; watershed "
          f"{int(cut.sum())}; differs from w2's in {int(vs2.sum())} cells ({len(pv)} patches: " +
          ", ".join(f"{n} at w1 r{cy:.0f} c{cx:.0f}" for n, cy, cx in pv[:6]) + f"), from w1's in {int(vs1.sum())}")
PY
