#!/usr/bin/env python3
"""SMALL LANDSCAPES WITH KNOWN DEPRESSIONS, one set for every test of regions and lakes.

Each landscape is one file, <name>.asc: an ESRI ASCII grid of the ground (m), with OCEAN where the cell is outside the
mask. Python reads it here (read), C++ reads it as plain text or through GDAL. Beside it, <name>.owner_<K>.asc says
which of K regions each land cell belongs to, as benchmark/region_partition/partition.py cuts the landscape along its
depressions. The files are committed, so a test needs neither the generator nor the partition tool.

    MADE BY HAND   one shape each: see HAND below. Pits are sunk into a plane that falls 0.1 m a cell to the east and
                   0.013 m a cell to the south, so that no two neighbors stand level and all water has a way out.
    SINES          tests/spectral_terrain.py, from a few large depressions to many small ones.
    REAL           minneopa8, minneopa16, corsica4: benchmark/region_partition/coarsen.py.

EXPECT holds, for each landscape, the depressions with no smaller one inside and the depressions made when two merge.
For the hand-made ones the counts were written down from the shape BEFORE the model's hierarchy was run on them;
for the sines and the real ones they are the hierarchy's own. `check` compares them with an export of the hierarchy.

THREE CUTS THAT NO PARTITION WOULD CHOOSE are functions here, because a region's lakes must come out right under any:
through_lake (a straight cut with lake water on both sides of it), scattered (one cell to each region in turn), and one_empty (a
region with no cell at all).

Usage: python3 landscapes.py make DIR            the hand-made and the sine landscapes
       python3 landscapes.py from_tif T M FILE   one from a topography and a mask
       python3 landscapes.py to_tif FILE T M     and back, for a tool that wants two rasters
       python3 landscapes.py verify              the committed files: the generator's own, and owner maps whole
       python3 landscapes.py check NAME NODES    the counts of an export's nodes.tsv against EXPECT
"""
import heapq
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OCEAN = -9999.0

# name: (leaf depressions, depressions made by merging)
EXPECT = {
    "round": (1, 0), "valley": (1, 0), "crescent": (1, 0), "one_cell": (1, 0), "coast": (1, 0),
    "merging": (2, 1), "nested": (4, 3), "chain": (3, 0), "no_lake": (0, 0),
    "minneopa8": (231, 79), "minneopa16": (59, 21), "corsica4": (9, 0),
    "sines_low": (2, 0), "sines_mid": (12, 3), "sines_high": (62, 19),
}


def plane(rows, cols):
    j, i = np.mgrid[0:rows, 0:cols].astype(float)
    return j, i, 100.0 - 0.1 * i - 0.013 * j


def bowl(j, i, at, radius, depth):
    """A round pit's depth at every cell: `depth` in the middle, nothing from `radius` outwards."""
    r2 = ((j - at[0]) ** 2 + (i - at[1]) ** 2) / radius ** 2
    return depth * np.clip(1.0 - r2, 0.0, None)


def round_():
    j, i, z = plane(17, 21)
    return z - bowl(j, i, (8, 10), 6, 5)


def valley():
    """Long and narrow, and slantwise to the grid."""
    j, i, z = plane(21, 41)
    a = np.radians(20)
    along, across = (i - 20) * np.cos(a) + (j - 10) * np.sin(a), (j - 10) * np.cos(a) - (i - 20) * np.sin(a)
    return z - 5 * np.clip(1 - (along / 16) ** 2 - (across / 3) ** 2, 0, None)


def crescent():
    """Bent around ground that is not in it, so that a straight cut meets it twice."""
    j, i, z = plane(25, 25)
    r, a = np.hypot(j - 12, i - 12), np.arctan2(j - 12, 12 - i)   # opens to the west; deepest at its eastern end
    return z - 6 * np.clip(1 - ((r - 7) / 2.6) ** 2, 0, None) * np.clip((np.abs(a) - 0.9) / (np.pi - 0.9), 0, None)


def one_cell():
    j, i, z = plane(9, 11)
    z[4, 5] -= 2
    return z


def coast():
    """A pit below sea level behind a bar one cell wide."""
    j, i, z = plane(15, 19)
    z = z - 97.5 - bowl(j, i, (7, 13), 4.5, 6)
    z[:, -2] = 0.6 - 0.013 * np.arange(15)
    return z


def merging():
    """Two pits with a low sill between them: they fill, join, and spill as one."""
    j, i, z = plane(17, 29)
    return z - np.maximum.reduce([bowl(j, i, (8, 9), 5.5, 5), bowl(j, i, (8, 18), 5.5, 6),
                                  2.5 * (np.abs(j - 8) < 2) * (np.abs(i - 13.5) < 6)])


def nested():
    """Four pits in the floor of one bowl. The sills in the pairs are lower than the one between the pairs."""
    j, i, z = plane(31, 35)
    pits = sum(bowl(j, i, at, 3.2, d) for at, d in (((11, 12), 3.0), ((11, 21), 3.6), ((19, 12), 3.3), ((19, 21), 3.9)))
    between = 0.8 * np.exp(-((j - 15) / 1.5) ** 2)            # the wall between the pairs, north and south
    return z - bowl(j, i, (15, 17), 13.5, 8) + between * (np.hypot(j - 15, i - 17) < 12) - pits


def chain():
    """Three pits down a slope. Each spills to the ocean, by a way 1.3 cm lower than the way into the next pit; the row
    of pits that do spill from one to the next is `necks` (tests/regions/owner_maps.py)."""
    j, i, z = plane(15, 43)
    return z - 0.4 * i - sum(bowl(j, i, (7, c), 4.5, 6) for c in (8, 20, 32))


def no_lake():
    return plane(9, 13)[2]


HAND = {"round": round_, "valley": valley, "crescent": crescent, "one_cell": one_cell, "coast": coast,
        "merging": merging, "nested": nested, "chain": chain, "no_lake": no_lake}
SINES = {   # name: shape, modes (columns, rows, amplitude in m, phase)
    "sines_low": ((34, 42), [(1, 1, 20.0), (2, 1, 3.0, 0.4)]),
    "sines_mid": ((34, 42), [(2, 3, 12.0), (3, 2, 7.0, 0.9)]),
    "sines_high": ((50, 58), [(1, 1, 6.0, 0.3), (6, 5, 5.0), (9, 7, 3.0, 1.1)]),
}


def write(path, grid, fmt):
    rows, cols = grid.shape
    with open(path, "w") as f:
        f.write(f"ncols {cols}\nnrows {rows}\nxllcorner 0\nyllcorner 0\ncellsize 1\nNODATA_value -9999\n")
        for row in grid:
            f.write(" ".join(fmt % v for v in row) + "\n")


def read(name, directory=HERE):
    """(ground, land): the ground as the model's 4-byte numbers, 0 off the land, and which cells are land."""
    z = np.loadtxt(os.path.join(directory, f"{name}.asc"), skiprows=6, dtype="float32", ndmin=2)
    land = z != np.float32(OCEAN)
    return np.where(land, z, np.float32(0)), land


def read_owner(name, regions, directory=HERE):
    return np.loadtxt(os.path.join(directory, f"{name}.owner_{regions}.asc"), skiprows=6, dtype="int32", ndmin=2)


def full_depth(z, land):
    """How deep the water stands at each cell with every depression full to its outlet: the ground is flooded inwards
    from the ocean and the map's edge, lowest first, through the eight neighbors."""
    rows, cols = z.shape
    level = np.full(z.shape, np.inf)
    edge = ~land
    edge[0] = edge[-1] = edge[:, 0] = edge[:, -1] = True
    heap = [(float(z[c]), *c) for c in zip(*np.nonzero(edge))]
    level[edge] = z[edge]
    heapq.heapify(heap)
    while heap:
        h, j, i = heapq.heappop(heap)
        for b in range(max(j - 1, 0), min(j + 2, rows)):
            for a in range(max(i - 1, 0), min(i + 2, cols)):
                if np.isinf(level[b, a]):
                    level[b, a] = max(h, float(z[b, a]))
                    heapq.heappush(heap, (level[b, a], b, a))
    return level - z


def through_lake(z, land):
    """Two regions with the line between them inside a lake: from north to south between the two neighbors, west and
    east, under one water surface where the shallower stands deepest. None if no lake is two cells wide."""
    depth = full_depth(z, land)
    pair = np.minimum(depth[:, :-1], depth[:, 1:]) * (land[:, :-1] & land[:, 1:])
    if not pair.max() > 0:
        return None
    column = np.unravel_index(np.argmax(pair), pair.shape)[1] + 1
    return np.where(land, (np.arange(z.shape[1])[None, :] >= column).astype("int32"), -1)


def scattered(land, regions):
    owner = np.full(land.shape, -1, dtype="int32")
    owner[land] = np.arange(int(land.sum())) % regions
    return owner


def one_empty(owner):
    """The same regions, with one more before the last that owns no cell."""
    last = owner.max()
    return np.where(owner == last, last + 1, owner)


def make(directory, say=True):
    sys.path.insert(0, os.path.dirname(HERE))
    from spectral_terrain import spectral_terrain
    os.makedirs(directory, exist_ok=True)
    grids = {name: f() for name, f in HAND.items()}
    for name, (shape, modes) in SINES.items():
        z = spectral_terrain(shape, modes, base=60.0)[0].astype(float)
        j, i, tilt = plane(*shape)
        grids[name] = z + 0.1 * (tilt - 100.0)   # sines alone stand level in pairs of cells
    for name, z in grids.items():
        z = z.copy()
        z[0] = z[-1] = z[:, 0] = z[:, -1] = OCEAN
        write(os.path.join(directory, f"{name}.asc"), z.astype("float32"), "%.9g")
        land = z != OCEAN
        if say:
            print(f"MADE {name}: {z.shape[1]} by {z.shape[0]}, land {int(land.sum())}, {z[land].min():.3f} to {z[land].max():.3f} m")


def verify():
    bad = 0
    with tempfile.TemporaryDirectory() as d:
        make(d, say=False)
        made = sorted(os.listdir(d))
        for f in made:
            if open(os.path.join(d, f)).read() != open(os.path.join(HERE, f)).read():
                print(f"FAIL {f}: not what the generator writes"); bad += 1
    for name in sorted(EXPECT):
        z, land = read(name)
        wet = full_depth(z, land) > 0
        for K in (2, 4, 16):
            o = read_owner(name, K)
            if not (np.all(o[~land] == -1) and np.all((o[land] >= 0) & (o[land] < K))):
                print(f"FAIL {name}, {K} regions: a land cell with no region, or an ocean cell with one"); bad += 1
        if wet.any() != (EXPECT[name][0] > 0):
            print(f"FAIL {name}: standing water {wet.any()}, depressions {EXPECT[name][0]}"); bad += 1
        if (through_lake(z, land) is None) != (name in ("no_lake", "one_cell")):
            print(f"FAIL {name}: a cut through a lake, {'none' if through_lake(z, land) is None else 'one'} found"); bad += 1
    print(f"LANDSCAPES: {len(EXPECT)} read, {len(made)} made again, {bad} failures")
    return 1 if bad else 0


def main(argv):
    what = argv[0]
    if what == "verify":
        return verify()
    if what == "make":
        make(argv[1])
        return 0
    if what in ("from_tif", "to_tif", "owner_from_tif"):
        import rasterio
        if what == "to_tif":
            z, land = read(os.path.basename(argv[1])[:-4], os.path.dirname(argv[1]) or ".")
            for path, x in ((argv[2], z), (argv[3], land)):
                with rasterio.open(path, "w", driver="GTiff", width=z.shape[1], height=z.shape[0], count=1, dtype="float32",
                                   transform=rasterio.transform.from_origin(0, z.shape[0], 1, 1)) as f:
                    f.write(x.astype("float32"), 1)
        elif what == "from_tif":
            z, m = rasterio.open(argv[1]).read(1), rasterio.open(argv[2]).read(1)
            write(argv[3], np.where(m == 1, z, np.float32(OCEAN)).astype("float32"), "%.9g")
        else:
            write(argv[2], rasterio.open(argv[1]).read(1), "%d")
        return 0
    if what == "check":
        name = argv[1]
        rows = [r.split("\t") for r in open(argv[2]).read().splitlines()[1:]]
        # node 0 is the ocean; a leaf has cells, and a merged depression has two children
        got = (sum(int(r[8]) > 0 for r in rows), sum(int(r[2]) >= 0 for r in rows))
        want = EXPECT.get(name)
        print(f"{'OK  ' if got == want else 'FAIL' if want else 'NEW '} {name}: {got[0]} depressions, {got[1]} made by merging; expected {want}")
        return 0 if got == want or want is None else 1
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
