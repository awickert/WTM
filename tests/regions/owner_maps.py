#!/usr/bin/env python3
"""OWNER MAPS THAT ARE HARD ON PURPOSE, for tests/regions: which region each land cell belongs to, -1 off the land.

tests/landscapes holds the maps a partition along the depressions makes (<map>.owner_<K>.asc). These are the ones no
partition would choose, or that put one difficulty by itself. The same file form: an ESRI ASCII grid, rows from the
north. A name is <map>.<case>_<K>.asc, for K regions:

    through_lake  a straight line with deep lake water on both sides of it
    scattered     one cell to each region in turn: no cell has a neighbor in its row or column in its own region
    one_empty     a cut along the depressions, with one region more that has no cell at all
    three         one group of lakes that merge, with a lake bottom of the group in each of three regions
    saddles       regions that touch nowhere but at the saddle over which one lake spills into the next

`saddles` needs a landscape of its own, `necks`: three round pits, each on an island of its own, joined by necks of one
low cell between two banks. (With no banks the saddle would drain sideways to the ocean.) The neck is the lowest way out
of the pit west of it, so its water goes to the next region.

CHECKS holds, for every case, a test that a map is what its name says; `verify` runs it on every committed file, and on
a map of one region and on the maps of the other cases, which it must refuse.

Usage: python3 owner_maps.py make DIR     write the maps and necks.asc
       python3 owner_maps.py verify       the committed files: the generator's own, and each what it says
"""
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OWNERS = os.path.join(HERE, "owners")
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "landscapes"))
import landscapes as L  # noqa: E402

THROUGH = ("round", "crescent", "coast", "merging", "sines_low", "corsica4")
SCATTERED = {"round": 4, "merging": 4, "nested": 4, "sines_mid": 3}   # regions; not a divisor of the land's width
EMPTY = {"merging": 2, "nested": 4}                                   # from tests/landscapes' map for this many


def read(name):
    """(ground, land) of a map of tests/landscapes, or of `necks`."""
    return L.read(name, OWNERS if name == "necks" else L.HERE)


def read_map(path):
    return np.loadtxt(path, skiprows=6, dtype="int32", ndmin=2)


def necks():
    """Pits of radius 5 in columns 6, 18 and 30, their floors 1 m apart; saddles in columns 12 and 24."""
    j, i = np.mgrid[0:13, 0:37].astype(float)
    z = np.full(j.shape, L.OCEAN)
    for c, floor in ((6, 6.0), (18, 5.0), (30, 4.0)):
        r2 = (j - 6) ** 2 + (i - c) ** 2
        z = np.where(r2 <= 25, floor + 4 * r2 / 25, z)
    for c, floor in ((6, 6.0), (18, 5.0)):
        z[6, c + 4: c + 8] = floor + np.array([1.6, 1.7, 1.8, 1.7])   # up to the saddle, and down on its other side
        z[5, c + 4: c + 9] = z[7, c + 4: c + 9] = floor + 3.0         # banks, or the water would leave for the sea
    return np.where(z == L.OCEAN, z, z - 0.003 * i - 0.0011 * j)      # no two neighbors level


def neighbors(owner):
    """Every pair of neighboring land cells (of eight) in different regions, as ((j, i), (j, i))."""
    rows, cols = owner.shape
    for j, i in zip(*np.nonzero(owner >= 0)):
        for b, a in ((j, i + 1), (j + 1, i - 1), (j + 1, i), (j + 1, i + 1)):
            if b < rows and 0 <= a < cols and owner[b, a] >= 0 and owner[b, a] != owner[j, i]:
                yield (int(j), int(i)), (int(b), int(a))


def groups(wet):
    """Number the pieces of a true/false map that hang together through the eight neighbors: 1, 2, ...; 0 elsewhere."""
    label, n = np.zeros(wet.shape, dtype=int), 0
    for start in zip(*np.nonzero(wet)):
        if label[start]:
            continue
        n += 1
        label[start], todo = n, [start]
        while todo:
            j, i = todo.pop()
            for b in range(max(j - 1, 0), min(j + 2, wet.shape[0])):
                for a in range(max(i - 1, 0), min(i + 2, wet.shape[1])):
                    if wet[b, a] and not label[b, a]:
                        label[b, a] = n
                        todo.append((b, a))
    return label


def is_through_lake(owner, z, land, regions):
    """The line is straight, and two cells beside it, one on each side, are under at least half the depth of the
    deepest water of their lake."""
    has = land.any(axis=0)
    if regions != 2 or np.any(owner.max(axis=0)[has] != np.where(land, owner, regions).min(axis=0)[has]):
        return False
    depth = L.full_depth(z, land) * land
    lake = groups(depth > 0)
    return any(lake[p] and lake[p] == lake[q] and min(depth[p], depth[q]) >= 0.5 * depth[lake == lake[p]].max()
               for p, q in neighbors(owner))


def is_scattered(owner, z, land, regions):
    side = np.concatenate([(owner[:, 1:] == owner[:, :-1])[land[:, 1:] & land[:, :-1]],
                           (owner[1:] == owner[:-1])[land[1:] & land[:-1]]])
    return regions > 1 and not side.any() and all((owner == k).any() for k in range(regions))


def is_one_empty(owner, z, land, regions):
    cells = np.bincount(owner[land], minlength=regions)
    return bool((cells == 0).sum() == 1 and cells[-1] > 0)


def is_three(owner, z, land, regions):
    depth = L.full_depth(z, land) * land
    lake = groups(depth > 0)
    for n in range(1, lake.max() + 1):
        bottoms = set()
        for j, i in zip(*np.nonzero(lake == n)):
            around = z[max(j - 1, 0):j + 2, max(i - 1, 0):i + 2]
            if z[j, i] == around.min():
                bottoms.add(int(owner[j, i]))
        if regions == 3 and bottoms == {0, 1, 2}:
            return True
    return False


def is_saddles(owner, z, land, regions):
    """Each region meets the next at one place, a saddle and the cells touching it. The saddle is the outlet of the lake
    behind it: dry with every lake full, and at the level of that lake."""
    depth = L.full_depth(z, land) * land
    lake = groups(depth > 0)
    met = {}
    for p, q in neighbors(owner):
        met.setdefault(tuple(sorted((int(owner[p]), int(owner[q])))), []).append((p, q))
    for pairs in met.values():
        def is_sill(at):
            j, i = at
            level = [float(z[b, a] + depth[b, a]) for b in range(j - 1, j + 2) for a in range(i - 1, i + 2)
                     if lake[b, a] and owner[b, a] == owner[at]]
            return depth[at] == 0 and level and abs(level[0] - z[at]) < 1e-5
        cells = {c for pair in pairs for c in pair}
        if not any(is_sill(s) and all(max(abs(c[0] - s[0]), abs(c[1] - s[1])) <= 1 for c in cells) for s in cells):
            return False
    return regions > 1 and len(met) == regions - 1


CHECKS = {"through_lake": is_through_lake, "scattered": is_scattered, "one_empty": is_one_empty,
          "three": is_three, "saddles": is_saddles}


def maps():
    """{(map, case, K): owner}"""
    out = {}
    for name in THROUGH:
        out[name, "through_lake", 2] = L.through_lake(*read(name))
    for name, k in SCATTERED.items():
        out[name, "scattered", k] = L.scattered(read(name)[1], k)
    for name, k in EMPTY.items():
        out[name, "one_empty", k + 1] = L.one_empty(L.read_owner(name, k))
    z, land = read("nested")
    j, i = np.mgrid[0:z.shape[0], 0:z.shape[1]]
    out["nested", "three", 3] = np.where(land, np.where(i < 17, 0, np.where(j < 15, 1, 2)), -1)
    land = necks() != L.OCEAN
    j, i = np.mgrid[0:land.shape[0], 0:land.shape[1]]
    out["necks", "saddles", 3] = np.where(land, (i > 12).astype(int) + (i > 24), -1)
    return out


def make(directory):
    os.makedirs(directory, exist_ok=True)
    L.write(os.path.join(directory, "necks.asc"), necks().astype("float32"), "%.9g")
    for (name, case, k), owner in maps().items():
        L.write(os.path.join(directory, f"{name}.{case}_{k}.asc"), owner, "%d")


def verify():
    bad = 0

    def say(good, text):
        nonlocal bad
        bad += not good
        print(f"  {'OK  ' if good else 'FAIL'} {text}")

    with tempfile.TemporaryDirectory() as t:
        make(t)
        want, have = sorted(os.listdir(t)), sorted(f for f in os.listdir(OWNERS) if f.endswith(".asc"))
        other = [f for f in want if f not in have or open(f"{t}/{f}").read() != open(f"{OWNERS}/{f}").read()]
    say(want == have and not other, f"{len(have)} committed files are what owner_maps.py makes"
        + (f"; not: {other}, {sorted(set(have) - set(want))}" if want != have or other else ""))
    for (name, case, k) in maps():
        z, land = read(name)
        owner = read_map(os.path.join(OWNERS, f"{name}.{case}_{k}.asc"))
        whole = owner.shape == land.shape and np.array_equal(owner >= 0, land) and owner.max() < k and owner.min() == -1
        is_it = CHECKS[case](owner, z, land, k)
        # What the check must refuse: one region alone, and this landscape under the other cases.
        wrong = {"one region": np.where(land, 0, -1)}
        wrong.update({c: m for (n, c, kk), m in maps().items() if n == name and c != case and kk == k})
        taken = [w for w, m in wrong.items() if CHECKS[case](m, z, land, k)]
        say(whole and is_it and not taken, f"{name}.{case}_{k}: every land cell has a region {whole}, is what it says {is_it}, "
            f"refuses {', '.join(wrong)}" + (f"; TOOK {taken}" if taken else ""))
    return bad


if __name__ == "__main__":
    if sys.argv[1:] == ["verify"]:
        sys.exit(1 if verify() else 0)
    if len(sys.argv) == 3 and sys.argv[1] == "make":
        make(sys.argv[2])
        sys.exit(0)
    sys.exit(__doc__)
