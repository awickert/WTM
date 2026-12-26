#!/usr/bin/env python3
"""What the lakes of tests/lake_in_solve_evaporation must do, worked out from the inputs alone.

Nothing here reads a model output. It reads the fixture's rasters and says, from the topography and
the rates:

  saddle      the level at which the two bowls become one lake: the lowest level at which the
              flooded set that holds pit A also holds pit B. Found by flooding the grid level by
              level, with 4 and with 8 neighbors; the fixture is built so that the two agree.
  catchment   which leaf each land cell sheds into: the pit its steepest descent (8 neighbors,
              drop over distance) ends in. Cells whose descent ends in the ocean shed nowhere here.
  level       where a lake stands at rest. Its catchment C receives sum(P a) over C. A lake whose
              level is on its k-th ground (cells in ascending elevation) evaporates the open-water
              rate over the grounds below it and the land rate over the grounds above it; the
              ground it stands on evaporates what reaches it, between the two rates. With
                  F(k) = owe * (area of grounds 1..k) + E * (area of grounds k+1..n)
              increasing in k, the lake is at rest on ground k when F(k-1) <= sum(P a) <= F(k),
              and its level is that ground's elevation. This holds when the ground is
              saturated and no water moves through it, which the fixture arranges: conductivity
              1e-10 m/s, so each column holds its own water, and land at the surface evaporates
              the land rate (the depth ramp is 1 at and above the surface).

Cell areas are the model's trapezoid on latitude bands (src/grid_geometry.cpp; the same formula
tests/row_geometry checks against the model).
"""
import numpy as np
import rasterio

R_EARTH = 6371000.0


def read(path):
    with rasterio.open(path) as s:
        return s.read(1).astype(np.float64), s.transform


def cell_areas(transform, shape):
    ny, nx = shape
    mpd = R_EARTH * np.pi / 180.0
    ns, ew, north = abs(transform.e), transform.a, transform.f
    latN = north - np.arange(ny) * ns
    band = mpd * ns * mpd * ew * (np.cos(np.radians(latN)) + np.cos(np.radians(latN - ns))) / 2.0
    return np.repeat(band[:, None], nx, axis=1)


NB4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
NB8 = NB4 + [(-1, -1), (-1, 1), (1, -1), (1, 1)]


def flooded_from(z, land, seed, level, nbs):
    """Cells reached from `seed` through land cells with z < level (a flood at that level)."""
    ny, nx = z.shape
    seen = np.zeros_like(land)
    stack = [seed]
    seen[seed] = True
    while stack:
        j, i = stack.pop()
        for dj, di in nbs:
            jj, ii = j + dj, i + di
            if 0 <= jj < ny and 0 <= ii < nx and land[jj, ii] and not seen[jj, ii] and z[jj, ii] < level:
                seen[jj, ii] = True
                stack.append((jj, ii))
    return seen


def saddle(z, land, pit_a, pit_b, nbs):
    """The lowest ground elevation s such that a flood just above s joins the two pits."""
    for s in np.unique(z[land]):
        if flooded_from(z, land, pit_a, s + 1e-6, nbs)[pit_b]:
            return float(s)
    return float("inf")


def catchments(z, land, pits):
    """label[j, i] = index into `pits` of the pit the cell's steepest descent ends in; -1: the ocean."""
    ny, nx = z.shape
    nxt = {}
    for j in range(ny):
        for i in range(nx):
            if not land[j, i]:
                continue
            best, to = 0.0, None
            for dj, di in NB8:
                jj, ii = j + dj, i + di
                if not (0 <= jj < ny and 0 <= ii < nx):
                    continue
                zz = z[jj, ii] if land[jj, ii] else -1e9   # the ocean is lower than any land
                drop = (z[j, i] - zz) / np.hypot(dj, di)
                if drop > best:
                    best, to = drop, (jj, ii)
            nxt[(j, i)] = to
    label = np.full(z.shape, -1, dtype=int)
    for j in range(ny):
        for i in range(nx):
            if not land[j, i]:
                continue
            c = (j, i)
            while nxt.get(c) is not None and land[nxt[c]]:
                c = nxt[c]
            if nxt.get(c) is None and c in pits:   # a pit: no lower neighbor
                label[j, i] = pits.index(c)
    return label


def rest_level(z, a, P, E, owe):
    """The level a lake stands at at rest, over a catchment given as 1-D arrays (one per cell).

    Returns (level, margin): margin is how far sum(P a) lies inside [F(k-1), F(k)], as a fraction of
    that ground's own span F(k) - F(k-1); near 0 or 1 the answer is on a knife edge.
    """
    order = np.argsort(z, kind="stable")
    z, a, P, E, owe = z[order], a[order], P[order], E[order], owe[order]
    supply = float(np.sum(P * a))
    grounds = np.unique(z)
    F_prev = float(np.sum(E * a))                  # no ground wet
    for g in grounds:
        wet = z <= g
        F = float(np.sum(np.where(wet, owe, E) * a))
        if F >= supply:
            return float(g), (supply - F_prev) / (F - F_prev)
        F_prev = F
    return float("inf"), 0.0


class Lake:
    """One lake over a catchment, at constant rates between events: its grounds (runs of equal elevation) in
    ascending order, the area of each, the catchment's supply (sum of P a), and the two evaporation rates."""

    def __init__(self, z, a, supply, E, owe):
        self.g, inv = np.unique(z, return_inverse=True)
        self.ga = np.bincount(inv, weights=a)
        self.A_all = float(np.sum(a))
        self.S, self.E, self.owe = float(supply), float(E), float(owe)

    def A(self, n):          # the area of the first n grounds
        return float(np.sum(self.ga[:n]))

    def F(self, n):          # evaporation with the first n grounds under water and the rest land (m3/s)
        return self.owe * self.A(n) + self.E * (self.A_all - self.A(n))

    def n_upto(self, level):   # how many grounds lie at or below `level`
        return int(np.searchsorted(self.g, level, side="right"))


def track_two_bowls(lakeA, lakeB, merged, saddle, start, times, t_end):
    """THE TWO BOWLS, EVENT BY EVENT, EXACTLY: the levels of A and B at each of `times` (s).

    Between events every rate is constant and no lake's area changes, so each level is a straight line in
    time; an event is a level reaching a ground or the saddle. The rules are the lake network's, as
    src/extended_fsm.hpp states them:
      - a rising lake covers a ground when its level reaches it; a falling lake uncovers its top ground when
        its level falls to it;
      - a falling lake whose top ground, uncovered, would leave it rising STAYS on that ground (the ground
        evaporates what reaches it): the rest of rest_level();
      - a lake that rises to the saddle is full; what it gains beyond its losses there runs into the other
        bowl; when both are full they are one lake over both catchments. The ground AT the saddle is not
        under water then: it stands at its surface and evaporates the land rate (on this fixture four cells
        of B lie at the saddle's elevation, the saddle itself and three on B's other sides);
      - one lake that falls to the saddle splits: each bowl keeps what it holds below the saddle.
    `start` is ("one", level) for one lake over both bowls, ("two", level) for a lake in each bowl at that level
    (below the saddle), or ("pits", None) for both bowls dry at their pits.
    """
    INF = float("inf")
    lakes = {"A": lakeA, "B": lakeB}
    if start[0] == "one":
        state = ("one", [start[1], merged.n_upto(start[1] - 1e-9), "move"])
    elif start[0] == "two":
        state = ("two", {k: [start[1], lakes[k].n_upto(start[1] - 1e-9), "move"] for k in lakes})
    else:
        state = ("two", {"A": [float(lakeA.g[0]), 1, "move"], "B": [float(lakeB.g[0]), 1, "move"]})
    t, out, ti, times = 0.0, [], 0, sorted(times)

    def sample(t1, f):   # record the levels at every report time up to t1; f(t) gives them
        nonlocal ti
        while ti < len(times) and times[ti] <= t1:
            out.append(f(times[ti])); ti += 1

    for _ in range(100000):
        if t >= t_end or ti == len(times):
            break
        if state[0] == "one":
            L, n, mode = state[1]
            r = merged.S - merged.F(n)
            if mode == "rest" or r == 0.0:
                sample(INF, lambda tt: (L, L)); break
            A = merged.A(n)
            nxt = float(merged.g[n]) if r > 0 else float(merged.g[n - 1])
            dt = (nxt - L) * A / r
            sample(t + dt, lambda tt, L=L, A=A, r=r, t0=t: (L + r * (tt - t0) / A,) * 2)
            t += dt
            if r > 0:
                state = ("one", [nxt, n + 1, "move"])
            elif nxt <= saddle:   # fallen to the saddle: two lakes, each holding its bowl to the saddle
                state = ("two", {k: [saddle, lakes[k].n_upto(saddle - 1e-9), "move"] for k in lakes})
            elif merged.S - merged.F(n - 1) >= 0:
                state = ("one", [nxt, n, "rest"])
            else:
                state = ("one", [nxt, n - 1, "move"])
            continue
        st = state[1]
        if st["A"][2] == "full" and st["B"][2] == "full":
            state = ("one", [saddle, merged.n_upto(saddle - 1e-9), "move"]); continue
        send = {k: max(0.0, lakes[k].S - lakes[k].F(st[k][1])) if st[k][2] == "full" else 0.0 for k in st}
        inflow = {"A": send["B"], "B": send["A"]}
        plan, best, who = {}, INF, None
        for k, (L, n, mode) in st.items():
            lk = lakes[k]
            r = lk.S + inflow[k] - lk.F(n)
            if (mode == "full" and r >= 0) or (mode == "rest" and r <= 0 <= lk.S + inflow[k] - lk.F(n - 1)) or r == 0:
                plan[k] = (L, 0.0, 1.0, None); continue
            A = lk.A(n)
            nxt = min(float(lk.g[n]) if n < len(lk.g) else INF, saddle) if r > 0 else float(lk.g[n - 1])
            dt = (nxt - L) * A / r
            plan[k] = (L, r, A, nxt)
            if dt < best:
                best, who = dt, k
        f = lambda tt, p=dict(plan), t0=t: tuple(p[k][0] + p[k][1] * (tt - t0) / p[k][2] for k in ("A", "B"))
        if who is None:
            sample(INF, f); break
        sample(t + best, f)
        t += best
        for k in st:
            L, r, A, nxt = plan[k]
            st[k][0] = L + r * best / A
        L, r, A, nxt = plan[who]
        k, lk = who, lakes[who]
        st[k][0] = nxt
        if r > 0 and nxt >= saddle:
            st[k][1], st[k][2] = lk.n_upto(saddle - 1e-9), "full"
        elif r > 0:
            st[k][1], st[k][2] = st[k][1] + 1, "move"
        elif lk.S + inflow[k] - lk.F(st[k][1] - 1) >= 0:
            st[k][2] = "rest"
        else:
            st[k][1], st[k][2] = st[k][1] - 1, "move"
    while ti < len(times):
        out.append(out[-1]); ti += 1
    return out
