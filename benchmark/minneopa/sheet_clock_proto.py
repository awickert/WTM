"""sheet_clock_proto.py: THE SHARED FLAT CLOCK, PROTOTYPE (2026-12-26, branch even-sheet; src/extended_fsm.hpp, LakeSheetClock).

Run: python3 benchmark/minneopa/sheet_clock_proto.py (pure Python, about a minute). On 2026-12-26, against the re-plan,
for each of two forms of the clock (the first, each cell with its own entry exponential; and SheetClock, LakeSheetClock
line for line: one exponential u for all, K per cell, the earliest ramp arrival by the least ratio, advance in pieces of
300 T) and each of two stages (a year; 1000 years, 1280 T): 24 of 24 trials the same cells arrived in the same order;
the largest difference of an arrival 1.124e-15 and 9.33e-17 of the stage (first form), 1.419e-15 and 9.35e-17 (SheetClock).

A lake gives to a ground of N cells with room (GIVING, the lake covers what the losing cells lack). Two ways to find
when each cell reaches its surface:
  REPLAN  today's partition: at every arrival every room cell is brought to now on its old give and planned again on
          the new one, with the path of src/evaporation_path.hpp (LineRamp, pondable false), copied line for line.
  CLOCK   one common number per regime carries the sheet: below the extinction depth D(t) = int s dt (no evaporation:
          the cell's stored water is its own straight line plus D), on the ramp beta(t), beta' = s - beta/T (the
          sheet as the ramp's evaporation answers it: the cell is its own exponential plus beta). No cell is planned
          again; the next arrival is found by a scan of closed forms.
Prints, for each trial, the arrivals' order agreement and the largest difference of arrival time, relative to tau.
"""
import math, random, sys

def path(S, q, dur, land, surf, dry):
    """evaporation_path, LineRamp branch, pondable false (above = land). Returns (stored_end, evaporated, first)."""
    span = surf - dry
    E = 0.0; left = dur; first = 0.0 if S >= surf else -1.0
    for guard in range(16):
        if not (left > 1e-12 * dur):
            break
        if S > surf:
            r = q - land
            if r >= 0.0 or S + r * left >= surf:
                S += r * left; E += land * left; left = 0.0
            else:
                tc = (S - surf) / (-r); E += land * tc; S = surf; left -= tc
        elif S == surf and q >= land:
            if q > land:
                S += (q - land) * left; E += land * left
            else:
                E += q * left
            left = 0.0
        elif S < dry or (S == dry and q <= 0.0):
            if q <= 0.0 or S + q * left <= dry:
                S += q * left; left = 0.0
            else:
                left -= (dry - S) / q; S = dry
        else:
            T = span / land; eq = dry + span * q / land
            t_hit = -1.0; target = 0.0
            if eq > surf:
                target = surf; t_hit = T * math.log((eq - S) / (eq - surf))
            elif eq < dry:
                target = dry; t_hit = T * math.log((S - eq) / (dry - eq))
            if t_hit >= 0.0 and t_hit <= left:
                E += q * t_hit - (target - S); S = target; left -= t_hit
                if target == surf and first < 0.0:
                    first = dur - left
            else:
                Sn = S - (eq - S) * math.expm1(-left / T); E += q * left - (Sn - S); S = Sn; left = 0.0
    return S, E, first

def lacks(q, L):
    return L - q if q < L else 0.0

def replan(cells, R0, L, surf, dry, tau):
    """cells: list of (area, q, S0). Returns [(t, index)] arrivals in order."""
    n = len(cells)
    S = [c[2] for c in cells]; base = [0.0] * n; give = [0.0] * n; arr = [math.inf] * n
    room = [S[i] < surf for i in range(n)]
    lack = sum(a * lacks(q, L) for a, q, _ in cells)
    out = []; t = 0.0
    while True:
        # settle every room cell to t
        for i in range(n):
            if not room[i]:
                continue
            if arr[i] <= t:
                S[i] = surf; room[i] = False; out.append((arr[i], i))
                continue
            dur = t - base[i]
            if dur > 0.0:
                p = path(S[i], cells[i][1] + give[i], dur, L, surf, dry)
                S[i] = min(p[0], surf)
            base[i] = t
        R = R0 + sum(a * (q - L) for (a, q, _), r in zip(cells, room) if not r and q >= L)
        A = sum(a for (a, _, _), r in zip(cells, room) if r)
        if A <= 0.0 or R < lack:
            break
        s = (R - lack) / A
        nxt = math.inf
        for i in range(n):
            if not room[i]:
                continue
            a, q, _ = cells[i]
            give[i] = lacks(q, L) + s
            p = path(S[i], q + give[i], tau - t, L, surf, dry)
            arr[i] = t + p[2] if (p[0] > surf and p[2] >= 0.0) else math.inf
            if arr[i] <= t:           # full the instant it is planned
                arr[i] = t
            nxt = min(nxt, arr[i])
        if nxt >= tau:
            break
        t = nxt
    return out

def clock(cells, R0, L, surf, dry, tau):
    n = len(cells)
    span = surf - dry; T = span / L; xd = dry - surf
    x0 = [c[2] - surf for c in cells]
    room = [x0[i] < 0.0 for i in range(n)]
    lack = sum(a * lacks(q, L) for a, q, _ in cells)
    Q = [q + lacks(q, L) for _, q, _ in cells]        # what reaches the cell beside the sheet
    b = [Q[i] - L for i in range(n)]                  # ... less the land rate: the ramp's own drive
    # per cell: regime 'A' (below dry: x = zA + QA*(t - t0) + D(t) - D(t0)) or 'B' (x = beta(t) + bT + K e^{-(t-te)/T})
    reg = ['A' if x0[i] < xd else 'B' for i in range(n)]
    ta = [0.0] * n; xa = list(x0); Da = [0.0] * n     # A: entry time, x there, D there
    te = [0.0] * n; Kc = [0.0] * n; be = [0.0] * n    # B: entry time, K, beta there
    for i in range(n):
        if reg[i] == 'B':
            te[i] = 0.0; Kc[i] = x0[i] - b[i] * T; be[i] = 0.0
    t = 0.0; D = 0.0; beta = 0.0; s = 0.0
    out = []
    def xB(i, t, beta):
        return beta - math.exp(-(t - te[i]) / T) * be[i] + b[i] * T + Kc[i] * math.exp(-(t - te[i]) / T)
    while True:
        R = R0 + sum(a * (q - L) for (a, q, _), r in zip(cells, room) if not r and q >= L)
        A = sum(a for (a, _, _), r in zip(cells, room) if r)
        if A <= 0.0 or R < lack:
            break
        s = (R - lack) / A
        # the next arrival under s, from each cell's closed form
        best = math.inf; who = []
        for i in range(n):
            if not room[i]:
                continue
            if reg[i] == 'A':
                x = xa[i] + Q[i] * (t - ta[i]) + (D - Da[i])
                tx = (xd - x) / (Q[i] + s)                 # to the extinction depth
                rest_x = xd
            else:
                x = xB(i, t, beta); tx = 0.0; rest_x = x
            k = (s + b[i]) * T
            if k <= 0.0:
                continue
            arrive = t + tx + T * math.log1p(-rest_x / k)
            if arrive < best - 1e-300:
                best = arrive; who = [i]
            elif arrive == best:
                who.append(i)
        if best >= tau:
            break
        # advance the common numbers to best, moving cells that cross the extinction depth on the way
        dt = best - t
        for i in range(n):
            if room[i] and reg[i] == 'A':
                x = xa[i] + Q[i] * (t - ta[i]) + (D - Da[i])
                tx = (xd - x) / (Q[i] + s)
                if tx <= dt:
                    # crosses at t + tx: into B with x = xd there
                    tc = t + tx
                    bc = s * T + (beta - s * T) * math.exp(-tx / T)
                    reg[i] = 'B'; te[i] = tc; be[i] = bc; Kc[i] = xd - b[i] * T - 0.0
                    # x(t') = beta(t') - e^{-(t'-tc)/T} bc + bT + (xd - bT) e^{-(t'-tc)/T}
        D += s * dt
        beta = s * T + (beta - s * T) * math.exp(-dt / T)
        t = best
        for i in who:
            room[i] = False; out.append((t, i))
    return out

class SheetClock:
    """LakeSheetClock of src/extended_fsm.hpp, line for line (the K form, the least ratio, advance in pieces)."""
    def __init__(self, cells, L, surf, dry):
        self.T = (surf - dry) / L; self.xd = dry - surf
        self.c = []
        for i, (a, q, S0) in enumerate(cells):
            lk = lacks(q, L); Q = q + lk
            self.c.append(dict(i=i, Q=Q, b=Q - L, x0=S0 - surf, K=0.0, ramp=S0 >= dry))
        self.t0 = self.t = 0.0; self.D = 0.0; self.beta = 0.0; self.u = 1.0; self.s = 0.0
        for e in self.c:
            e['K'] = e['x0'] - e['b'] * self.T
    def x_now(self, e):
        return self.beta + e['b'] * self.T + e['K'] * self.u if e['ramp'] else e['x0'] + e['Q'] * (self.t - self.t0) + self.D
    def advance(self, to):
        dt = to - self.t
        if not dt > 0.0:
            return
        T = self.T
        if dt > 300.0 * T:
            self.advance(self.t + 300.0 * T); self.advance(to); return
        sT = self.s * T
        for e in self.c:
            if e['ramp']:
                continue
            x = self.x_now(e); up = e['Q'] + self.s
            if not up > 0.0 or x + up * dt < self.xd:
                continue
            tc = max(0.0, (self.xd - x) / up)
            uc = self.u * math.exp(-tc / T); bc = sT + (self.beta - sT) * math.exp(-tc / T)
            e['K'] = (self.xd - bc - e['b'] * T) / uc; e['ramp'] = True
        self.D += self.s * dt
        self.beta = sT + (self.beta - sT) * math.exp(-dt / T)
        self.u *= math.exp(-dt / T)
        self.t = to
        if self.u < 1e-150:
            for e in self.c:
                if e['ramp']:
                    e['K'] *= self.u
            self.u = 1.0
    def next(self, until):
        T = self.T; fronts = []; best_r = math.inf
        for at, e in enumerate(self.c):
            if not e['ramp']:
                continue
            k = (self.s + e['b']) * T
            if not k > 0.0:
                continue
            r = max(0.0, -self.x_now(e) / k)
            if r < best_r:
                best_r = r; fronts = [at]
            elif r == best_r:
                fronts.append(at)
        best = self.t + T * math.log1p(best_r) if best_r < math.inf else math.inf
        for at, e in enumerate(self.c):
            if e['ramp']:
                continue
            up = e['Q'] + self.s; k = (self.s + e['b']) * T
            if not up > 0.0 or not k > 0.0:
                continue
            when = self.t + max(0.0, (self.xd - self.x_now(e)) / up) + T * math.log1p(-self.xd / k)
            if when < best:
                best = when; fronts = [at]
            elif when == best:
                fronts.append(at)
        if not best < until:
            return math.inf, []
        return best, fronts

def clock_cpp(cells, R0, L, surf, dry, tau):
    sc = SheetClock([c for c in cells], L, surf, dry)
    sc.c = [e for e in sc.c if cells[e['i']][2] < surf]
    lack = sum(a * lacks(q, L) for a, q, _ in cells)
    gas = sum(a * (q - L) for a, q, S0 in cells if not S0 < surf and q >= L)
    area = sum(cells[e['i']][0] for e in sc.c)
    out = []
    while sc.c:
        R = R0 + gas
        if not (R > 0.0 and R >= lack):
            break
        sc.s = (R - lack) / area
        best, fronts = sc.next(tau)
        if best == math.inf:
            break
        sc.advance(best)
        for at in sorted(fronts, reverse=True):
            e = sc.c[at]; a, q, _ = cells[e['i']]
            out.append((sc.t, e['i']))
            if q >= L:
                gas += a * (q - L)
            area -= a
            sc.c[at] = sc.c[-1]; sc.c.pop()
    out.sort()
    return out

def trial(seed, n, frac_gain, tau, below):
    rnd = random.Random(seed)
    L = 0.64 / 3.15e7; surf = 0.0; dry = -0.25 * 2.0   # porosity 0.25, extinction depth 2 m
    cells = []
    for i in range(n):
        a = 900.0
        q = L * (1.0 + rnd.uniform(0.05, 0.6)) if rnd.random() < frac_gain else L * rnd.uniform(0.0, 0.9)
        S0 = -0.25 * rnd.uniform(0.01, below)              # m of stored water below the surface
        cells.append((a, q, S0))
    lack = sum(a * lacks(q, L) for a, q, _ in cells)
    R0 = lack + 900.0 * n * L * 0.3                      # the lake covers what they lack, and gives a sheet
    old = replan(cells, R0, L, surf, dry, tau)
    new = clock_cpp(cells, R0, L, surf, dry, tau) if CPP else clock(cells, R0, L, surf, dry, tau)
    m = min(len(old), len(new))
    same_set = sorted(i for _, i in old) == sorted(i for _, i in new)
    worst = 0.0
    tn = {i: t for t, i in new}
    for t, i in old:
        if i in tn:
            worst = max(worst, abs(t - tn[i]) / tau)
    order_same = [i for _, i in old] == [i for _, i in new]
    # ties: arrivals within 1e-12 tau of each other may swap
    print(f"seed {seed} n {n} gaining {frac_gain:.1f} below {below} m: arrivals old {len(old)} new {len(new)}, same set {same_set}, "
          f"same order {order_same}, largest |dt|/tau {worst:.3e}")
    return worst

CPP = False
if __name__ == "__main__":
    for CPP in (False, True):
        print("CLOCK", "as LakeSheetClock is written (K form, least ratio)" if CPP else "first form (entry beta)")
        for tau in (3.15e7, 3.15e10):                      # a year, and 1000 years (1280 time constants: advance in pieces, rebase)
            w = 0.0
            for seed in range(4):
                for fg in (0.0, 0.5, 1.0):
                    for below in (0.5, 3.0):
                        w = max(w, trial(seed, 200, fg, tau, below))
            print("WORST", tau, w)
