"""sheet_clock_proto.py: THE SHARED FLAT CLOCK, PROTOTYPE (2026-12-26, branch even-sheet; src/extended_fsm.hpp, LakeSheetClock).

Run: python3 benchmark/minneopa/sheet_clock_proto.py (pure Python, a few seconds). On 2026-12-26: 24 of 24 trials the same
cells arrived in the same order, the largest difference of an arrival 1.124e-15 of the stage.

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
    new = clock(cells, R0, L, surf, dry, tau)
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

if __name__ == "__main__":
    tau = 3.15e7
    w = 0.0
    for seed in range(4):
        for fg in (0.0, 0.5, 1.0):
            for below in (0.5, 3.0):
                w = max(w, trial(seed, 200, fg, tau, below))
    print("WORST", w)
