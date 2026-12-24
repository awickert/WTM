#!/usr/bin/env python3
"""Generate or check a golden (expected-results) reference for a WTM run.

A golden reference pins the water table produced by a run we believe correct
(captured at n=1, which is deterministic -- no cross-rank reduction noise).
Unlike the n=1-vs-n=N consistency tests, this catches regressions that perturb
*every* rank count equally, e.g. a change to the physics or the solve. It is a
CHANGE DETECTOR, not a proof of physical correctness: if the model's behavior
changes on purpose, regenerate the references (run.sh --generate) and review the
diff.

Usage:
  golden.py generate <tif_prefix> <ref.txt> [config] [reason] [commit]
  golden.py check    <tif_prefix> <ref.txt> [tol]
  golden.py truth    <tif_prefix> <truth.txt> <config> <reason> <commit> <check_tif_prefix> <dt s> <check dt s> <wall s>
  golden.py pin      <ref.txt> <truth.txt> <config>   (pins the committed reference's own distance in its header)
  golden.py fixcfg   <config> <dt s>        (rewrites a case config in place to FIXED steps of dt; see fixed_steps_config)

TWO NUMBERS PER CASE (2026-12-26; tests/golden/README.md). The 1e-6 m check is a GUARD AGAINST UNINTENDED CHANGE: the
run must reproduce its reference. The DISTANCE FROM TRUTH is the case's ACCURACY: the run's table against the same case
at fixed steps fine enough to have converged (truth/<case>.txt), over land, median and largest. A suite passes its
truth file and the run's config in the environment (GOLDEN_TRUTH, GOLDEN_RUNCFG); check() then prints the distance and
generate() pins it in the reference, refusing a reference whose largest distance moved by more than
DISTANCE_CHANGE_FRACTION of the pinned one unless GOLDEN_ACCEPT_DISTANCE=1.

The reference is a plain-text full-precision dump of the final-output raster
(git-diffable). Comparison treats nodata as NaN and NaN==NaN as equal.
"""
import os
import sys
import glob
import numpy as np

try:
    import rasterio
except ImportError:
    sys.stderr.write("rasterio required for golden.py\n")
    sys.exit(2)

DEFAULT_TOL = 1e-6  # metres; above FP-reduction noise, below any real change
# A REGENERATED REFERENCE MAY NOT MOVE THE CASE'S ACCURACY BY MORE THAN THIS SHARE without being told to
# (GOLDEN_ACCEPT_DISTANCE=1): the largest distance from truth of the new reference against the one pinned in the old.
# Andy, 2026-12-26, on the proposal of benchmark/minneopa/results.txt, 61 (m).
DISTANCE_CHANGE_FRACTION = 0.10


def last_tif(prefix):
    # Delegates to the shared guard: many matches are expected (one per cycle) and the last is the
    # one wanted, but ONLY if every match belongs to this stem. `fsm_runoff_` would also match
    # `fsm_runoff_hi_...`, and since 'h' sorts after a digit the last match would be the WRONG
    # fixture. Safe today only because PREFIX carries an `_n<ranks>_` infix that separates them --
    # a property of the naming, not of this function, so assert it rather than rely on it.
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    import wtm_volume as VOL
    return VOL.latest_output(prefix)


def read_field(prefix):
    with rasterio.open(last_tif(prefix)) as s:
        a = s.read(1).astype(np.float64)
        nod = s.nodata
    return np.where(a == nod, np.nan, a) if nod is not None else a


def provenance(cfg, reason, commit):
    """The header lines that say WHERE THIS REFERENCE CAME FROM (#85).

    A reference IS the assertion -- every golden comparison is "the model still agrees with this
    file" -- so a reference that cannot say what produced it is a number without provenance sitting at
    the centre of a test. This suite has already been burned by exactly that gap: the `transient`
    reference was once captured from a run that NEVER FINISHED (bit-exactly the masked initial water
    table), so the case asserted output == input and passed vacuously for its whole life, until
    309dbf0 required exit 0 AND an output at the configured total_time.

    THE CONFIG HASH IS THE PART A MACHINE CAN CHECK. Commit, date and reason are prose a reader
    evaluates; the sha256 of the config that produced the reference can be compared against the config
    a later check is running, which turns "was this regolded under different settings" from a question
    into a measurement. check() reports it on FAILURE, where it is needed.
    """
    import hashlib, datetime
    h = "unknown"
    if cfg and os.path.exists(cfg):
        h = hashlib.sha256(open(cfg, "rb").read()).hexdigest()[:16]
    out = ["# provenance (#85) -- what produced this reference:",
           f"#   generated : {datetime.date.today().isoformat()}",
           f"#   commit    : {commit or 'unknown'}",
           f"#   config    : {cfg or 'unknown'}  sha256:{h}",
           f"#   reason    : {reason}"]
    # THE COMMAND that wrote it, when the suite passes it (golden_lib.sh sets GOLDEN_COMMAND): with the binary's
    # commit and the config it is what reproduces the reference. Added 2026-12-24; earlier references carry no such line.
    if os.environ.get("GOLDEN_COMMAND"):
        out.append(f"#   command   : {os.environ['GOLDEN_COMMAND']}")
    return "\n".join(out) + "\n"


def read_provenance(ref):
    """Return the reference's provenance comment block, or a line saying it has none."""
    out = []
    with open(ref) as f:
        for line in f:
            if not line.startswith("#"):
                break
            out.append(line.rstrip("\n"))
    body = [l for l in out if "provenance" in l or l.startswith("#   ")]
    return body or ["# (this reference records no provenance)"]


def config_value(cfg, key):
    """The value of a two-space-indented key of a case config (io.source, io.region, io.time_start, time.total)."""
    import re
    m = re.search(r"(?m)^  " + key + r": *'?\"?([^'\"#\n]*?)'?\"? *(#.*)?$", open(cfg).read())
    if not m:
        raise SystemExit(f"golden.py: no `{key}` in {cfg}")
    return m.group(1).strip()


def land_mask(cfg):
    """LAND, for the distance from truth: the case's own mask raster == 1 (io.source/io.region_io.time_start_mask.tif)."""
    path = os.path.join(config_value(cfg, "source"), f"{config_value(cfg, 'region')}_{config_value(cfg, 'time_start')}_mask.tif")
    with rasterio.open(path) as s:
        return s.read(1) == 1


def distance_from_truth(field, truth, cfg):
    """THE DISTANCE FROM TRUTH, the one definition: |table - truth| over land; (median, largest, row, col)."""
    t = load_ref(truth)
    land = land_mask(cfg)
    if field.shape != t.shape or land.shape != t.shape:
        raise SystemExit(f"golden.py: shapes differ: run {field.shape}, truth {t.shape}, land {land.shape}")
    ok = land & np.isfinite(field) & np.isfinite(t)
    d = np.where(ok, np.abs(field - t), 0.0)
    r, c = np.unravel_index(int(np.argmax(d)), d.shape)
    return float(np.median(d[ok])), float(d[r, c]), int(r), int(c)


def distance_line(dist):
    m, L, r, c = dist
    return f"distance from truth: median {m:.3e}, largest {L:.3e} m (at row {r}, col {c})"


def pinned_distance(ref):
    """The largest distance from truth pinned in a reference's header, or None."""
    import re
    if not os.path.exists(ref):
        return None
    for line in read_provenance(ref):
        m = re.search(r"#   distance  : median (\S+) largest (\S+) at row", line)
        if m:
            return float(m.group(2))
    return None


def truth_from_env():
    t, c = os.environ.get("GOLDEN_TRUTH"), os.environ.get("GOLDEN_RUNCFG")
    return (t, c) if t and c and os.path.exists(t) else (None, None)


def fixed_steps_config(cfg, dt):
    """A case config at FIXED steps of dt seconds, for the truth: in solver.time_step, mode fixed and dt, the adaptive-only
    keys removed and error_tol stated as the 0.1 that mode: fixed resolves to (inert; the declared-config check reads it); time.report_interval a time ("2yr") so that the reports stay at 2-yr marks at any dt. Everything else
    as the case states it. Only the time_step block is touched (output.trace has a `dt:` key too)."""
    import re
    lines = open(cfg).read().split("\n")
    a = next(k for k, l in enumerate(lines) if re.match(r"^  time_step:", l))
    b = next((k for k in range(a + 1, len(lines)) if re.match(r"^ {0,2}\S", lines[k])), len(lines))
    block, out, skip = lines[a + 1:b], [], False
    seen = {"mode": 0, "dt": 0}
    for l in block:
        m = re.match(r"^    (\w+): ", l)
        if m:
            skip = m.group(1) in ("dt_min", "dt_max", "grow", "shrink", "grow_if_niter_leq", "max_retries", "norm")
            if m.group(1) == "mode":
                l = "    mode: fixed   # THE TRUTH: fixed steps (golden.py fixed_steps_config)"; seen["mode"] += 1
            elif m.group(1) == "dt":
                l = f"    dt: {dt}   # THE TRUTH: the rung"; seen["dt"] += 1
            elif m.group(1) == "error_tol":
                l = "    error_tol: 0.1   # the value resolved under mode: fixed; no controller branch runs"
        elif not re.match(r"^ {5,}#", l):
            skip = False
        if not skip:
            out.append(l)
    if seen["mode"] == 0:
        out.insert(0, "    mode: fixed   # THE TRUTH: fixed steps (golden.py fixed_steps_config)")
    s = "\n".join(lines[:a + 1] + out + lines[b:])
    s, j = re.subn(r"(?m)^  report_interval: .*$", '  report_interval: "2yr"   # THE TRUTH: reports at 2-yr marks at any dt', s)
    if seen["dt"] != 1 or seen["mode"] > 1 or j != 1:
        raise SystemExit(f"golden.py fixcfg: {cfg}: time_step dt {seen['dt']}, mode {seen['mode']}, report_interval {j} lines")
    open(cfg, "w").write(s)


def write_truth(prefix, truth, cfg, reason, commit, check_prefix, dt, check_dt, wall):
    """THE TRUTH FILE: the reference format, with the rung, its cost, and how far the check rung is from it."""
    a = read_field(prefix)
    b = read_field(check_prefix)
    land = land_mask(cfg)
    ok = land & np.isfinite(a) & np.isfinite(b)
    d = np.where(ok, np.abs(a - b), 0.0)
    r, c = np.unravel_index(int(np.argmax(d)), d.shape)
    total = config_value(cfg, "total")
    yr = float(total[:-2]) if total.endswith("yr") else float("nan")
    steps = yr * 31536000.0 / float(dt)
    with open(truth, "w") as f:
        f.write(f"# WTM golden TRUTH; shape={a.shape[0]}x{a.shape[1]} (rows x cols); values row-major, %.17g\n")
        f.write(provenance(cfg, reason, commit))
        f.write(f"#   rung      : dt {dt} s (1/{31536000 // int(dt)} yr), fixed steps; {steps:.0f} steps, {float(wall):.1f} s\n")
        f.write(f"#   check     : dt {check_dt} s (1/{31536000 // int(check_dt)} yr): median {np.median(d[ok]):.3e}, "
                f"largest {d[r, c]:.3e} m (at row {r}, col {c}) against the rung\n")
        for row in a:
            f.write(" ".join("nan" if np.isnan(v) else repr(float(v)) for v in row) + "\n")
    print(f"  wrote {truth}: rung {dt} s, {steps:.0f} steps, {float(wall):.1f} s; check rung {check_dt} s within "
          f"{np.median(d[ok]):.3e} / {d[r, c]:.3e} m (median / largest) of it")


def distance_header(dist, truth):
    import hashlib
    sha = hashlib.sha256(open(truth, "rb").read()).hexdigest()[:16]
    return (f"#   distance  : median {dist[0]:.6e} largest {dist[1]:.6e} at row {dist[2]} col {dist[3]} "
            f"(truth {os.path.relpath(truth)} sha256:{sha})\n")


def pin(ref, truth, cfg):
    """PIN the distance of a committed reference's OWN field from its truth into the reference's header (a new or
    replaced `#   distance` line); the values are not touched. For references written before the distance existed."""
    lines = open(ref).read().split("\n")
    dist = distance_from_truth(load_ref(ref), truth, cfg)
    lines = [l for l in lines if not l.startswith("#   distance  :")]
    k = max(i for i, l in enumerate(lines) if l.startswith("#"))
    lines.insert(k + 1, distance_header(dist, truth).rstrip("\n"))
    open(ref, "w").write("\n".join(lines))
    print(f"  pinned {ref}: {distance_line(dist)}")


def generate(prefix, ref, cfg=None, reason=None, commit=None):
    # A REGOLD WITHOUT A STATED REASON IS REFUSED. #55 regolded five references each with a reason, but
    # the reasons live only in commit messages -- so the files themselves could not say why they
    # changed. Requiring it here puts the reason where the number is, and makes a silent regold
    # impossible rather than merely discouraged.
    if not reason:
        sys.stderr.write("golden.py generate: a REASON is required -- say why this reference is being\n"
                         "  (re)generated. It is written into the file, because a reference IS an\n"
                         "  assertion and an assertion that cannot say where it came from is a number\n"
                         "  without provenance. Pass it as argv[4] or set GOLDEN_REASON.\n")
        sys.exit(2)
    a = read_field(prefix)
    # THE DISTANCE FROM TRUTH IS PINNED WITH THE REFERENCE, and a regeneration may not move it by more than
    # DISTANCE_CHANGE_FRACTION of the pinned value without being told to (GOLDEN_ACCEPT_DISTANCE=1).
    dline = None
    truth, runcfg = truth_from_env()
    if truth:
        import hashlib
        dist = distance_from_truth(a, truth, runcfg)
        old = pinned_distance(ref)
        print(f"  {os.path.basename(ref)}: new {distance_line(dist)}"
              + (f"; pinned largest {old:.3e} m" if old is not None else "; nothing pinned before"))
        if old is not None and abs(dist[1] - old) > DISTANCE_CHANGE_FRACTION * old \
                and os.environ.get("GOLDEN_ACCEPT_DISTANCE") != "1":
            sys.stderr.write(f"  REFUSED: {ref}: the largest distance from truth would move from {old:.3e} to {dist[1]:.3e} m, "
                             f"by {abs(dist[1] - old) / old:.1%} (more than DISTANCE_CHANGE_FRACTION = "
                             f"{DISTANCE_CHANGE_FRACTION:.0%} of the pinned value). The case's ACCURACY would change: bring it to "
                             f"Andy, and write it with GOLDEN_ACCEPT_DISTANCE=1 once accepted.\n")
            sys.exit(3)
        dline = distance_header(dist, truth)
    with open(ref, "w") as f:
        f.write(f"# WTM golden reference; shape={a.shape[0]}x{a.shape[1]} (rows x cols); values row-major, %.17g\n")
        f.write(provenance(cfg, reason, commit))
        if dline:
            f.write(dline)
        for row in a:
            f.write(" ".join("nan" if np.isnan(v) else repr(float(v)) for v in row) + "\n")
    print(f"  wrote {ref} ({a.shape[0]}x{a.shape[1]})")


def load_ref(ref):
    rows = []
    with open(ref) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            rows.append([np.nan if t == "nan" else float(t) for t in line.split()])
    return np.array(rows, dtype=np.float64)


def check(prefix, ref, tol):
    a = read_field(prefix)
    b = load_ref(ref)
    if a.shape != b.shape:
        print(f"  shape mismatch: run {a.shape} vs ref {b.shape}", file=sys.stderr)
        return 1
    both_nan = np.isnan(a) & np.isnan(b)
    d = np.abs(np.where(both_nan, 0.0, a - b))
    # A NaN in exactly one of the two is a mismatch.
    one_nan = np.isnan(a) ^ np.isnan(b)
    d = np.where(one_nan, np.inf, d)
    maxd = float(np.nanmax(d)) if d.size else 0.0
    # The case's ACCURACY beside its regression guard (not asserted): the distance from truth, and the pinned one.
    truth, runcfg = truth_from_env()
    if truth:
        old = pinned_distance(ref)
        print(f"    {distance_line(distance_from_truth(a, truth, runcfg))}"
              + (f"; pinned largest {old:.3e} m" if old is not None else "; none pinned"))
    if maxd > tol:
        print(f"  golden mismatch: max|delta|={maxd:.3e} > tol={tol:.1e}", file=sys.stderr)
        # A FAILING GOLDEN IS THE MOMENT THE PROVENANCE IS WORTH HAVING. The question a reader has is
        # "is this reference still the right thing to compare against", and that is decided by what
        # produced it -- which commit, under which config, and why it was last written. Printing it
        # here saves the git archaeology that was the ONLY route before #85.
        for line in read_provenance(ref):
            print(f"  {line}", file=sys.stderr)
        return 1
    return 0


def main():
    if len(sys.argv) < 4:
        sys.stderr.write(__doc__)
        return 2
    mode, prefix, ref = sys.argv[1], sys.argv[2], sys.argv[3]
    if mode == "generate":
        #  argv: generate <prefix> <ref> [config] [reason] [commit]
        #  reason also accepted via GOLDEN_REASON so run.sh can require it once for a whole regold.
        cfg    = sys.argv[4] if len(sys.argv) > 4 else None
        reason = sys.argv[5] if len(sys.argv) > 5 else os.environ.get("GOLDEN_REASON")
        commit = sys.argv[6] if len(sys.argv) > 6 else os.environ.get("GOLDEN_COMMIT")
        generate(prefix, ref, cfg, reason, commit)
        return 0
    if mode == "truth":
        #  argv: truth <prefix> <truth.txt> <config> <reason> <commit> <check_prefix> <dt> <check_dt> <wall>
        write_truth(prefix, ref, *sys.argv[4:12])
        return 0
    if mode == "pin":
        #  argv: pin <ref> <truth> <config>   (here `prefix` is the reference and `ref` the truth)
        pin(prefix, ref, sys.argv[4])
        return 0
    if mode == "fixcfg":
        #  argv: fixcfg <config> <dt>   (here `prefix` is the config and `ref` the dt)
        fixed_steps_config(prefix, ref)
        return 0
    if mode == "check":
        tol = float(sys.argv[4]) if len(sys.argv) > 4 else DEFAULT_TOL
        return check(prefix, ref, tol)
    sys.stderr.write(f"unknown mode {mode}\n")
    return 2


if __name__ == "__main__":
    sys.exit(main())
