#!/usr/bin/env python3
"""perf_lines.py <perf script output, .gz or plain> <binary>

The samples of `perf record -g` attributed to functions and to file:line, the frames inlined at each address
included (addr2line -a -f -i on every address of every call chain of the binary). Made for the extended
FillSpillMerge's passes (benchmark/minneopa/agate_efsm_passes.sbatch); it reads `perf script -F ip,sym,symoff,dso`.

Prints, with the number of samples and their share of all samples:
  SELF  by the innermost frame of the sampled address (function, file:line)
  INCL  by file:line of src/ (each line counted once a sample, wherever it is in the stack, inlined or called)
  FUNC  by function, inclusive, the same way
A return address is looked up one byte back (the call, not the instruction after it).
"""
import gzip, re, subprocess, sys
from collections import Counter

src, binary = sys.argv[1], sys.argv[2]
frame = re.compile(r"^\s*([0-9a-f]+)\s+(.*?)\s+\((.*)\)\s*$")
opener = gzip.open if src.endswith(".gz") else open
samples, cur = [], []
with opener(src, "rt", errors="replace") as f:
    for line in f:
        m = frame.match(line)
        if m:
            cur.append((int(m.group(1), 16), m.group(2), m.group(3)))
        elif not line.strip():
            if cur:
                samples.append(cur)
            cur = []
if cur:
    samples.append(cur)
n = len(samples)
print(f"PERFLINES samples {n} ({n / 999.0:.1f} s at 999 Hz) from {src}")
bname = binary.rsplit("/", 1)[-1]
addrs = set()
for s in samples:
    for i, (ip, sym, dso) in enumerate(s):
        if dso.endswith(bname):
            addrs.add(ip if i == 0 else ip - 1)
addrs = sorted(addrs)
print(f"PERFLINES unique addresses in {bname}: {len(addrs)}")
p = subprocess.run(["addr2line", "-a", "-f", "-i", "-C", "-e", binary], input="\n".join(f"{a:x}" for a in addrs) + "\n",
                   stdout=subprocess.PIPE, universal_newlines=True)   # (python 3.6 on Agate: no capture_output)
chain, at, lines = {}, None, p.stdout.splitlines()
i = 0
while i < len(lines):
    l = lines[i]
    if re.fullmatch(r"0x[0-9a-f]+", l):
        at = int(l, 16); chain[at] = []; i += 1; continue
    fn = l; loc = lines[i + 1] if i + 1 < len(lines) else "??:0"
    loc = re.sub(r" \(discriminator \d+\)", "", loc)
    loc = loc.rsplit("/src/", 1)[-1] if "/src/" in loc else loc.rsplit("/", 1)[-1]
    fn = re.sub(r"\(.*", "", fn)[:90]
    chain[at].append((fn, loc))   # innermost first
    i += 2

def expand(s):   # outermost first: (function, file:line)
    out = []
    for i, (ip, sym, dso) in enumerate(s):
        if dso.endswith(bname):
            fr = chain.get(ip if i == 0 else ip - 1, [(sym, "??")])
            out.extend(fr)                               # innermost first within the address
        else:
            out.append((re.sub(r"\+0x[0-9a-f]+$", "", sym), dso.rsplit("/", 1)[-1]))
    return list(reversed(out))

self_c, incl_l, incl_f = Counter(), Counter(), Counter()
for s in samples:
    st = expand(s)
    if not st:
        continue
    self_c[st[-1]] += 1
    seen_l, seen_f = set(), set()
    for fn, loc in st:
        if loc not in seen_l and re.search(r"\.(hpp|cpp|h):\d+$", loc):
            incl_l[loc] += 1; seen_l.add(loc)
        if fn not in seen_f:
            incl_f[fn] += 1; seen_f.add(fn)

def show(tag, c, k):
    for key, v in c.most_common(k):
        key = " | ".join(key) if isinstance(key, tuple) else key
        print(f"{tag} {v:8d} {100.0 * v / n:6.2f}% {v / 999.0:8.2f}s  {key}")

show("SELF", self_c, 120)
show("FUNC", incl_f, 150)
show("INCL", incl_l, 400)
