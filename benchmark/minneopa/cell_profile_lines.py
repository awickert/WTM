#!/usr/bin/env python3
"""cell_profile_lines.py <profile dir> <binary> : every sampled address of the binary, with its source stack.

Reads <profile dir>/flat.perf through `perf script`, counts the samples at each address of wtm.x, asks addr2line for
the inline stack of each address and objdump for its instruction. Writes <profile dir>/address_lines.tsv:
samples, address, symbol (mangled), mnemonic, then the stack from the innermost inlined line outwards, as
function@file:line joined by ' < '. The shares of results.txt, section 62, are sums over this table.
A sample is charged to the instruction the counter reported, which may be one or a few after the one that stalled.
"""
import collections, os, re, subprocess, sys

d, binary = sys.argv[1], sys.argv[2]
base = os.path.basename(binary)
count, total, elsewhere = collections.Counter(), 0, collections.Counter()
p = subprocess.Popen(["perf", "script", "-i", d + "/flat.perf", "--no-demangle", "-F", "ip,sym,dso"],
                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True)
for row in p.stdout:
    m = re.match(r"\s*([0-9a-f]+)\s+(.*)\s+\((.*)\)\s*$", row)
    if not m:
        continue
    total += 1
    if os.path.basename(m.group(3)) == base:
        count[(int(m.group(1), 16), m.group(2))] += 1
    else:
        elsewhere[(os.path.basename(m.group(3)), m.group(2))] += 1
mnemonic = {}
dis = subprocess.Popen(["objdump", "-d", "--no-show-raw-insn", binary], stdout=subprocess.PIPE, universal_newlines=True)
for row in dis.stdout:
    m = re.match(r"\s*([0-9a-f]+):\s+(\S+)", row)
    if m:
        mnemonic[int(m.group(1), 16)] = m.group(2)
addresses = sorted({a for a, _ in count})
out = subprocess.run(["addr2line", "-a", "-i", "-f", "-e", binary], input="\n".join("0x%x" % a for a in addresses),
                     stdout=subprocess.PIPE, universal_newlines=True).stdout.splitlines()
stack, here, i = {}, None, 0
while i < len(out):
    if out[i].startswith("0x"):
        here = int(out[i], 16); stack[here] = []; i += 1
    else:
        stack[here].append(out[i][:80] + "@" + os.path.basename(out[i + 1].split(" (")[0])); i += 2
with open(d + "/address_lines.tsv", "w") as f:
    f.write("# samples in all: %d; in %s: %d\n" % (total, base, sum(count.values())))
    for (a, s), n in sorted(count.items()):
        f.write("%d\t%x\t%s\t%s\t%s\n" % (n, a, s, mnemonic.get(a, "?"), " < ".join(stack.get(a, ["?"]))))
    for (o, s), n in elsewhere.most_common(80):
        f.write("%d\t-\t%s\t-\t%s\n" % (n, s, o))
print("CELLREP addresses: %d samples, %d of them in %s at %d addresses" % (total, sum(count.values()), base, len(addresses)))
