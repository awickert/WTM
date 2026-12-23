#!/usr/bin/env python3
"""bites_series.py <worktree root>: leave out ONE piece of the handed-on series or of the windows at a time (the
method of bites_agate.py), rebuild the unit binary, run the two identity cases (the series' readers; a run of
plain moments taken at once) and note whether one FAILS (it must). The sources are put back after each from
copies and compared at the end. For an sbatch job; writes <root>/bites_series.log."""
import subprocess, sys, shutil, filecmp, re, os
ROOT = sys.argv[1]
SRC = ROOT + "/src/lake_network.hpp"; KEEP = ROOT + "/lake_network.hpp.bites_keep"
CASE = "*taken at once*,lake series*"
W = "src/lake_network.hpp"
BITES = [
 ("windows: the lake's time under water is not moved on", [("        clock[k] += t_now - t; run[k].to_ocean = ocean;\n", "        run[k].to_ocean = ocean;\n")]),
 ("windows: what the lake sent to the ocean is not written back", [("        clock[k] += t_now - t; run[k].to_ocean = ocean;\n", "        clock[k] += t_now - t;\n")]),
 ("windows, one feed: the ocean is not given what was sent up to the first change", [("if (to_ocean) ocean += send_now * (t_first - t_now) + own * (t_last - t_first) + feed.integral(s);", "if (to_ocean) ocean += own * (t_last - t_first) + feed.integral(s);")]),
 ("windows, one feed: the ocean is not given the lake's own rate over the stretch", [("if (to_ocean) ocean += send_now * (t_first - t_now) + own * (t_last - t_first) + feed.integral(s);", "if (to_ocean) ocean += send_now * (t_first - t_now) + feed.integral(s);")]),
 ("windows, one feed: the ocean is not given the integral of what the lake is sent", [("if (to_ocean) ocean += send_now * (t_first - t_now) + own * (t_last - t_first) + feed.integral(s);", "if (to_ocean) ocean += send_now * (t_first - t_now) + own * (t_last - t_first);")]),
 ("windows, several feeds: the ocean is not given what was sent", [("            if (to_ocean) ocean += send_now * (at - t_now);\n", "")]),
 ("windows, one feed: the window is written without the lake's own rate", [("sent_of(k).rate.window(feed, s, own + off)", "sent_of(k).rate.window(feed, s, off)")]),
 ("windows, one feed: the window is written without the feed's offset", [("sent_of(k).rate.window(feed, s, own + off)", "sent_of(k).rate.window(feed, s, own)")]),
 ("windows, one feed: no window is written", [("              if (sends) { sent_of(k).rate.window(feed, s, own + off); wrote = true; }\n", "")]),
 ("windows, one feed: whether the lake would fall is not asked", [("            const bool falls = own + LakeSeries::value_of(off, low) < 0.0;", "            const bool falls = false;")]),
 ("windows, one feed: a lake that would fall takes the whole stretch (the first such change is not looked for)", [("            if (falls) s.hi = feed.first(s, [&](const double sent) { return own + sent < 0.0; });\n", "")]),
 ("windows, several feeds: whether the lake would fall is not asked (along the feed that is followed)", [("              if (own + in < 0.0) break;                      // it would fall at this change: nothing of it is taken", "              if (false) break;")]),
 ("windows, several feeds: whether the lake would fall is not asked (where two feeds change at one moment)", [("              if (own + in < 0.0) {                           // it would fall at this change: nothing of it is taken", "              if (false) {")]),
 ("windows, several feeds: at a change the lake would fall at, the places in the feeds are not put back", [("                for (std::size_t f = 0; f < nf; f++) q_feed[f]->rate.place(q_place[f]);\n                break;", "                break;")]),
 ("windows, several feeds: the feed that is followed is not stopped at the next change of another", [("feed.ahead(t_now, std::min(bound, other), s)", "feed.ahead(t_now, bound, s)")]),
 ("windows, several feeds: the amount the followed feed now sends is not kept", [("              q_sent[lead] = sent;\n", "")]),
 ("windows, several feeds: the place in the followed feed is not moved on", [("            if (e > s.lo) feed.take(s, e - 1);\n", "")]),
 ("windows, several feeds: after two feeds changed at one moment, what they now send is not read again", [("                q_sent[f] = (q_fed_to[f] >= 0 && feed.begun(at)) ? feed.now(at) : 0.0;\n                q_next[f] = feed.next(at);\n              }\n              continue;", "                q_next[f] = feed.next(at);\n              }\n              continue;")]),
 ("windows, several feeds: the sum is made of the followed feed's amount alone", [("              for (std::size_t f = 0; f < nf; f++) in += f == lead ? sent : q_sent[f];\n", "              in = sent;\n")]),
 ("windows: the unit's next arrival does not end a window", [("const double bound = std::min({shed.next(ui), lump_at, tau * (1.0 - 1e-15)});", "const double bound = std::min({lump_at, tau * (1.0 - 1e-15)});")]),
 ("windows: a lump to come does not end a window", [("const double bound = std::min({shed.next(ui), lump_at, tau * (1.0 - 1e-15)});", "const double bound = std::min({shed.next(ui), tau * (1.0 - 1e-15)});")]),
 ("windows: the end of the stage does not end a window", [("const double bound = std::min({shed.next(ui), lump_at, tau * (1.0 - 1e-15)});", "const double bound = std::min({shed.next(ui), lump_at});")]),
 ("windows, one feed: the place in the feed is not moved on", [("              feed.take(s, s.hi - 1);\n", "")]),
 ("windows: what the lake is sent is not written", [("        run[k].in = in_now; in_others[k] = in_now;\n        rate_last[k] = own + in_now;", "        rate_last[k] = own + in_now;")]),
 ("windows: the lake's rate is not written", [("        rate_last[k] = own + in_now;\n        spill[k] = send_now;", "        spill[k] = send_now;")]),
 ("windows: what the lake sends is not written", [("        rate_last[k] = own + in_now;\n        spill[k] = send_now;", "        rate_last[k] = own + in_now;")]),
 ("windows: the last amount the unit sent is not kept", [("        if (wrote) sent_of(k).last = send_now;\n", "")]),
 ("windows: the amounts the feeds now send are not kept", [("        for (std::size_t f = 0; f < q_feed.size(); f++) q_fed_amount[f] = q_feed[f]->rate.now(t_now);\n", "")]),
 ("windows: the spills are told by neither (the clock moved without clock_to, and not on another amount sent)", [("        clock_to(t_now);\n        for (std::size_t f = 0; f < q_feed.size(); f++) q_fed_amount", "        t = t_now;\n        for (std::size_t f = 0; f < q_feed.size(); f++) q_fed_amount"), ("        if (in_now != run[k].in || in_now != in_others[k]) rules.spills_changed();\n", "")]),
 ("windows, several feeds: their sum is written down without the lake's own rate", [("out->rate.note(at, in, own); wrote = true;", "out->rate.note(at, in); wrote = true;")]),
 ("windows, several feeds: nothing is written down", [("              if (sends) { if (!out) out = &sent_of(k); out->rate.note(at, in, own); wrote = true; }\n", "")]),
 ("the walk: what crosses to another part is not written out", [("          if (far_out[k].rate.windows() > 0) far_out[k].rate = far_out[k].rate.plain();\n", "")]),
 ("the walk: the moment the windows stopped before is not taken (the stretch ends at the windows)", [("          const int  how = plain_moments(k, took > 0 ? 1 : std::numeric_limits<long>::max());\n          if (how != WENT_ON) return how;", "          if (took > 0) return NOT_PLAIN;\n          const int  how = plain_moments(k, std::numeric_limits<long>::max());\n          if (how != WENT_ON) return how;")]),
 ("the series: a piece sends what is below nothing (value_of without its floor)", [("static double value_of(const double offset, const double amount) { return std::max(0.0, offset + amount); }", "static double value_of(const double offset, const double amount) { return offset + amount; }")]),
 ("the series: a piece's offset is not added", [("static double value_of(const double offset, const double amount) { return std::max(0.0, offset + amount); }", "static double value_of(const double, const double amount) { return std::max(0.0, amount); }")]),
 ("the series: the reader's place does not move on to the next piece", [("    while (pi_ + 1 < pieces.size() && pieces[pi_ + 1].from <= t) { pi_++; ei_ = pieces[pi_].lo; }\n", "")]),
 ("the series: the reader's place does not move on within a piece", [("    while (ei_ + 1 < p.hi && p.on->at[ei_ + 1].t <= t) ei_++;\n", "    (void)p;\n")]),
 ("the series: the next change is looked for in the present piece only", [("    return pi_ + 1 < pieces.size() ? pieces[pi_ + 1].from : std::numeric_limits<double>::infinity();\n  }\n  // Every change in order", "    return std::numeric_limits<double>::infinity();\n  }\n  // Every change in order")]),
 ("the series: a stretch does not stop at its bound", [("    s.piece = p; s.lo = lo; s.hi = hi;", "    s.piece = p; s.lo = lo; s.hi = pieces[p].hi; (void)hi;")]),
 ("the series: a stretch does not go on to the next piece", [("    else { if (++p == pieces.size()) return false; lo = pieces[p].lo; }", "    else return false;")]),
 ("the series: the least of a stretch is taken over the first of its entries only", [("  double low(const Stretch& s) const { return pieces[s.piece].on->least_in(s.lo, s.hi); }", "  double low(const Stretch& s) const { return pieces[s.piece].on->least_in(s.lo, s.lo + 1); }")]),
 ("the entries: the tree of minima leaves out its right-hand entries", [("      if (hi & 1) m = std::min(m, low_[--hi]);\n", "      if (hi & 1) --hi;\n")]),
 ("the entries: the running integral is not a difference", [("    return sum_[to] - sum_[from];", "    return sum_[to];")]),
 ("the series: the integral of a stretch leaves out the offset", [("return p.offset * (at[s.hi - 1].t - at[s.lo].t) + p.on->integral(s.lo, s.hi - 1);", "return p.on->integral(s.lo, s.hi - 1);")]),
 ("the series: where a piece sends nothing somewhere, its integral is still taken from the running sum", [("    if (!(p.offset + p.on->least < 0.0) || !(p.offset + low(s) < 0.0)) return p.offset", "    if (true) return p.offset")]),
 ("the series: two windows that follow each other on the same entries with another offset are joined", [("pieces.back().on == shown.on && pieces.back().hi == s.lo && pieces.back().offset == offset) { pieces.back().hi = s.hi; return; }", "pieces.back().on == shown.on && pieces.back().hi == s.lo) { pieces.back().hi = s.hi; return; }")]),
 ("the series: an entry of its own under another offset joins the piece before", [("pieces.back().on == mine_.get() && pieces.back().hi == n && pieces.back().offset == offset) pieces.back().hi = n + 1;", "pieces.back().on == mine_.get() && pieces.back().hi == n) pieces.back().hi = n + 1;")]),
 ("windows, one feed: the least is never the stretch's own (only the smallest amount of all the entries)", [("            if (off + low < 0.0 || own + LakeSeries::value_of(off, low) < 0.0) low = feed.low(s);\n", "")]),
 ("windows, one feed: the smallest amount of all the entries is taken as larger than it is", [("            double       low = feed.on(s)->least;\n", "            double       low = feed.on(s)->least + 1.0;\n")]),
 ("the series: a bound that falls in a piece is not looked for", [("    if (!(at[hi - 1].t < bound))                             // the bound falls in the piece: the first entry at or after it\n", "    if (false)\n")]),
 ("the series: a window does not keep the entries it stands on", [("    if (stands_on_.empty() || stands_on_.back().get() != shown.on) stands_on_.push_back(feed.keeps(shown));\n", "")]),
 ("windows, one feed: a lake stands on a feed's piece that sends nothing somewhere", [("            if (off + low < 0.0) {                            // the feed's piece sends nothing somewhere in it: left to the moments\n              if (timing) timing->quiet_refused++;\n              break;\n            }\n", "")]),
]
shutil.copyfile(SRC, KEEP)
orig = open(SRC).read()
log = open(ROOT + "/bites_series.log", "w")
def say(x):
    print(x, flush=True); log.write(x + "\n"); log.flush()
def build():
    b = subprocess.run("make -C " + ROOT + "/build -j8 test_dmda.x 2>&1 | grep -E 'error|Built target test_dmda'", shell=True, capture_output=True, text=True)
    return b.stdout
def case():
    try:
        r = subprocess.run([ROOT + "/build/test_dmda.x", "-tc=" + CASE], capture_output=True, text=True, timeout=600)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return 99, "TIMED OUT (the walk does not end)"
for name, reps in BITES:
    for old, new in reps:
        assert orig.count(old) == 1, (name, orig.count(old))
for name, reps in BITES:
    s = orig
    for old, new in reps:
        s = s.replace(old, new)
    open(SRC, "w").write(s)
    b = build()
    if "Built target" not in b:
        say("BITE  " + name + ": DOES NOT BUILD: " + b.strip()[:300])
    else:
        rc, out = case()
        fails = re.findall(r"ERROR: (?:CHECK|REQUIRE)\( (.*?) \) is NOT correct", out)
        threw = "THREW" if "threw exception" in out or "exception" in out.lower() else ""
        say("BITE  " + name + ": " + ("FAILS" if rc != 0 else "PASSES (does NOT bite)") + "; failed checks: " + str(sorted(set(fails))) + " " + threw + (" " + out[-60:].strip() if rc == 99 else ""))
    shutil.copyfile(KEEP, SRC)
assert filecmp.cmp(SRC, KEEP, shallow=False)
b = build(); rc, out = case()
say("RESTORED: the header is byte for byte the kept copy; the two cases " + ("pass" if rc == 0 else "FAIL") + "; " + " | ".join(l[:260] for l in out.splitlines() if l.startswith("LAKE ")))
os.remove(KEEP)
