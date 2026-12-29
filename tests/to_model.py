#!/usr/bin/env python3
"""REWRITE A CONFIG FOR ONE OF THE TWO TIME-STEPPING MODELS, as text: comments and @TOKENS@ stay as they are.

    to_model.py fully_coupled|sequentially_coupled [section.key=value ...] < in.yaml > out.yaml

  * the `model:` line is set, or added above the first section;
  * every key that belongs to the other model is dropped, with its comment, and so is a section that
    this leaves empty;
  * each section.key=value is then stated: replaced where the config has the key, added at the end of
    its section where it has not. The value may carry a comment: 'dev.lake_owners=cells   # why'.

WHICH KEY BELONGS TO WHICH MODEL is read from model_keys() in src/parameters.cpp, the table the model
itself refuses by, so there is no second list here to fall out of step with it. The third model, the BVP
(model: bvp), is not a target here: its keys are stated on their own (bvp_schema(), src/parameters.cpp) and its
configs are written as BVP configs. Its section, which the table gives to it whole, is dropped like any key of
another model.

It does not choose values. A suite that runs one config under both models states, in its own run.sh, what
the other model needs; tests/config_identity.py then holds the result to what the run resolved. Converting
to `sequentially_coupled` without a routing is refused, as the model would refuse it.
"""
import re
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parent.parent / "src" / "parameters.cpp"
KEY = re.compile(r"^( *)([A-Za-z_]\w*):(.*)$")
TOKEN = re.compile(r"^@\w+@\s*(#.*)?$")   # a line that run.sh fills in whole: its column says nothing


def ownership(text=None):
    """{key: model} from model_keys(): the keys of one time-stepping model, and the BVP's section."""
    text = SOURCE.read_text() if text is None else text
    start = text.index("ModelKey>& model_keys() {")
    table = text[start:text.index("return keys;", start)]
    owned = dict(re.findall(r'\{"([\w.]+)",\s*\{"(fully_coupled|sequentially_coupled|bvp)"', table))
    if not owned:
        sys.exit("to_model.py: no keys found in model_keys(), src/parameters.cpp")
    return owned


def indent(line):
    return len(line) - len(line.lstrip(" "))


def entries(lines):
    """[(path, first line, one past the last line)] of every key: its children and its comment included."""
    out, stack = [], []
    for i, line in enumerate(lines):
        m = KEY.match(line)
        if not m:
            continue
        depth = len(m[1])
        while stack and stack[-1][0] >= depth:
            stack.pop()
        path = ".".join([s[1] for s in stack] + [m[2]])
        stack.append((depth, m[2]))
        # What follows and is indented further is this key's: a child, or its comment carried over. A blank
        # line, or a line run.sh fills in whole, is inside only if something of the key's comes after it.
        end = i + 1
        for j in range(i + 1, len(lines)):
            if not lines[j].strip() or TOKEN.match(lines[j]):
                continue
            if indent(lines[j]) <= depth:
                break
            end = j + 1
        out.append((path, i, end))
    return out


def find(lines, path):
    return next(((a, b) for p, a, b in entries(lines) if p == path), None)


def drop(lines, path):
    """Remove a key, then any section left with no key in it. Returns the lines removed for the key."""
    at = find(lines, path)
    if at is None:
        return []
    gone = lines[at[0]:at[1]]
    del lines[at[0]:at[1]]
    parent = path.rpartition(".")[0]
    if parent:
        a, b = find(lines, parent)
        value = KEY.match(lines[a])[3].split("#")[0].strip()
        if not value and all(l.lstrip().startswith("#") or not l.strip() for l in lines[a + 1:b]):
            drop(lines, parent)
    return gone


def state(lines, path, value):
    parent, _, key = path.rpartition(".")
    if parent and find(lines, parent) is None:
        state(lines, parent, "")
    at = find(lines, path)
    pad = " " * (2 * path.count("."))
    if parent and at is None:
        a, b = find(lines, parent)
        children = [x for p, x, _ in entries(lines) if p.rpartition(".")[0] == parent]
        pad = " " * (indent(lines[children[0]]) if children else indent(lines[a]) + 2)
    elif at is not None:
        pad = " " * indent(lines[at[0]])
    line = f"{pad}{key}:" + (f" {value}" if value else "")
    if at is not None:
        lines[at[0]:at[1]] = [line]
    else:
        lines.insert(find(lines, parent)[1] if parent else len(lines), line)


def to_model(text, model, stated=()):
    owned = ownership()
    lines = text.split("\n")
    at = find(lines, "model")
    if at:
        lines[at[0]:at[1]] = [f"model: {model}"]
    else:
        tops = [a for p, a, _ in entries(lines) if "." not in p]
        lines.insert(tops[0] if tops else len(lines), f"model: {model}")
    for key, value in stated:
        if owned.get(key, model) != model:
            sys.exit(f"to_model.py: '{key}' belongs to model: {owned[key]}")
        state(lines, key, value)
    for key, owner in owned.items():
        if owner != model:
            drop(lines, key)
    # Both models take surface_water.routing, and the fully coupled one only as `off`: it stays only where it was asked for.
    if model == "fully_coupled" and "surface_water.routing" not in dict(stated):
        drop(lines, "surface_water.routing")
    if model == "sequentially_coupled":
        routing = find(lines, "surface_water.routing")
        if (routing is None and not any("@ROUTING" in l for l in lines)) or \
                (routing and re.search(r":\s*in_solve\b", lines[routing[0]])):
            sys.exit("to_model.py: model: sequentially_coupled needs surface_water.routing=continuous|impulse|off")
    return "\n".join(lines)


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("fully_coupled", "sequentially_coupled"):
        sys.exit(__doc__)
    stated = []
    for a in sys.argv[2:]:
        key, eq, value = a.partition("=")
        if not eq:
            sys.exit(f"to_model.py: '{a}' is not section.key=value")
        stated.append((key, value))
    sys.stdout.write(to_model(sys.stdin.read(), sys.argv[1], stated))


if __name__ == "__main__":
    main()
