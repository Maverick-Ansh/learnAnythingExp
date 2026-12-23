"""Text form of a Level 1 model, the only thing an Architect may emit. Parsed by regex, never executed.

    actions: 0=north 1=wait 2=activate 3=east 4=south 5=west
    zuv: if r0>=1 and b==1 -> r0-=1, r1+=1
    zuv: -> y=2
"""
from __future__ import annotations

import re

from .gridworld import CAP, FIELDS, OPS, SWM


class Reject(ValueError):
    pass


TEST = re.compile(r"^(r0|r1|b|t)\s*(>=|==|<=)\s*([0-3])$")
WRITE = re.compile(r"^(r0|r1|b|t|y)\s*(\+=|-=|=)\s*([0-3])$")
LINE = re.compile(r"^([a-z]{3})\s*:\s*(?:if\s+(.+?)\s*)?->\s*(.+)$")


def grammar(names) -> str:
    """Regex for a complete rules block body, used for constrained decoding. It fixes the form, never the content."""
    test = r"((r0|r1)(>=|==|<=)[0-2]|b==[01]|t(>=|==|<=)[0-3])"
    write = r"((r0|r1)(\+=|-=)[12]|(r0|r1)=[0-2]|flip b|b=[01]|t=[0-3]|y=[12])"
    return rf"(({'|'.join(names)}): (if {test}( and {test}){{0,2}} )?-> (nothing|{write}(, {write}){{0,3}})\n){{6,14}}```"


def render(m: SWM, names) -> str:
    out = ["actions: " + " ".join(f"{a}={OPS[o]}" for a, o in enumerate(m.ops))]
    for tile, tests, writes in m.clauses:
        g = " and ".join(f"{FIELDS[i]}{c}{v}" for i, c, v in tests)
        w = [f"flip {FIELDS[i]}" if k == "^" else f"{FIELDS[i]}={v}" if k == "=" else f"{FIELDS[i]}{'+' if v > 0 else '-'}={abs(v)}"
             for i, k, v in writes]
        out.append(f"{names[tile]}: " + (f"if {g} " if g else "") + "-> " + (", ".join(w) or "nothing"))
    return "\n".join(out)


def parse(text: str, names, max_clauses: int = 14) -> SWM:
    """Strict: any malformed line rejects the whole model. Nothing is guessed or filled in."""
    if len(text) > 4000:
        raise Reject("too long")
    ops, clauses, index = None, [], {n: i for i, n in enumerate(names)}
    for raw in text.strip().splitlines():
        line = raw.split("#")[0].strip()
        if not line:
            continue
        if line.startswith("actions:"):
            pairs = dict(re.findall(r"([0-5])\s*=\s*([a-z]+)", line))
            if sorted(pairs) != list("012345") or sorted(pairs.values()) != sorted(OPS):
                raise Reject("actions line must assign each of north south east west activate wait to one id")
            ops = tuple(OPS.index(pairs[str(a)]) for a in range(6))
            continue
        m = LINE.match(line)
        if not m or m[1] not in index:
            raise Reject(f"cannot read line: {line[:80]}")
        tests = []
        for x in re.split(r"\s+and\s+", m[2]) if m[2] else []:
            t = TEST.match(x.strip())
            if not t:
                raise Reject(f"bad condition: {x[:40]}")
            tests.append((FIELDS.index(t[1]), t[2], int(t[3])))
        writes = []
        for x in [] if m[3].strip() == "nothing" else m[3].split(","):
            x = x.strip()
            w = WRITE.match(x)
            if x == "flip b":
                writes.append((2, "^", 1))
            elif w and int(w[3]) <= CAP[FIELDS.index(w[1])] and (w[1] not in "by" or w[2] == "="):
                i, v = FIELDS.index(w[1]), int(w[3])
                writes.append((i, "=", v) if w[2] == "=" else (i, "+", v if w[2] == "+=" else -v))
            else:
                raise Reject(f"bad effect: {x[:40]}")
        if len(tests) > 3 or len({w[0] for w in writes}) != len(writes):
            raise Reject(f"too many conditions or a field written twice: {line[:80]}")
        clauses.append((index[m[1]], tuple(tests), tuple(writes)))
    if ops is None:
        raise Reject("missing actions line")
    if len(clauses) > max_clauses:
        raise Reject("too many rules")
    return SWM(ops, tuple(clauses))
