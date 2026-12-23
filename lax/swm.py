"""The Architect's artifact at Level 0: `step(s, a)` as a literal table of four expression rows.

Model output is untrusted, so it is parsed to an AST and *interpreted* over a tiny whitelist.
There is no exec, eval or compile anywhere. Anything outside the grammar is rejected with a reason.
"""
from __future__ import annotations

import ast
import re

from .tritworld import K, M, N, STATES


class Reject(ValueError):
    pass


def _expr(node, s, depth=0):
    if depth > 12:
        raise Reject("expression too deep")
    if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 9:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_expr(node.operand, s, depth + 1)
    if isinstance(node, ast.BinOp):
        a, b = _expr(node.left, s, depth + 1), _expr(node.right, s, depth + 1)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Mod):
            if b != M:
                raise Reject("only % 3 is allowed")
            return a % M
    if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "s"
            and isinstance(node.slice, ast.Constant) and type(node.slice.value) is int
            and 0 <= node.slice.value < N):
        return s[node.slice.value]
    raise Reject(f"not allowed in an expression: {ast.unparse(node)[:60]}")


def extract(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S)
    blocks = [b for b in blocks if "def step" in b]
    if not blocks:
        raise Reject("no ```python block containing def step")
    return blocks[-1]


def compile_table(code: str) -> tuple:
    """Validate the program and evaluate it on all 81 x 4 inputs. Raises Reject."""
    if len(code) > 4000:
        raise Reject("program too long")
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
        raise Reject(f"syntax error: {e}")
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "step"]
    if len(fns) != 1 or len(tree.body) != 1:
        raise Reject("the block must contain exactly one function, step(s, a), and nothing else")
    body = [n for n in fns[0].body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
    if [x.arg for x in fns[0].args.args] != ["s", "a"] or len(body) != 1 or not isinstance(body[0], ast.Return):
        raise Reject("step(s, a) must have a single return statement")
    v = body[0].value
    if not (isinstance(v, ast.Subscript) and isinstance(v.slice, ast.Name) and v.slice.id == "a"
            and isinstance(v.value, (ast.Tuple, ast.List)) and len(v.value.elts) == K):
        raise Reject("return must be a literal tuple of four rows indexed by [a]")
    for row in v.value.elts:
        if not isinstance(row, (ast.Tuple, ast.List)) or len(row.elts) != N:
            raise Reject("each row must be a tuple of four expressions")
    table = []
    for s in STATES:
        rows = []
        for a, row in enumerate(v.value.elts):
            out = tuple(_expr(e, s) for e in row.elts)
            if any(x not in (0, 1, 2) for x in out):
                raise Reject(f"action {a} on {list(s)} gives {list(out)}; values must stay in 0..2 (use % 3)")
            rows.append(out)
        table.append(tuple(rows))
    return tuple(table)


def score(table: tuple, truth: tuple, probes: list) -> dict:
    """Accuracy on transitions NOT in the probes, plus how many whole actions are exactly right."""
    seen = {(s, a) for s, a, _ in probes}
    ok = n = 0
    for i, s in enumerate(STATES):
        for a in range(K):
            if (s, a) not in seen:
                n += 1
                ok += table[i][a] == truth[i][a]
    exact = sum(all(table[i][a] == truth[i][a] for i in range(len(STATES))) for a in range(K))
    return {"unseen_acc": ok / n, "actions_exact": exact}


def contradictions(table: tuple, probes: list) -> list:
    from .tritworld import INDEX
    return [(s, a, t, table[INDEX[s]][a]) for s, a, t in probes if table[INDEX[s]][a] != t]
