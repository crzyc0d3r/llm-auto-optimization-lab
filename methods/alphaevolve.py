"""AlphaEvolve-style loop: point the propose/score/keep loop at CODE.

Two proposers — one tuned for breadth (fresh random programs), one for depth
(small mutations of the current best) — submit candidate programs. An
automated evaluator scores every candidate (here: MSE against a hidden target
function on sample points). Survivors enter a program database that seeds the
next generation. Works only because correctness is machine-checkable; burns
candidates liberally. (Inspired by DeepMind's AlphaEvolve:
https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/.)

Toy domain: symbolic regression over expression trees built from
{x, integer constants, +, -, *}. Expressions are evaluated structurally —
no eval(), no arbitrary code execution.
"""
from __future__ import annotations

import random
from typing import List, Tuple

Expr = tuple  # ("x",) | ("const", int) | (op, left, right) with op in {"+","-","*"}

OPS = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b}


def evaluate(e: Expr, x: float) -> float:
    if e[0] == "x":
        return x
    if e[0] == "const":
        return float(e[1])
    return OPS[e[0]](evaluate(e[1], x), evaluate(e[2], x))


def render(e: Expr) -> str:
    if e[0] == "x":
        return "x"
    if e[0] == "const":
        return str(e[1])
    return f"({render(e[1])} {e[0]} {render(e[2])})"


def hidden_target(x: float) -> float:
    return 2 * x * x + 3 * x + 1  # what the evolved program should discover


def score(e: Expr, xs: List[float]) -> float:
    """Automated evaluator: negative MSE (higher is better), with a size penalty."""
    try:
        mse = sum((evaluate(e, x) - hidden_target(x)) ** 2 for x in xs) / len(xs)
    except (OverflowError, RecursionError):
        return float("-inf")
    return -mse - 0.01 * size(e)


def size(e: Expr) -> int:
    return 1 if e[0] in ("x", "const") else 1 + size(e[1]) + size(e[2])


def random_expr(rng: random.Random, depth: int = 3) -> Expr:
    if depth == 0 or rng.random() < 0.3:
        return ("x",) if rng.random() < 0.6 else ("const", rng.randint(1, 5))
    op = rng.choice(list(OPS))
    return (op, random_expr(rng, depth - 1), random_expr(rng, depth - 1))


def mutate(e: Expr, rng: random.Random) -> Expr:
    """Depth proposer: replace a random subtree."""
    if e[0] in ("x", "const") or rng.random() < 0.3:
        return random_expr(rng, 2)
    op, l, r = e
    if rng.random() < 0.5:
        return (op, mutate(l, rng), r)
    return (op, l, mutate(r, rng))


def optimize(generations: int = 80, pop_size: int = 16, seed: int = 1,
             verbose: bool = False) -> Tuple[str, float, int]:
    rng = random.Random(seed)
    xs = [i / 2 for i in range(-6, 7)]
    evals = 0

    database: List[Tuple[float, Expr]] = []
    for _ in range(pop_size):  # generation 0: breadth only
        e = random_expr(rng)
        database.append((score(e, xs), e))
        evals += 1

    for g in range(generations):
        database.sort(key=lambda t: t[0], reverse=True)
        database = database[:pop_size]
        parents = [e for _, e in database[:4]]
        children: List[Expr] = []
        for parent in parents:
            children.append(mutate(parent, rng))       # depth proposer
        children.append(random_expr(rng))              # breadth proposer
        for c in children:
            database.append((score(c, xs), c))
            evals += 1
        if verbose and g % 10 == 0:
            best = max(database)
            print(f"  gen {g:3d}: best {render(best[1])} score {best[0]:.4f}")

    best_score, best_expr = max(database)
    return render(best_expr), best_score, evals
