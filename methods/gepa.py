"""GEPA-style loop: read the execution trace, not just the score.

Instead of collapsing a rollout into one number, each candidate keeps a
per-example score vector. Mutations are *targeted*: the optimizer reads the
traces of a candidate's worst examples, diagnoses why they failed, and applies
a fix aimed at that failure. Survival is Pareto-based: a candidate that is
best on some slice of the task survives even if its average is worse, which
protects specialists from being averaged away too early.
(Method: https://arxiv.org/abs/2507.19457, code: https://github.com/gepa-ai/gepa.)
"""
from __future__ import annotations

from typing import List, Tuple

from core import MockProposer, SimulatedStudent, SEED_INSTRUCTION


def dominates(a: List[float], b: List[float]) -> bool:
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def pareto_front(pop: List[Tuple[str, List[float]]]) -> List[Tuple[str, List[float]]]:
    front = []
    for cand in pop:
        if not any(dominates(other[1], cand[1]) for other in pop if other is not cand):
            front.append(cand)
    # dedupe by prompt text
    seen, out = set(), []
    for p, v in front:
        if p not in seen:
            seen.add(p)
            out.append((p, v))
    return out


def optimize(student: SimulatedStudent, train, rounds: int = 10, seed: int = 0) -> Tuple[str, float]:
    proposer = MockProposer(seed)
    pop: List[Tuple[str, List[float]]] = [(SEED_INSTRUCTION, student.scores(SEED_INSTRUCTION, [], train))]
    for r in range(rounds):
        parent_prompt, parent_vec = pop[r % len(pop)]
        # find the parent's worst examples and read their full traces
        worst = sorted(range(len(train)), key=lambda i: parent_vec[i])[:2]
        traces = [student.trace(parent_prompt, [], train[i]) for i in worst]
        # reflect on the traces -> targeted fix
        diagnosis = proposer.critique(parent_prompt, traces)
        child = proposer.apply_edit(parent_prompt, diagnosis)
        pop.append((child, student.scores(child, [], train)))
        pop = pareto_front(pop)
    best_prompt, best_vec = max(pop, key=lambda c: sum(c[1]) / len(c[1]))
    return best_prompt, sum(best_vec) / len(best_vec)
