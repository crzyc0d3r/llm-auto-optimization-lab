"""MIPROv2-style loop: jointly tune the instruction AND the few-shot demos.

Demos are not hand-picked: the program is run over labeled data and the runs
that reached the correct answer are kept as demonstration candidates
(bootstrapping). Candidate instructions are generated up front, then a
surrogate-guided search (a tiny TPE-like stand-in for Bayesian optimization)
looks for the (instruction, demo-set) pair that scores best *together*.
(As in DSPy's MIPROv2 optimizer, https://github.com/stanfordnlp/dspy.)
"""
from __future__ import annotations

import random
from typing import List, Sequence, Tuple

from core import Example, MockProposer, SimulatedStudent, SEED_INSTRUCTION


def bootstrap_demos(student: SimulatedStudent, train: Sequence[Example]) -> List[Example]:
    """Keep the training runs the seed program already gets right; if the seed
    program is too weak to solve anything, fall back to the easiest labeled
    examples (they are the ones a bootstrap run would crack first)."""
    pool = [ex for ex in train if student.p_correct(SEED_INSTRUCTION, 0, ex) > 0.5]
    if not pool:
        pool = sorted(train, key=lambda ex: ex.difficulty)[:3]
    return pool


def optimize(student: SimulatedStudent, train, n_instructions: int = 10,
             n_trials: int = 40, seed: int = 0) -> Tuple[str, List[Example], float]:
    rng = random.Random(seed)
    proposer = MockProposer(seed)

    demo_pool = bootstrap_demos(student, train)
    instructions = [SEED_INSTRUCTION] + [proposer.new_instruction() for _ in range(n_instructions - 1)]

    trials: List[Tuple[float, int, Tuple[int, ...]]] = []  # (score, instr_idx, demo_uids)

    def sample_config() -> Tuple[int, List[Example]]:
        if len(trials) >= 12 and rng.random() < 0.5:
            # exploit: sample near the good half of past trials (TPE-lite)
            good = sorted(trials, reverse=True)[: max(2, len(trials) // 3)]
            _, instr_idx, demo_uids = good[rng.randrange(len(good))]
            demos = [ex for ex in demo_pool if ex.uid in demo_uids]
            if demos and rng.random() < 0.5:
                demos = demos[:-1]  # small perturbation
            elif len(demos) < 3 and demo_pool:
                extra = demo_pool[rng.randrange(len(demo_pool))]
                if extra not in demos:
                    demos.append(extra)
            return instr_idx, demos
        k = rng.randint(0, min(3, len(demo_pool)))
        return rng.randrange(len(instructions)), rng.sample(demo_pool, k)

    for _ in range(n_trials):
        instr_idx, demos = sample_config()
        score = student.accuracy(instructions[instr_idx], demos, train)
        trials.append((score, instr_idx, tuple(ex.uid for ex in demos)))

    best_score, best_idx, best_uids = max(trials)
    best_demos = [ex for ex in demo_pool if ex.uid in best_uids]
    return instructions[best_idx], best_demos, best_score
