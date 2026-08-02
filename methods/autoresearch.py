"""AutoResearch-style loop: commit-or-revert experiments on a training script.

An agent edits a machine-learning training setup, runs a FIXED-BUDGET
experiment, commits the change if the metric improved, and reverts it if it
did not. Because only improvements are ever committed, the "codebase" moves
in one direction and the commit journal doubles as a readable log of what
worked. Tradeoffs baked in: it is greedy (can park in a local optimum) and it
requires deterministic, comparable experiments. (Popularized by Andrej
Karpathy's autonomous overnight-optimization runs on his own training code.)

The "training script" here is a simulated run whose final validation loss is
a deterministic function of its config — including a latent attention bug
that costs 0.35 loss until a specific edit fixes it.
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Tuple

Config = Dict[str, object]

BASELINE: Config = {"lr": 3e-3, "warmup": 0, "init_scale": 1.5, "attention_bug_fixed": False}

EDITS: List[Tuple[str, Config]] = [
    ("halve the learning rate", {"lr": 0.5}),                     # multiplicative
    ("double the learning rate", {"lr": 2.0}),
    ("add lr warmup steps", {"warmup": 200}),                     # additive
    ("scale down weight init", {"init_scale": 0.6}),              # multiplicative
    ("scale up weight init", {"init_scale": 1.4}),
    ("fix off-by-one in attention mask", {"attention_bug_fixed": True}),
]


def run_experiment(cfg: Config) -> float:
    """Fixed five-minute-budget training run, simulated. Lower loss = better."""
    lr, warmup = float(cfg["lr"]), int(cfg["warmup"])
    init = float(cfg["init_scale"])
    loss = 1.0
    loss += (math.log10(lr) - math.log10(1e-3)) ** 2 * 0.30   # best lr ~1e-3
    loss += 0.12 if warmup == 0 else 0.0                       # warmup helps
    loss += (init - 0.8) ** 2 * 0.25                           # best init ~0.8
    loss += 0.0 if cfg["attention_bug_fixed"] else 0.35        # the hidden bug
    return round(loss, 6)


def apply_edit(cfg: Config, delta: Config) -> Config:
    new = dict(cfg)
    for k, v in delta.items():
        if k in ("lr", "init_scale") and isinstance(v, float) and k in new:
            new[k] = float(new[k]) * v
        else:
            new[k] = v
    return new


def optimize(iterations: int = 25, seed: int = 0, verbose: bool = False) -> Tuple[Config, float, List[str]]:
    rng = random.Random(seed)
    cfg = dict(BASELINE)
    best_loss = run_experiment(cfg)
    journal: List[str] = [f"baseline: val loss {best_loss:.4f}"]
    for i in range(iterations):
        desc, delta = EDITS[rng.randrange(len(EDITS))]   # agent proposes an edit
        candidate = apply_edit(cfg, delta)
        loss = run_experiment(candidate)                 # fixed-budget experiment
        if loss < best_loss:                             # commit
            cfg, best_loss = candidate, loss
            journal.append(f"commit {len(journal):02d}: {desc} -> val loss {loss:.4f}")
            if verbose:
                print(f"  [commit] {desc}: {loss:.4f}")
        # else: git reset --hard (revert); nothing enters the journal
    return cfg, best_loss, journal
