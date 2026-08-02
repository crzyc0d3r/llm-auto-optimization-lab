"""Shared machinery for the optimization loops.

Every method in this lab follows the same skeleton:

    an LLM proposes a change -> an evaluator scores it -> best changes are kept

To make the loops runnable, deterministic, and free, the "LLM being optimized"
is a *simulated student*: its per-example success probability is a transparent
function of measurable prompt features (role, reasoning directive, output
format, task keywords, demos, length) plus seeded noise. The "LLM that
proposes changes" is a *mock proposer* that assembles/mutates instructions
from component pools. Swap either for a real model by implementing the same
two call signatures.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

# ---------------------------------------------------------------- task data

@dataclass(frozen=True)
class Example:
    uid: int
    text: str
    answer: int          # ground truth (word count)
    difficulty: float    # 0 = easy .. 1 = hard


_SENTENCES = [
    "The cat sleeps", "I saw a dog and a cat near the old bridge yesterday",
    "Rain", "She quickly finished the surprisingly difficult crossword puzzle",
    "A man a plan a canal Panama", "Numbers like 3 and 7 are words too",
    "Do you think it will rain on Tuesday", "Yes", "The quick brown fox jumps over the lazy dog",
    "Counting words is harder than it looks when punctuation appears, isn't it",
    "One two three four five six seven", "To be or not to be that is the question",
    "I I I said it thrice", "Short ones like a and I still count",
    "The committee unanimously approved the controversial infrastructure proposal",
    "Hyphenated well-known words trip up naive counters",
]


def make_dataset() -> List[Example]:
    rng = random.Random(1234)
    data = []
    for i, s in enumerate(_SENTENCES):
        difficulty = min(1.0, 0.15 + 0.05 * len(s.split()) / 3 + rng.random() * 0.45)
        data.append(Example(i, s, len(s.split()), round(difficulty, 3)))
    return data


def split(data: Sequence[Example]) -> Tuple[List[Example], List[Example]]:
    return list(data[::2]), list(data[1::2])  # even -> train, odd -> test


# ------------------------------------------------------- prompt components

COMPONENTS: Dict[str, str] = {
    "role": "You are a careful text-analysis assistant.",
    "reasoning": "Think step by step before answering.",
    "format": "Answer with only the final number.",
    "keywords": "Count every word, including short ones like 'a' and 'I'.",
    "check": "Double-check your count before responding.",
}
WEIGHTS = {"role": 0.10, "reasoning": 0.15, "format": 0.12, "keywords": 0.08, "check": 0.05}
BASE_QUALITY = 0.35
SEED_INSTRUCTION = "Count the words in the sentence."


def present_components(prompt: str) -> List[str]:
    probes = {
        "role": ("you are",),
        "reasoning": ("step by step", "think"),
        "format": ("only the final number", "answer with only"),
        "keywords": ("including short ones", "every word"),
        "check": ("double-check", "verify"),
    }
    low = prompt.lower()
    return [c for c, keys in probes.items() if any(k in low for k in keys)]


def missing_components(prompt: str) -> List[str]:
    have = set(present_components(prompt))
    return [c for c in COMPONENTS if c not in have]


# ------------------------------------------------------- simulated student

def _noise(*parts: object) -> float:
    """Deterministic pseudo-noise in [-1, 1] from a hash of the parts."""
    h = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(h[:4], "big") / 2**31 - 1.0


class Budget:
    """Counts every per-example evaluation the optimizer spends."""

    def __init__(self) -> None:
        self.evals = 0


class SimulatedStudent:
    def __init__(self, budget: Budget):
        self.budget = budget

    def prompt_quality(self, prompt: str, n_demos: int) -> float:
        q = BASE_QUALITY + sum(WEIGHTS[c] for c in present_components(prompt))
        q += min(0.05 * n_demos, 0.12)
        if len(prompt) > 420:  # verbosity hurts
            q -= min(0.15, 0.001 * (len(prompt) - 420))
        return q

    def p_correct(self, prompt: str, n_demos: int, ex: Example) -> float:
        q = self.prompt_quality(prompt, n_demos)
        p = q - 0.38 * ex.difficulty + 0.04 * _noise(prompt, n_demos, ex.uid)
        self.budget.evals += 1
        return max(0.02, min(0.98, p))

    def scores(self, prompt: str, demos: Sequence[Example], data: Sequence[Example]) -> List[float]:
        return [self.p_correct(prompt, len(demos), ex) for ex in data]

    def accuracy(self, prompt: str, demos: Sequence[Example], data: Sequence[Example]) -> float:
        s = self.scores(prompt, demos, data)
        return sum(s) / len(s)

    def trace(self, prompt: str, demos: Sequence[Example], ex: Example) -> str:
        """A rich execution trace an optimizer can diagnose (GEPA-style)."""
        p = self.p_correct(prompt, len(demos), ex)
        missing = missing_components(prompt)
        verdict = "SUCCEEDED" if p > 0.5 else "FAILED"
        why = f"prompt lacks: {', '.join(missing)}" if missing else "prompt covers all known features"
        return f"[{verdict} p={p:.2f}] on '{ex.text}' (difficulty {ex.difficulty}); {why}"


# ------------------------------------------------------------ mock proposer

class MockProposer:
    """Stands in for the optimizer LLM: writes/mutates candidate instructions."""

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def new_instruction(self, inherit_from: Sequence[str] = ()) -> str:
        keep = set()
        for parent in inherit_from:
            keep |= set(present_components(parent))
        for c in COMPONENTS:
            if self.rng.random() < (0.75 if c in keep else 0.35):
                keep.add(c)
            elif c in keep and self.rng.random() < 0.15:
                keep.discard(c)  # occasional exploration downward
        parts = [SEED_INSTRUCTION] + [COMPONENTS[c] for c in COMPONENTS if c in keep]
        self.rng.shuffle(parts[1:])
        return " ".join(parts)

    def critique(self, prompt: str, traces: Sequence[str]) -> List[str]:
        """Textual-gradient stand-in: which components do the failures implicate?"""
        return missing_components(prompt)

    def apply_edit(self, prompt: str, critique: Sequence[str]) -> str:
        if not critique:
            return prompt
        pick = critique[self.rng.randrange(len(critique))]
        return f"{prompt} {COMPONENTS[pick]}"


def render_leaderboard(board: Sequence[Tuple[float, str]], k: int = 5) -> str:
    top = sorted(board, reverse=True)[:k]
    lines = [f"  {s:.3f}  {p[:80]}" for s, p in top]
    return "\n".join(lines) if lines else "  (empty)"
