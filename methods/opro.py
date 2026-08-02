"""OPRO-style loop: the LLM *is* the optimizer.

Each round, the proposer is handed a meta-prompt containing the leaderboard of
past instructions and their scores, and asked to write a stronger instruction.
The new instruction is scored and appended to the board. No gradients, no
labels beyond a score. (Method introduced in "Large Language Models as
Optimizers", https://arxiv.org/abs/2309.03409.)
"""
from __future__ import annotations

from typing import List, Tuple

from core import MockProposer, SimulatedStudent, SEED_INSTRUCTION, render_leaderboard

META_PROMPT = """Your task: write a better instruction for a word-counting assistant.
Below are past instructions with their accuracy scores (higher is better):
{leaderboard}
Write one new instruction that should score higher."""


def optimize(student: SimulatedStudent, train, rounds: int = 12, seed: int = 0,
             verbose: bool = False) -> Tuple[str, List[Tuple[float, str]]]:
    proposer = MockProposer(seed)
    board: List[Tuple[float, str]] = [(student.accuracy(SEED_INSTRUCTION, [], train), SEED_INSTRUCTION)]
    for r in range(rounds):
        meta = META_PROMPT.format(leaderboard=render_leaderboard(board))
        if verbose and r == 0:
            print(meta)
        top_instructions = [p for _, p in sorted(board, reverse=True)[:3]]
        candidate = proposer.new_instruction(inherit_from=top_instructions)
        board.append((student.accuracy(candidate, [], train), candidate))
    best_score, best = max(board)
    return best, board
