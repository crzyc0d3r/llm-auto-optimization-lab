"""TextGrad-style loop: backpropagation, but the gradients are sentences.

The system is a graph where nodes are pieces of text and edges are LLM calls.
After a forward pass is scored, natural-language criticism flows *backward*
through the graph so each component learns what it specifically got wrong,
and an optimizer step edits each node's text. Interface mirrors a PyTorch
training loop. (As in TextGrad, https://github.com/zou-group/textgrad.)
"""
from __future__ import annotations

from typing import List, Tuple

from core import MockProposer, SimulatedStudent, SEED_INSTRUCTION


class TextParam:
    """A trainable piece of text (like a tensor with requires_grad=True)."""

    def __init__(self, value: str, role: str):
        self.value = value
        self.role = role
        self.grad: List[str] = []


class TwoNodePipeline:
    """instruction -> refinement; the composed prompt is what the student sees."""

    ROLE_OWNERSHIP = {  # which node is responsible for which prompt feature
        "instruction": ["role", "reasoning", "keywords"],
        "refinement": ["format", "check"],
    }

    def __init__(self):
        self.instruction = TextParam(SEED_INSTRUCTION, "instruction")
        self.refinement = TextParam("Respond concisely.", "refinement")

    def forward(self) -> str:
        return f"{self.instruction.value} {self.refinement.value}"

    def backward(self, proposer: MockProposer, traces: List[str]) -> None:
        """Route the textual gradient to the node that owns each missing piece."""
        criticism = proposer.critique(self.forward(), traces)
        for node in (self.instruction, self.refinement):
            node.grad = [c for c in criticism if c in self.ROLE_OWNERSHIP[node.role]]

    def step(self, proposer: MockProposer) -> None:
        for node in (self.instruction, self.refinement):
            if node.grad:
                node.value = proposer.apply_edit(node.value, node.grad)
                node.grad = []


def optimize(student: SimulatedStudent, train, steps: int = 6, seed: int = 0) -> Tuple[str, float]:
    proposer = MockProposer(seed)
    pipe = TwoNodePipeline()
    best_prompt, best_score = pipe.forward(), student.accuracy(pipe.forward(), [], train)
    for _ in range(steps):
        prompt = pipe.forward()
        score = student.accuracy(prompt, [], train)          # forward + loss
        traces = [student.trace(prompt, [], ex) for ex in train[:3]]
        pipe.backward(proposer, traces)                      # textual gradients
        pipe.step(proposer)                                  # optimizer step
        if score > best_score:
            best_prompt, best_score = prompt, score
    final = pipe.forward()
    final_score = student.accuracy(final, [], train)
    if final_score > best_score:
        best_prompt, best_score = final, final_score
    return best_prompt, best_score
