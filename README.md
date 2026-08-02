# llm-auto-optimization-lab

Tuning an AI system no longer means training it. A family of methods now
improves a system by editing its *text* — the prompt, the code, sometimes the
training loop itself — and all of it runs automatically. They share one
skeleton:

```mermaid
flowchart LR
    P[LLM proposes a change] --> E[Evaluator scores it]
    E --> S{Better?}
    S -- keep --> DB[(History / leaderboard /<br/>Pareto set / commit log)]
    S -- drop --> X[discard or revert]
    DB --> P
```

What separates the methods is **what they edit** and **what feedback they get
to read**. This lab implements a runnable toy version of six of them, side by
side, so the differences are concrete instead of abstract:

| # | Method | Edits | Feedback it reads | Module |
| --- | --- | --- | --- | --- |
| 1 | [OPRO](https://arxiv.org/abs/2309.03409) (DeepMind) | the instruction | leaderboard of past prompts + scalar scores, via a meta-prompt | `methods/opro.py` |
| 2 | MIPROv2 ([DSPy](https://github.com/stanfordnlp/dspy)) | instruction **and** few-shot demos, jointly | labeled data; demos bootstrapped from runs that already succeed; Bayesian-style search over combos | `methods/miprov2.py` |
| 3 | [TextGrad](https://github.com/zou-group/textgrad) (Stanford) | every node in a text graph | natural-language criticism backpropagated per node | `methods/textgrad.py` |
| 4 | [GEPA](https://arxiv.org/abs/2507.19457) (Berkeley) | the prompt, targeted at specific failures | full execution traces; Pareto set keeps per-slice specialists alive | `methods/gepa.py` |
| 5 | AlphaEvolve-style ([DeepMind](https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/)) | program code | automated evaluator (exact MSE); breadth + depth proposers feed a program database | `methods/alphaevolve.py` |
| 6 | AutoResearch-style (à la Karpathy) | a training script/config | fixed-budget experiment metric; commit if improved, revert if not | `methods/autoresearch.py` |

To keep the loops free, fast, and deterministic, the model being optimized is
a **simulated student** whose per-example success probability is a transparent
function of measurable prompt features (role, reasoning directive, output
format, task keywords, demo count, verbosity penalty) plus seeded noise — and
the proposing "LLM" is a mock that assembles/mutates instructions from
component pools. The *mechanics of each loop are faithful*; the LLM calls are
stubbed. Both stubs live in `core.py` behind two small call signatures, so
wiring in a real model (or the real
[dspy](https://github.com/stanfordnlp/dspy) /
[textgrad](https://github.com/zou-group/textgrad) /
[gepa](https://github.com/gepa-ai/gepa) libraries) is a drop-in change.

## Code map

| File | Responsibility |
| --- | --- |
| `core.py` | The shared substrate: word-count toy task + dataset, `SimulatedStudent` (scores prompts, emits execution traces, counts eval budget), `MockProposer` (writes/mutates/critiques instructions), leaderboard rendering. |
| `methods/opro.py` | Meta-prompt + leaderboard loop; each round asks the proposer for a stronger instruction given scored history. |
| `methods/miprov2.py` | Bootstraps demos from already-successful runs, generates candidate instructions up front, then runs a TPE-lite joint search over (instruction, demo-set) pairs. |
| `methods/textgrad.py` | Two-node text pipeline with `forward()` / `backward()` / `step()`; criticism is routed to the node that owns each failing feature. |
| `methods/gepa.py` | Per-example score vectors, trace-reading targeted mutations, Pareto-front survival. |
| `methods/alphaevolve.py` | Evolutionary search over arithmetic expression trees (structural evaluation, no `eval`) against a hidden target function. |
| `methods/autoresearch.py` | Commit-or-revert harness over a simulated training config, including a latent attention bug the loop can discover and fix. |
| `run_all.py` | Runs all six with a shared budget counter and prints the comparison tables. |

## Run it

```bash
python run_all.py          # no dependencies, finishes in ~1 second
```

You get: baseline vs. optimized test accuracy for the four prompt methods
(with evals spent — note how trace-reading GEPA needs fewer than
search-heavy MIPROv2), the program AlphaEvolve-style search discovers
(target: `2x^2 + 3x + 1`), and the AutoResearch-style commit journal — a
readable log of exactly which edits survived, typically ending with the
attention-bug fix worth 0.35 loss.

Each module is also importable on its own, e.g.:

```python
from core import Budget, SimulatedStudent, make_dataset, split
from methods import gepa
student = SimulatedStudent(Budget())
train, test = split(make_dataset())
prompt, score = gepa.optimize(student, train)
```

## Practical tradeoffs the code makes visible

OPRO is the simplest (needs only a score) but plateaus and is sensitive to
meta-prompt phrasing. MIPROv2 pairs instructions with the demos they ship
with — more cohesive than tuning either alone — but locks its candidate pool
up front and spends heavily on trials. TextGrad optimizes whole pipelines
per-node, yet feedback degrades as graphs deepen and every step costs extra
calls. GEPA reaches working prompts in few rollouts *because* it reads rich
traces — which your task must actually provide. AlphaEvolve-style search only
fits machine-checkable problems and burns compute. AutoResearch-style loops
never regress (only improvements are committed) but are greedy and require
deterministic, comparable experiments.
