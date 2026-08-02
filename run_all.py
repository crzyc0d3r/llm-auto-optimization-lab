"""Run all six optimization loops and print a comparison table."""
from __future__ import annotations

from core import Budget, SimulatedStudent, SEED_INSTRUCTION, make_dataset, split
from methods import alphaevolve, autoresearch, gepa, miprov2, opro, textgrad


def main() -> None:
    data = make_dataset()
    train, test = split(data)
    rows = []

    def fresh():
        b = Budget()
        return SimulatedStudent(b), b

    # baseline
    student, b = fresh()
    base_train = student.accuracy(SEED_INSTRUCTION, [], train)
    base_test = student.accuracy(SEED_INSTRUCTION, [], test)
    print(f"seed instruction: '{SEED_INSTRUCTION}'")
    print(f"baseline accuracy  train={base_train:.3f}  test={base_test:.3f}\n")

    # 1. OPRO
    student, b = fresh()
    best, board = opro.optimize(student, train)
    rows.append(("OPRO", "the instruction", "scalar score leaderboard",
                 student.accuracy(best, [], test), b.evals))

    # 2. MIPROv2
    student, b = fresh()
    instr, demos, _ = miprov2.optimize(student, train)
    rows.append(("MIPROv2", "instruction + few-shot demos", "labeled data + trial scores",
                 student.accuracy(instr, demos, test), b.evals))

    # 3. TextGrad
    student, b = fresh()
    prompt, _ = textgrad.optimize(student, train)
    rows.append(("TextGrad", "every node in a text graph", "textual criticism (backprop)",
                 student.accuracy(prompt, [], test), b.evals))

    # 4. GEPA
    student, b = fresh()
    prompt, _ = gepa.optimize(student, train)
    rows.append(("GEPA", "the prompt, per failure", "full execution traces + Pareto",
                 student.accuracy(prompt, [], test), b.evals))

    # 5. AlphaEvolve-style (different domain: code, so score is -MSE not accuracy)
    expr, sc, evals = alphaevolve.optimize()
    print(f"[alphaevolve] evolved program: {expr}  (score {sc:.4f}, target 2x^2+3x+1)")

    # 6. AutoResearch-style (different domain: training config, metric is loss)
    cfg, loss, journal = autoresearch.optimize()
    print(f"[autoresearch] final val loss {loss:.4f}; commit journal:")
    for line in journal:
        print(f"    {line}")

    print("\n=== prompt-optimization methods (same task, test accuracy) ===")
    print(f"{'method':<10} {'edits':<30} {'feedback signal':<30} {'test acc':>8} {'evals':>6}")
    for name, edits, feedback, acc, evals in rows:
        print(f"{name:<10} {edits:<30} {feedback:<30} {acc:>8.3f} {evals:>6}")
    print(f"{'baseline':<10} {'-':<30} {'-':<30} {base_test:>8.3f} {'-':>6}")

    print("\n=== code/config-optimization methods (own domains) ===")
    print(f"{'AlphaEvolve-style':<19} evolves code      evaluator: exact MSE     best: {expr}")
    print(f"{'AutoResearch-style':<19} edits a training  metric: fixed-budget val  loss {loss:.4f}, "
          f"{len(journal) - 1} commits kept")


if __name__ == "__main__":
    main()
