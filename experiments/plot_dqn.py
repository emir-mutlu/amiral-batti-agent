"""Plot recorded DQN learning curves with the existing plotting styles."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean


def plot_learning_curves(run_dir: Path) -> Path:
    from experiments.plot_style import apply_style, plt

    with (run_dir / "train_metrics.csv").open(encoding="utf-8", newline="") as file:
        train = [row for row in csv.DictReader(file) if row["partial"] == "False"]
    with (run_dir / "eval_metrics.csv").open(encoding="utf-8", newline="") as file:
        validations = {}
        for row in csv.DictReader(file):
            validations.setdefault(int(row["env_steps"]), []).append(row)

    apply_style()
    figure, axes = plt.subplots(3, 2, figsize=(11, 10), layout="constrained")
    env_steps = [int(row["env_steps"]) for row in train]
    shots = [int(row["shots"]) for row in train]
    axes[0, 0].plot(env_steps, [mean(shots[max(0, index - 19):index + 1]) for index in range(len(shots))])
    eval_steps = sorted(validations)
    axes[0, 1].plot(eval_steps, [mean(int(row["shots"]) for row in validations[step]) for step in eval_steps], "o-")
    axes[1, 0].plot(eval_steps, [mean(row["terminated"] == "True" for row in validations[step]) for step in eval_steps], "o-")
    losses = [(int(row["env_steps"]), float(row["mean_loss"])) for row in train if row["mean_loss"]]
    axes[1, 1].plot([step for step, _ in losses], [loss for _, loss in losses])
    axes[2, 0].plot(env_steps, [float(row["reward"]) for row in train])
    axes[2, 1].plot(env_steps, [float(row["epsilon_end"]) for row in train])
    for axis, title in zip(axes.flat, (
        "Eğitim atış ortalaması (20 episode)", "Validation atış ortalaması", "Validation tamamlanma oranı",
        "Episode ortalama loss", "Episode ödülü", "Epsilon",
    )):
        axis.set_title(title)
        axis.set_xlabel("Environment step")
    axes[1, 0].set_ylim(0, 1.05)
    output = run_dir / "learning_curves.png"
    figure.savefig(output, dpi=140)
    plt.close(figure)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)
    print(plot_learning_curves(args.run_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
