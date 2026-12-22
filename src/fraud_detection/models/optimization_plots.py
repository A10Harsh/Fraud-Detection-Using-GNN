"""Small static diagnostics for completed Optuna search trials."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import optuna

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def save_optimization_plots(study: optuna.Study, directory: Path) -> list[Path]:
    """Save history, fANOVA importance and top-parameter relationship plots."""
    complete = sorted(
        (
            trial
            for trial in study.trials
            if trial.state == optuna.trial.TrialState.COMPLETE
        ),
        key=lambda trial: trial.number,
    )
    if len(complete) < 2:
        return []
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    values = [float(trial.value) for trial in complete]
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.scatter([trial.number for trial in complete], values, label="Fold mean AP")
    axis.plot(
        [trial.number for trial in complete],
        [max(values[: index + 1]) for index in range(len(values))],
        label="Best so far",
    )
    axis.set(xlabel="Trial", ylabel="Mean fold AP", title="Optimization history")
    axis.legend()
    figure.tight_layout()
    paths.append(directory / "history.png")
    figure.savefig(paths[-1], dpi=140)
    plt.close(figure)

    try:
        importance = optuna.importance.get_param_importances(study)
    except (ValueError, RuntimeError):
        return paths
    figure, axis = plt.subplots(figsize=(7, 4))
    names = list(importance)
    axis.barh(names[::-1], [importance[name] for name in names[::-1]])
    axis.set(xlabel="Estimated importance", title="fANOVA on completed trials")
    figure.tight_layout()
    paths.append(directory / "parameter_importance.png")
    figure.savefig(paths[-1], dpi=140)
    plt.close(figure)

    first, second = names[:2]
    figure, axis = plt.subplots(figsize=(6, 4))
    points = axis.scatter(
        [trial.params[first] for trial in complete],
        [trial.params[second] for trial in complete],
        c=values,
        cmap="viridis",
    )
    axis.set(xlabel=first, ylabel=second, title="Top-parameter relationship")
    figure.colorbar(points, ax=axis, label="Mean fold AP")
    figure.tight_layout()
    paths.append(directory / "parameter_relationship.png")
    figure.savefig(paths[-1], dpi=140)
    plt.close(figure)
    return paths
