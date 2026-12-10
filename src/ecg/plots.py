"""Figures written to reports/figures/."""

import matplotlib

matplotlib.use("Agg")  # files only, no window

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def reliability_figure(panels: dict, title: str, path) -> None:
    """One reliability diagram per panel, each with a 'before' and 'after' curve.

    panels maps a panel title to {"before": table, "after": table}, where a table comes
    from calibrate.reliability_table. Point size follows the number of beats in the bin.
    """
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4.2), squeeze=False)
    for ax, (name, curves) in zip(axes[0], panels.items(), strict=True):
        ax.plot([0, 1], [0, 1], color="0.6", linewidth=1, linestyle="--", label="perfect")
        for label, table in curves.items():
            used = table["count"] > 0
            sizes = 10 + 60 * np.sqrt(table["count"][used] / table["count"].max())
            ax.plot(table["confidence"][used], table["accuracy"][used], linewidth=1)
            ax.scatter(table["confidence"][used], table["accuracy"][used], s=sizes, label=label)
        ax.set(title=name, xlabel="confidence", ylabel="accuracy", xlim=(0, 1), ylim=(0, 1))
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
