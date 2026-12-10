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


CLASS_COLOURS = {"N": "0.55", "S": "tab:orange", "V": "tab:red", "F": "tab:purple"}


def _save_figure(fig, path) -> None:
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def confusion_figure(matrices: dict, classes: list[str], path) -> None:
    """Counts (top row) and row-normalised shares (bottom row) for each confusion matrix."""
    fig, axes = plt.subplots(2, len(matrices), figsize=(4.2 * len(matrices), 8), squeeze=False)
    for col, (name, cm) in enumerate(matrices.items()):
        with np.errstate(invalid="ignore"):
            shares = cm / cm.sum(axis=1, keepdims=True)
        for row, (values, label) in enumerate(((cm, "beats"), (shares, "share of true class"))):
            ax = axes[row, col]
            ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
            for i in range(len(classes)):
                for j in range(len(classes)):
                    text = f"{values[i, j]:.0f}" if row == 0 else f"{values[i, j]:.2f}"
                    colour = "white" if shares[i, j] > 0.6 else "black"
                    ax.text(j, i, text, ha="center", va="center", fontsize=8, color=colour)
            ticks = range(len(classes))
            ax.set(xticks=ticks, yticks=ticks, xticklabels=classes, yticklabels=classes)
            ax.set(xlabel="predicted", ylabel="true", title=f"{name}: {label}")
    _save_figure(fig, path)


def per_record_figure(per_record, path) -> None:
    """Macro-F1 of each record for the four ensembles, records in number order."""
    table = per_record.pivot(index="record", columns=["model", "pipeline"], values="macro_f1")
    fig, ax = plt.subplots(figsize=(12, 4))
    width = 0.8 / table.shape[1]
    x = np.arange(len(table))
    for i, (model, pipeline) in enumerate(table.columns):
        label = f"{model.upper()}, {pipeline}"
        ax.bar(x + i * width, table[(model, pipeline)], width, label=label)
    ax.set_xticks(x + 0.4 - width / 2, table.index)
    ax.set(xlabel="record", ylabel="macro-F1 over the classes present", ylim=(0, 1.05))
    ax.legend(ncol=4, fontsize=8, loc="lower left")
    _save_figure(fig, path)


def test_reliability_figure(reliability, path) -> None:
    """Reliability diagrams on DS2 and INCART, one panel per ensemble (after temperature)."""
    panels = {}
    for (model, pipeline), part in reliability.groupby(["model", "pipeline"], sort=False):
        curves = {}
        for name, rows in part.groupby("set", sort=True):
            rows = rows.sort_values("bin")
            curves[name.upper()] = {
                column: rows[column].to_numpy() for column in ("count", "confidence", "accuracy")
            }
        panels[f"{model.upper()}, {pipeline}"] = curves
    reliability_figure(panels, "Reliability on the test sets, 15 confidence bins", path)


def interval_figure(h1, h2, path) -> None:
    """H1 differences (causal minus offline) and the H2 delta, with their 95% intervals."""
    rows = []
    for item in h1.itertuples():
        model = item.model.upper()
        rows.append(
            (
                f"H1 {model}: macro-F1",
                item.macro_f1_diff,
                item.macro_f1_diff_ci_low,
                item.macro_f1_diff_ci_high,
            )
        )
        rows.append(
            (f"H1 {model}: S-F1", item.S_f1_diff, item.S_f1_diff_ci_low, item.S_f1_diff_ci_high)
        )
    item = h2.iloc[0]
    rows.append(
        ("H2: delta (descriptive)", item["delta"], item["delta_ci_low"], item["delta_ci_high"])
    )
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for y, (_, point, low, high) in enumerate(reversed(rows)):
        ax.plot([low, high], [y, y], color="tab:blue", linewidth=2)
        ax.plot(point, y, "o", color="tab:blue")
    ax.axvline(0, color="0.4", linewidth=1, linestyle="--")
    ax.set_yticks(range(len(rows)), [label for label, *_ in reversed(rows)])
    ax.set_xlabel("difference, with 95% bootstrap interval")
    _save_figure(fig, path)


def rr_histogram_figure(groups: dict, path) -> None:
    """Histogram of rr_prev_local for each named group of beats."""
    fig, ax = plt.subplots(figsize=(7, 3.5))
    bins = np.linspace(0.3, 1.7, 57)
    for name, part in groups.items():
        values = part["rr_prev_local"].clip(bins[0], bins[-1])
        ax.hist(values, bins=bins, density=True, histtype="step", linewidth=1.5, label=name)
    ax.axvline(1, color="0.4", linewidth=1, linestyle="--")
    ax.set(xlabel="previous RR / mean of recent RR (rr_prev_local)", ylabel="density")
    ax.legend(fontsize=8)
    _save_figure(fig, path)


def gallery_figure(gallery, windows, key: str, before: int, fs: int, path) -> None:
    """Beat windows of the most confident errors, titled with true and predicted class."""
    n_cols = 4
    n_rows = int(np.ceil(len(gallery) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 2.6 * n_rows), squeeze=False)
    time_ms = (np.arange(windows.shape[1]) - before) * 1000 / fs
    for ax, item in zip(axes.flat, gallery.itertuples(), strict=False):
        ax.plot(time_ms, windows[item.window_row], color="black", linewidth=1)
        ax.axvline(0, color="0.7", linewidth=0.8)
        confidence = getattr(item, f"{key}_confidence")
        ax.set_title(
            f"{item.record}: true {item.aami_class}, predicted {getattr(item, key)} "
            f"({confidence:.2f})\nRR prev/local {item.causal_rr_prev_local:.2f}",
            fontsize=8,
        )
        ax.tick_params(labelsize=7)
    for ax in axes.flat[len(gallery) :]:
        ax.axis("off")
    fig.supxlabel("ms from R peak", fontsize=9)
    _save_figure(fig, path)


def strip_figure(record, beats, key: str, start: int, seconds: int, path) -> None:
    """A stretch of one record with each beat marked by its predicted class; errors crossed."""
    stop = start + seconds * record.fs
    t = np.arange(start, stop) / record.fs
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(t, record.signal[start:stop], color="black", linewidth=0.8)
    shown = beats[(beats["sample"] >= start) & (beats["sample"] < stop)]
    segment = record.signal[start:stop]
    top, span = segment.max(), segment.max() - segment.min()
    for item in shown.itertuples():
        predicted = getattr(item, key)
        x = item.sample / record.fs
        colour = CLASS_COLOURS[predicted]
        ax.text(x, top + 0.12 * span, predicted, ha="center", fontsize=9, color=colour)
        ax.text(x, top + 0.26 * span, item.aami_class, ha="center", fontsize=9, color="0.3")
        if predicted != item.aami_class:
            ax.plot(x, top + 0.05 * span, "x", color="tab:red", markersize=7)
    ax.set_ylim(top=top + 0.4 * span)
    ax.set(xlabel="time (s)", ylabel="mV")
    ax.set_title(
        "upper letters: annotated class; lower letters: predicted class; x: error", fontsize=9
    )
    _save_figure(fig, path)
