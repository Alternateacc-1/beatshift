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
    stop = min(start + seconds * record.fs, len(record.signal))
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


def coverage_by_unit_figure(panels: dict, target: float, path) -> None:
    """Coverage per record or patient: one panel per (method, test set), one column per model.

    panels maps (method, set label) to {model key: per-unit coverage values}.
    """
    methods = sorted({method for method, _ in panels})
    labels = list(dict.fromkeys(label for _, label in panels))
    fig, axes = plt.subplots(
        len(methods), len(labels), figsize=(3.6 * len(labels), 3.4 * len(methods)), squeeze=False
    )
    rng = np.random.default_rng(0)  # horizontal jitter only, for readability
    for row, method in enumerate(methods):
        for col, label in enumerate(labels):
            ax = axes[row][col]
            for i, values in enumerate(panels[(method, label)].values()):
                ax.scatter(i + rng.uniform(-0.12, 0.12, len(values)), values, s=14, alpha=0.7)
                ax.hlines(np.median(values), i - 0.25, i + 0.25, color="black", linewidth=1.5)
            keys = list(panels[(method, label)])
            ax.axhline(target, color="0.5", linestyle="--", linewidth=1)
            ax.set_xticks(range(len(keys)), [k.replace("_", " ") for k in keys])
            ax.set(title=f"{label}, {method} LAC", ylabel="coverage", ylim=(0, 1.02))
    _save_figure(fig, path)


def abstain_figure(curves: dict, note: str, path) -> None:
    """Macro-F1 on kept beats against the share abstained; the registered point is marked.

    curves maps a set label to {model key: abstain table with cutoff, registered,
    share_abstained and macro_f1_kept columns}.
    """
    fig, axes = plt.subplots(1, len(curves), figsize=(4.2 * len(curves), 4.2), squeeze=False)
    for ax, (label, by_key) in zip(axes[0], curves.items(), strict=True):
        for key, table in by_key.items():
            sweep = table[~table["registered"]]
            full = sweep[sweep["all_classes_kept"]]
            line = ax.plot(full["share_abstained"], full["macro_f1_kept"], label=key)[0]
            # Kept sets shrink as the cutoff rises, so lost classes stay lost: start the dashed
            # part at the last point that still had every class.
            reduced = sweep.iloc[max(len(full) - 1, 0) :]
            if not reduced["all_classes_kept"].all():
                ax.plot(
                    reduced["share_abstained"],
                    reduced["macro_f1_kept"],
                    color=line.get_color(),
                    linestyle="--",
                    alpha=0.6,
                )
            point = table[table["registered"]]
            ax.scatter(
                point["share_abstained"],
                point["macro_f1_kept"],
                color=line.get_color(),
                marker="*",
                s=140,
                edgecolor="black",
                zorder=3,
            )
        ax.set(title=label, xlabel="share of beats abstained on", ylabel="macro-F1 on kept beats")
        ax.legend(fontsize=8, loc="lower right")
    fig.text(0.5, 0.005, note, ha="center", va="bottom", fontsize=7.5, wrap=True)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def ood_share_figure(shares: dict, threshold: float, path) -> None:
    """Share of out-of-range beats per record, one column per database, with the flag line X."""
    fig, ax = plt.subplots(figsize=(1.9 * len(shares) + 1.5, 4))
    rng = np.random.default_rng(0)  # horizontal jitter only, for readability
    for i, values in enumerate(shares.values()):
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(values)), values, s=14, alpha=0.7)
    ax.axhline(threshold, color="tab:red", linestyle="--", linewidth=1, label="flag line X")
    ax.set_xticks(range(len(shares)), list(shares), fontsize=8)
    ax.set(ylabel="share of beats out of range", ylim=(0, 1.02))
    ax.legend(fontsize=8)
    _save_figure(fig, path)


def h3_figure(table, sets: dict[str, str], verdict_k: int, note: str, path) -> None:
    """Macro-F1 against the number of labelled patient beats, one line per model and set.

    table has set, model, k, macro_f1, macro_f1_ci_low and macro_f1_ci_high columns. sets
    maps two set names to their legend labels: the first is drawn solid with its interval
    band, the second dashed.
    """
    (full_set, full_label), (reduced_set, reduced_label) = sets.items()
    k_values = sorted(table["k"].unique())
    # Even spacing: the k values grow roughly geometrically.
    position = {k: i for i, k in enumerate(k_values)}
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for model, part in table.groupby("model", sort=False):
        full = part[part["set"] == full_set].sort_values("k")
        x = full["k"].map(position)
        line = ax.plot(x, full["macro_f1"], marker="o", label=f"{model.upper()}, {full_label}")[0]
        ax.fill_between(
            x, full["macro_f1_ci_low"], full["macro_f1_ci_high"], color=line.get_color(), alpha=0.15
        )
        without = part[part["set"] == reduced_set].sort_values("k")
        ax.plot(
            without["k"].map(position),
            without["macro_f1"],
            color=line.get_color(),
            linestyle="--",
            marker=".",
            label=f"{model.upper()}, {reduced_label}",
        )
    ax.axvline(position[verdict_k], color="grey", linestyle=":", linewidth=1)
    ax.text(position[verdict_k], 0.99, f" registered k = {verdict_k}", va="top", fontsize=8)
    labels = [str(k) for k in k_values]
    labels[-1] = f"{k_values[-1]}\n(all up to\nminute 5)"
    ax.set_xticks(range(len(k_values)), labels)
    ax.set(
        xlabel="labelled beats from the patient's first 5 minutes (k)",
        ylabel="macro-F1 on beats after minute 5",
        ylim=(0.4, 1.0),
    )
    ax.legend(fontsize=8, loc="lower right")
    fig.text(0.5, 0.005, note, ha="center", va="bottom", fontsize=7.5, wrap=True)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


ACCENT = "#257de0"  # the headline model in the README figures
CONTEXT = "#9c9c9c"  # every other row
TEXT, TEXT_SOFT = "#191919", "#666666"
SHADE = "#f2a600"


def _dot_rows(ax, rows: list[dict], xlim: tuple[float, float]) -> None:
    """Horizontal dots with error bars, top to bottom, each labelled with its value text."""
    for y, row in enumerate(rows):
        low, high = row["low"], row["high"]
        filled = row.get("filled", True)
        ax.hlines(y, low, high, color=row["colour"], linewidth=2)
        ax.plot(
            row["value"],
            y,
            "o",
            markersize=8,
            color=row["colour"],
            markerfacecolor=row["colour"] if filled else "white",
            markeredgewidth=2,
        )
        pad = 0.01 * (xlim[1] - xlim[0])
        # Near the right edge the value text goes to the left of the bar, so it stays inside.
        if high > xlim[0] + 0.78 * (xlim[1] - xlim[0]):
            ax.text(low - pad, y - 0.22, row["text"], ha="right", va="center", fontsize=9)
        else:
            ax.text(high + pad, y, row["text"], va="center", fontsize=9)
    ax.set_yticks(range(len(rows)), [row["label"] for row in rows], fontsize=9)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(*xlim)
    ax.grid(axis="x", color="0.9", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)


def dot_panels_figure(panels: list[dict], size: tuple[float, float], path) -> None:
    """Side-by-side panels of labelled dots with error bars.

    Each panel has rows (label, value, low, high, text, colour and optionally filled), xlim,
    xlabel and title, and optionally zero_line, divider (y, note) and legend (label: filled).
    """
    fig, axes = plt.subplots(1, len(panels), figsize=size, squeeze=False)
    for ax, panel in zip(axes[0], panels, strict=True):
        _dot_rows(ax, panel["rows"], panel["xlim"])
        ax.set_xlabel(panel["xlabel"], fontsize=9)
        ax.set_title(panel["title"], fontsize=9.5, loc="left")
        if panel.get("zero_line"):
            ax.axvline(0, color="0.4", linewidth=0.8)
        if "divider" in panel:
            y, note = panel["divider"]
            ax.axhline(y, color="0.75", linewidth=0.8, linestyle="--")
            ax.text(panel["xlim"][0] + 0.01, y - 0.05, note, fontsize=8, color=TEXT_SOFT)
        for label, filled in panel.get("legend", {}).items():
            face = ACCENT if filled else "white"
            ax.plot([], [], "o", color=ACCENT, markerfacecolor=face, markeredgewidth=2, label=label)
        if panel.get("legend"):
            ax.legend(fontsize=8, frameon=False, loc="lower right")
    _save_figure(fig, path)


BANNER_BACK, BANNER_TRACK = "#0e1622", "#1c2736"
BANNER_TEXT, BANNER_SOFT, BANNER_GREY = "#ffffff", "#9aa6b6", "#7d8898"
BANNER_ECG = "#2b5d94"
BANNER_ACCENT = "#3a8bea"  # ACCENT, a little lighter so it holds up on the dark background


def banner_figure(rows: list[dict], ecg: np.ndarray, tagline: str, footnote: str, path) -> None:
    """The README banner and social preview: title, an ECG line, and one bar per score.

    Each row has label, note, value (0 to 1) and accent (True for the fair scores). The
    figure is 1280 x 640 px at dpi 100, with a solid background for light and dark mode.
    """
    fig = plt.figure(figsize=(12.8, 6.4), facecolor=BANNER_BACK)
    fig.text(0.055, 0.85, "BeatShift", fontsize=44, fontweight="bold", color=BANNER_TEXT)
    line = fig.add_axes((0, 0.6, 1, 0.22))
    line.plot(ecg, color=BANNER_ECG, linewidth=1.6)
    line.set_xlim(0, len(ecg) - 1)
    line.axis("off")
    fig.text(0.055, 0.5, tagline, fontsize=21, fontweight="bold", color=BANNER_TEXT)
    bar_left, bar_width, bar_height = 0.335, 0.55, 0.068
    for i, row in enumerate(rows):
        y = 0.375 - i * 0.12
        fig.text(0.055, y + 0.012, row["label"], fontsize=16, fontweight="bold", color=BANNER_TEXT)
        fig.text(0.055, y - 0.035, row["note"], fontsize=11.5, color=BANNER_SOFT)
        bar = fig.add_axes((bar_left, y - 0.03, bar_width, bar_height))
        bar.set_xlim(0, 1)
        bar.set_ylim(0, 1)
        bar.axis("off")
        colour = BANNER_ACCENT if row["accent"] else BANNER_GREY
        bar.add_patch(plt.Rectangle((0, 0), 1, 1, color=BANNER_TRACK))
        bar.add_patch(plt.Rectangle((0, 0), row["value"], 1, color=colour))
        # A value near the end of the track gets its label just past the track instead.
        label_x = row["value"] + 0.02 if row["value"] < 0.85 else 1.02
        bar.text(
            label_x,
            0.5,
            f"{row['value']:.2f}",
            fontsize=26,
            fontweight="bold",
            color=BANNER_TEXT,
            va="center",
        )
    fig.text(0.055, 0.035, footnote, fontsize=11, color=BANNER_SOFT)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100, facecolor=BANNER_BACK)
    plt.close(fig)


STRIP_COLOURS = {"N": "#7d8898", "S": "#ec6a2c", "V": ACCENT, "F": "#8a5cc7"}
CLASS_LONG = {"N": "Normal", "S": "Supraventricular", "V": "Ventricular", "F": "Fusion"}
WRONG = "#d62828"


def simple_strip_figure(record, beats, start: int, seconds: int, title: str, path) -> None:
    """A plain strip for the README: one coloured label per beat, wrong and unsure beats marked.

    beats needs sample, aami_class, label and low_confidence columns.
    """
    stop = min(start + seconds * record.fs, len(record.signal))
    segment = record.signal[start:stop]
    shown = beats[(beats["sample"] >= start) & (beats["sample"] < stop)]
    fig, ax = plt.subplots(figsize=(12.8, 4.6), facecolor="white")
    ax.plot(np.arange(start, stop) / record.fs, segment, color=TEXT, linewidth=1)
    top, span = segment.max(), segment.max() - segment.min()
    label_y, wrong_y, unsure_y = top + 0.42 * span, top + 0.24 * span, top + 0.62 * span
    for item in shown.itertuples():
        x = item.sample / record.fs
        ax.text(
            x,
            label_y,
            item.label,
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
            color="white",
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": STRIP_COLOURS[item.label],
                "edgecolor": WRONG if item.label != item.aami_class else "none",
                "linewidth": 2.5,
            },
        )
        if item.label != item.aami_class:
            ax.text(
                x,
                wrong_y,
                f"✕ true {item.aami_class}",
                ha="center",
                va="center",
                fontsize=10,
                color=WRONG,
                fontweight="bold",
            )
        if item.low_confidence:
            ax.text(x, unsure_y, "?", ha="center", va="center", fontsize=15, color=TEXT_SOFT)
    ax.set_ylim(segment.min() - 0.05 * span, top + 0.72 * span)
    ax.set_xlim(start / record.fs - 0.2, stop / record.fs)
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=15, fontweight="bold", color=TEXT, pad=4)
    classes = [c for c in STRIP_COLOURS if c in set(shown["label"]) | set(shown["aami_class"])]
    for c in classes:
        ax.plot([], [], "s", markersize=11, color=STRIP_COLOURS[c], label=CLASS_LONG[c])
    ax.plot([], [], "s", markersize=11, color="white", markeredgecolor=WRONG, label="wrong label")
    ax.plot(
        [], [], marker="$?$", linestyle="none", markersize=10, color=TEXT_SOFT, label="model unsure"
    )
    ax.legend(
        fontsize=11,
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0, 0.02),
        ncol=len(classes) + 2,
        handletextpad=0.4,
        columnspacing=1.6,
    )
    _save_figure(fig, path)


def served_strip_figure(record, beats, start: int, seconds: int, path) -> None:
    """A stretch of one record as the served model saw it: label, set and flags per beat.

    beats needs sample, aami_class, label, prediction_set ("" when empty), low_confidence and
    out_of_range columns.
    """
    stop = min(start + seconds * record.fs, len(record.signal))
    segment = record.signal[start:stop]
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.plot(np.arange(start, stop) / record.fs, segment, color=TEXT, linewidth=0.8)
    top, span = segment.max(), segment.max() - segment.min()
    rows = {"annotated": 0.42, "predicted": 0.29, "prediction set": 0.16}
    shown = beats[(beats["sample"] >= start) & (beats["sample"] < stop)]
    for item in shown.itertuples():
        x = item.sample / record.fs
        if item.out_of_range:
            ax.axvspan(x - 0.25, x + 0.45, color=SHADE, alpha=0.2, linewidth=0)
        ax.text(
            x,
            top + rows["annotated"] * span,
            item.aami_class,
            ha="center",
            fontsize=9,
            color=TEXT_SOFT,
        )
        ax.text(
            x,
            top + rows["predicted"] * span,
            item.label,
            ha="center",
            fontsize=9,
            color=TEXT,
            fontweight="bold",
        )
        ax.text(
            x,
            top + rows["prediction set"] * span,
            "{" + item.prediction_set + "}",
            ha="center",
            fontsize=8.5,
            color=TEXT,
        )
        if item.low_confidence:
            ax.plot(x, top + 0.08 * span, "v", color=ACCENT, markersize=7)
    labels_at = matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData)
    for name, height in rows.items():
        ax.text(
            -0.01,
            top + height * span,
            name,
            transform=labels_at,
            ha="right",
            fontsize=8.5,
            color=TEXT_SOFT,
        )
    ax.set_ylim(top=top + 0.52 * span)
    ax.set_xlim(start / record.fs, stop / record.fs)
    ax.set_yticks([tick for tick in ax.get_yticks() if segment.min() <= tick <= top])
    ax.set(xlabel="time (s)")
    ax.set_ylabel("mV")
    ax.plot([], [], "v", color=ACCENT, label="low_confidence (empty set)")
    if shown["out_of_range"].any():
        ax.fill_between([], [], color=SHADE, alpha=0.2, label="out_of_range")
    ax.legend(fontsize=8, frameon=False, loc="upper right", bbox_to_anchor=(1, -0.12), ncol=2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    _save_figure(fig, path)
