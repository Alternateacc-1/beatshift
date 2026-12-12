import numpy as np
import pandas as pd

from ecg import plots
from ecg.data.records import Record
from ecg.readme_figures import hero_panels, interval_text, summary_panels, typical_record


def toy_numbers() -> dict:
    point = {"value": 0.55, "low": 0.5, "high": 0.6}
    numbers = {
        "leaky_gbm_offline": {"value": 0.95, "sd": 0.01},
        "cv_gbm_offline": {"value": 0.51, "sd": 0.01},
    }
    for test_set in ("ds2", "ds2_detected"):
        for model in ("gbm", "cnn"):
            for pipeline in ("offline", "causal"):
                numbers[f"{test_set}_{model}_{pipeline}"] = point
    for model in ("gbm", "cnn"):
        numbers[f"h3_{model}_gain_k100"] = {"value": 0.1, "low": 0.01, "high": 0.2}
        numbers[f"h3_{model}_gain_k100_no232"] = {"value": 0.0, "low": -0.01, "high": 0.05}
    return numbers


def test_hero_and_summary_figures_are_written(tmp_path):
    plots.dot_panels_figure(hero_panels(toy_numbers()), (8, 3), tmp_path / "hero.png")
    plots.dot_panels_figure(summary_panels(toy_numbers()), (13, 4), tmp_path / "summary.png")
    assert (tmp_path / "hero.png").stat().st_size > 0
    assert (tmp_path / "summary.png").stat().st_size > 0


def test_a_small_negative_bound_keeps_its_sign():
    n = {"value": 0.0077, "low": -0.000469, "high": 0.0274}
    assert interval_text(n, signed=True) == "+0.008 [-0.0005, 0.027]"
    tiny = {"value": 0.0077, "low": -0.00004, "high": 0.0274}
    assert interval_text(tiny, signed=True) == "+0.008 [-4.0e-05, 0.027]"


def test_the_typical_record_is_the_lower_of_the_two_middle_records():
    per_record = pd.DataFrame(
        {
            "record": ["100", "101", "102", "103", "104"],
            "macro_f1": [0.9, 0.5, 0.6, 0.7, 0.6],
            "model": ["cnn"] * 4 + ["gbm"],
            "pipeline": "causal",
        }
    )
    assert typical_record(per_record) == "102"


def toy_strip(fs: int = 360, seconds: int = 12):
    signal = np.sin(np.arange(fs * seconds) / 20)
    record = Record("mitdb", "000", fs, signal, np.array([], dtype=int), np.array([]))
    beats = pd.DataFrame(
        {
            "sample": np.arange(fs, fs * (seconds - 1), fs),
            "aami_class": "N",
            "label": "N",
            "prediction_set": ["N", ""] * ((seconds - 2) // 2),
            "low_confidence": [False, True] * ((seconds - 2) // 2),
            "out_of_range": False,
        }
    )
    return record, beats


def legend_of_saved_figure(monkeypatch, draw) -> list[str]:
    saved = {}
    monkeypatch.setattr(plots, "_save_figure", lambda fig, path: saved.update(fig=fig))
    draw()
    return [text.get_text() for text in saved["fig"].axes[0].get_legend().get_texts()]


def test_served_strip_legend_names_low_confidence_and_shading_only_when_shown(monkeypatch):
    record, beats = toy_strip()
    quiet = legend_of_saved_figure(
        monkeypatch, lambda: plots.served_strip_figure(record, beats, 0, 10, None)
    )
    beats.loc[3, "out_of_range"] = True
    shaded = legend_of_saved_figure(
        monkeypatch, lambda: plots.served_strip_figure(record, beats, 0, 10, None)
    )
    assert quiet == ["low_confidence (empty set)"]
    assert shaded == ["low_confidence (empty set)", "out_of_range"]


def test_strip_figures_stop_at_the_end_of_the_record(tmp_path):
    record, beats = toy_strip()
    late_start = len(record.signal) - 3 * record.fs
    plots.served_strip_figure(record, beats, late_start, 10, tmp_path / "served.png")
    plots.strip_figure(record, beats, "label", late_start, 10, tmp_path / "strip.png")
    assert (tmp_path / "served.png").exists() and (tmp_path / "strip.png").exists()
