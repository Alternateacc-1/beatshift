import ast
import json

import numpy as np
import pandas as pd
import pytest

from ecg import uncertainty
from ecg.bootstrap import bootstrap_scores, group_confusions, resample_counts
from ecg.config import REPO_ROOT, load_config
from ecg.conformal import prediction_sets, set_summary
from ecg.metrics import confusion_matrix, macro_f1
from ecg.ood import SIGNALS
from ecg.uncertainty import (
    CLASS_NAMES,
    CNN_KEYS,
    abstain_curve,
    beat_table,
    by_flag,
    check_inputs,
    check_no_abstention_matches_final,
    compute_tables,
    conformal_rows,
    flag_rate_draws,
    headline_metrics,
    ood_patients,
    ood_records,
    resampled,
    set_statistics,
)


def toy_proba(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    proba = rng.dirichlet(np.ones(4) * 0.6, size=n)
    y = rng.integers(0, 4, size=n)
    return proba, y


def test_set_statistics_count_an_empty_set_as_a_miss():
    sets = np.array([[True, False, False, False], [False] * 4, [True, True, False, False]])
    y = np.array([0, 0, 1])
    stats = set_statistics(beat_table(sets, y).sum().to_frame().T).iloc[0]
    assert stats["coverage"] == pytest.approx(2 / 3)
    assert stats["coverage_N"] == pytest.approx(0.5)
    assert stats["coverage_S"] == 1.0
    assert np.isnan(stats["coverage_V"])  # no V beats
    assert stats["share_N_empty"] == pytest.approx(0.5)
    assert stats["share_N_wrong_singleton"] == 0.0
    assert stats["mean_set_size"] == pytest.approx(1.0)
    assert (stats["share_empty"], stats["share_singleton"], stats["share_multi"]) == (
        pytest.approx(1 / 3),
        pytest.approx(1 / 3),
        pytest.approx(1 / 3),
    )


def test_set_statistics_agree_with_the_ds1_summary():
    proba, y = toy_proba(500)
    sets = prediction_sets(proba, np.array([0.5, 0.9, 0.7, 0.95]))
    ours = set_statistics(beat_table(sets, y).sum().to_frame().T).iloc[0]
    old = set_summary(sets, y)
    for column in set(ours.index) & set(old):
        assert ours[column] == pytest.approx(old[column], abs=1e-12)


def test_one_draw_of_every_group_gives_the_totals():
    proba, y = toy_proba(300)
    table = beat_table(prediction_sets(proba, np.full(4, 0.6)), y)
    sums = uncertainty.group_sums(table, np.repeat(["a", "b", "c"], 100))
    once = resampled(sums, np.ones((2, 3), dtype=int))
    assert np.allclose(once.iloc[0], table.sum())
    with pytest.raises(ValueError):
        resampled(sums, np.ones((2, 4), dtype=int))


def test_abstain_curve_keeps_every_beat_at_the_lowest_cutoff():
    proba, y = toy_proba(400)
    labels = CLASS_NAMES[y]
    groups = np.repeat(["a", "b"], 200)
    q = 0.45
    singleton = prediction_sets(proba, np.full(4, q)).sum(axis=1) == 1
    counts = np.ones((3, 2), dtype=int)
    curve = abstain_curve(proba, labels, singleton, groups, counts, 0.95, 1 - q)
    predicted = CLASS_NAMES[proba.argmax(axis=1)]
    first = curve.iloc[0]
    assert first["cutoff"] == 0.25 and first["share_abstained"] == 0
    assert first["macro_f1_kept"] == pytest.approx(macro_f1(confusion_matrix(labels, predicted)))
    registered = curve[curve["registered"]].iloc[0]
    kept = singleton
    assert registered["share_abstained"] == pytest.approx(1 - kept.mean())
    expected = macro_f1(confusion_matrix(labels[kept], predicted[kept]))
    assert registered["macro_f1_kept"] == pytest.approx(expected)
    # Every draw takes each group once, so the interval collapses on the point value.
    assert registered["macro_f1_kept_ci_low"] == pytest.approx(expected)
    assert len(curve) == len(uncertainty.CUTOFFS) + 1


def toy_signals(records, subjects, outside) -> pd.DataFrame:
    """Beats with in-band signals, except where outside is True (RR far too long)."""
    table = pd.DataFrame({"record": records, "subject": subjects})
    for signal in SIGNALS:
        table[signal] = 0.5
    table.loc[np.asarray(outside), "causal_rr_prev"] = 5.0
    return table


BANDS = pd.DataFrame({"low": [0.0] * 4, "high": [1.0] * 4}, index=SIGNALS)


def test_a_patient_is_flagged_on_the_share_of_all_its_beats():
    # Record r1 (10 beats, 4 outside) and r2 (30 beats, 0 outside) belong to patient p1.
    records = ["r1"] * 10 + ["r2"] * 30 + ["r3"] * 10
    subjects = ["p1"] * 40 + ["p2"] * 10
    outside = [True] * 4 + [False] * 46
    table = toy_signals(records, subjects, outside)
    by_record = ood_records(table, BANDS, x=0.2)
    assert list(by_record["flagged"]) == [True, False, False]
    assert by_record.loc[0, "share_outside_causal_rr_prev"] == pytest.approx(0.4)
    patients = ood_patients(table, by_record, BANDS, x=0.2)
    p1 = patients.set_index("subject").loc["p1"]
    assert p1["share_out_of_range"] == pytest.approx(0.1)  # 4 of 40, not the mean of 0.4 and 0
    assert not p1["flagged"] and p1["n_records_flagged"] == 1


def test_a_share_equal_to_x_is_not_flagged():
    table = toy_signals(["r1"] * 10, ["p1"] * 10, [True] * 2 + [False] * 8)
    assert not ood_records(table, BANDS, x=0.2)["flagged"].iloc[0]


def test_patient_draws_count_all_records_of_each_drawn_patient():
    records = pd.DataFrame(
        {"record": ["a", "b", "c"], "subject": ["p1", "p1", "p2"], "flagged": [True, False, True]}
    )
    counts = np.array([[2, 0], [0, 2], [1, 1]])
    rates = flag_rate_draws(records, "subject", counts)
    assert np.allclose(rates, [0.5, 1.0, 2 / 3])


def test_by_flag_says_when_no_record_is_flagged():
    frame = pd.DataFrame({"record": ["a", "b"], "aami_class": ["N", "S"]})
    for key in CNN_KEYS:
        frame[key] = ["N", "S"]
    records = pd.DataFrame({"record": ["a", "b"], "flagged": [False, False]})
    rows = pd.DataFrame(by_flag("toy", frame, records))
    flagged = rows[rows["records"] == "flagged"]
    assert flagged["macro_f1"].isna().all() and (flagged["note"] == "no flagged record").all()
    assert (rows.loc[rows["records"] == "unflagged", "macro_f1"] == 1.0).all()


def toy_set(records, subjects, n_per_record, seed) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_per_record * len(records)
    table = toy_signals(
        np.repeat(records, n_per_record), np.repeat(subjects, n_per_record), np.zeros(n, bool)
    )
    table["aami_class"] = CLASS_NAMES[rng.integers(0, 4, n)]
    table.loc[0, "aami_class"] = "Q"
    for key in CNN_KEYS:
        proba = rng.dirichlet(np.ones(4), size=n)
        table[key] = CLASS_NAMES[proba.argmax(axis=1)]
        table[[f"{key}_p{c}" for c in CLASS_NAMES]] = proba
    return table


def test_every_table_is_built_without_models_or_raw_records(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("phase 7 must not read records or load models")

    import ecg.data.records

    monkeypatch.setattr(ecg.data.records, "read_record", refuse)
    config = load_config()
    config = config.model_copy(
        update={"evaluation": config.evaluation.model_copy(update={"bootstrap_resamples": 50})}
    )
    sets = {
        "ds2": toy_set(["100", "202", "203"], ["100", "202", "203"], 40, 0),
        "incart": toy_set(["I01", "I02", "I03"], ["P01", "P01", "P02"], 40, 1),
    }
    thresholds = json.loads((REPO_ROOT / "results" / "conformal_thresholds.json").read_text())
    tables = compute_tables(sets, thresholds, BANDS, 0.2, config)
    conformal = tables["conformal"]
    assert set(conformal["set"]) == {"ds2", "ds2_no202", "incart"}
    assert len(conformal) == 3 * len(CNN_KEYS) * 2
    assert (conformal.loc[conformal["set"] == "ds2_no202", "n_groups"] == 2).all()
    assert (conformal.loc[conformal["set"] == "incart", "n_groups"] == 2).all()  # patients
    n_beats = conformal.groupby("set")["n_beats"].first()
    assert n_beats.to_dict() == {"ds2": 119, "ds2_no202": 79, "incart": 119}  # Q beats left out
    by_unit = tables["coverage_by_unit"]
    incart_units = by_unit.loc[by_unit["set"] == "incart", "unit_id"]
    assert set(incart_units) == {"P01", "P02"} and set(by_unit["unit"]) == {"record", "subject"}
    summary = tables["ood_summary"].set_index("set")
    assert summary.loc["incart", "n_patients"] == 2
    assert "incart_minus_ds2" in summary.index
    assert len(tables["ood_patients"]) == 2


def test_inputs_must_match_the_final_run(tmp_path):
    pred_dir, final_dir = tmp_path / "pred", tmp_path / "final"
    pred_dir.mkdir()
    final_dir.mkdir()
    for name in uncertainty.SAVED_FILES:
        (pred_dir / name).write_bytes(b"saved")
    run = {
        "mode": "final",
        "mlflow_run_id": "another run",
        "prediction_files": {name: {"sha256": "0" * 64} for name in uncertainty.SAVED_FILES},
    }
    (final_dir / "run.json").write_text(json.dumps(run))
    with pytest.raises(RuntimeError, match="not the record of the final run"):
        check_inputs(pred_dir, final_dir, "")
    run["mlflow_run_id"] = uncertainty.FINAL_RUN_ID
    (final_dir / "run.json").write_text(json.dumps(run))
    with pytest.raises(RuntimeError):
        check_inputs(pred_dir, final_dir, "")  # the saved files do not match their hashes


def test_the_module_imports_no_model_or_record_code():
    tree = ast.parse((REPO_ROOT / "src" / "ecg" / "uncertainty.py").read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            modules.add(node.module)
            if node.module == "ecg.final_eval":
                imported = {alias.name for alias in node.names}
                checks = {"check_files", "check_prereg", "frozen_prereg_text", "registered_values"}
                assert imported <= checks | {"FITTED_FILES", "INCART_SEED_OFFSET", "LEAVE_OUT"}
    forbidden = ("torch", "lightgbm", "onnx", "ecg.models", "ecg.data.records", "ecg.train")
    assert not any(m.startswith(forbidden) for m in modules)


def test_a_wrong_single_class_is_counted_apart_from_an_empty_set():
    # Three true S beats: one empty set, one set {N}, one set {S}.
    sets = np.array([[False] * 4, [True, False, False, False], [False, True, False, False]])
    stats = set_statistics(beat_table(sets, np.array([1, 1, 1])).sum().to_frame().T).iloc[0]
    assert stats["share_S_empty"] == pytest.approx(1 / 3)
    assert stats["share_S_wrong_singleton"] == pytest.approx(1 / 3)
    assert stats["coverage_S"] == pytest.approx(1 / 3)


def test_the_curve_says_when_a_class_has_dropped_out():
    proba = np.array([[0.9, 0.05, 0.03, 0.02], [0.3, 0.4, 0.2, 0.1], [0.1, 0.1, 0.75, 0.05]])
    labels = np.array(["N", "S", "V"])
    curve = abstain_curve(
        proba,
        labels,
        np.array([True, False, True]),
        np.array(["a", "b", "c"]),
        np.ones((2, 3), dtype=int),
        0.95,
        0.6,
    )
    sweep = curve[~curve["registered"]].set_index("cutoff")
    assert sweep.loc[0.25, "classes_present"] == "NSV" and sweep.loc[0.25, "all_classes_kept"]
    assert sweep.loc[0.5, "classes_present"] == "NV" and not sweep.loc[0.5, "all_classes_kept"]
    assert sweep.loc[0.5, "n_kept"] == 2
    assert curve[curve["registered"]].iloc[0]["classes_present"] == "NV"


def larger_sets() -> dict:
    ds2_records = ["100", "103", "105", "202", "203", "210"]
    incart_records = ["I01", "I02", "I03", "I04", "I05", "I06", "I07"]
    incart_patients = ["P01", "P01", "P02", "P03", "P03", "P04", "P05"]
    return {
        "ds2": toy_set(ds2_records, ds2_records, 30, 2),
        "incart": toy_set(incart_records, incart_patients, 30, 3),
    }


def small_config(n_resamples: int):
    config = load_config()
    update = {"bootstrap_resamples": n_resamples}
    return config.model_copy(update={"evaluation": config.evaluation.model_copy(update=update)})


def coverage_low(frame, unit, thresholds, seed) -> float:
    """Lower end of the causal marginal coverage interval, drawn with an explicit seed."""
    scored = frame[frame["aami_class"] != "Q"].reset_index(drop=True)
    groups = scored[unit].to_numpy()
    counts = resample_counts(len(np.unique(groups)), 200, seed)
    proba = uncertainty.proba_of(scored, "cnn_causal")
    y = uncertainty.class_index(scored["aami_class"])
    rows, _ = conformal_rows(proba, y, groups, counts, thresholds["cnn_causal"], 0.95)
    return rows[0]["coverage_ci_low"]


def test_each_set_uses_its_registered_seed_and_unit():
    config = small_config(200)
    sets = larger_sets()
    thresholds = json.loads((REPO_ROOT / "results" / "conformal_thresholds.json").read_text())
    tables = compute_tables(sets, thresholds, BANDS, 0.2, config)
    conformal = tables["conformal"].set_index(["set", "key", "method"])
    no202 = sets["ds2"][sets["ds2"]["record"] != "202"]
    cases = {"ds2": (sets["ds2"], "record", 0), "ds2_no202": (no202, "record", 0)}
    cases["incart"] = (sets["incart"], "subject", 1)
    for name, (frame, unit, seed) in cases.items():
        expected = coverage_low(frame, unit, thresholds, seed)
        assert conformal.loc[(name, "cnn_causal", "marginal"), "coverage_ci_low"] == expected
        # The check can tell the two seeds apart.
        assert expected != coverage_low(frame, unit, thresholds, 1 - seed)


def test_headline_metrics_are_named_and_unrounded():
    tables = compute_tables(
        larger_sets(),
        json.loads((REPO_ROOT / "results" / "conformal_thresholds.json").read_text()),
        BANDS,
        0.2,
        small_config(20),
    )
    metrics = headline_metrics(tables)
    row = tables["conformal"].iloc[0]
    name = f"{row['set']}_{row['key']}_{row['method']}_coverage_S"
    assert metrics[name] == row["coverage_S"]
    assert "incart_minus_ds2_record_flag_rate" in metrics
    assert "ds2_cnn_causal_registered_macro_f1_kept" in metrics
    assert tables["ood_summary"]["n_records"].dtype == "Int64"


def flag_rate_interval(frame, unit, seed, x=0.2) -> tuple[float, float]:
    """The record flag-rate interval, drawn with an explicit seed."""
    records = ood_records(frame, BANDS, x)
    counts = resample_counts(frame[unit].nunique(), 200, seed)
    low, high = np.percentile(flag_rate_draws(records, unit, counts), [2.5, 97.5])
    return float(low), float(high)


def flagged_sets() -> dict:
    """Test sets where some records have many out-of-range beats, so flag rates vary."""
    sets = larger_sets()
    for name, records in (("ds2", ["100", "203", "210"]), ("incart", ["I01", "I04", "I06"])):
        inside = sets[name]["record"].isin(records)
        sets[name].loc[inside, "causal_rr_prev"] = 5.0
    return sets


def test_ood_draws_use_each_sets_seed(monkeypatch):
    calls = []

    def recording(n_groups, n_resamples, seed):
        calls.append((n_groups, seed))
        return resample_counts(n_groups, n_resamples, seed)

    monkeypatch.setattr(uncertainty, "resample_counts", recording)
    sets = flagged_sets()
    thresholds = json.loads((REPO_ROOT / "results" / "conformal_thresholds.json").read_text())
    summary = compute_tables(sets, thresholds, BANDS, 0.2, small_config(200))["ood_summary"]
    # DS2: 6 records, seed 0; DS2 without 202: 5 records, seed 0; INCART: 5 patients, seed 1.
    assert calls == [(6, 0), (5, 0), (5, 1)]
    summary = summary.set_index("set")
    for name, unit, seed in (("ds2", "record", 0), ("incart", "subject", 1)):
        expected = flag_rate_interval(sets[name], unit, seed)
        got = summary.loc[name, ["record_flag_rate_ci_low", "record_flag_rate_ci_high"]]
        assert tuple(got) == pytest.approx(expected)
    ds2_draws = flag_rate_draws(
        ood_records(sets["ds2"], BANDS, 0.2), "record", resample_counts(6, 200, 0)
    )
    incart_draws = flag_rate_draws(
        ood_records(sets["incart"], BANDS, 0.2), "subject", resample_counts(5, 200, 1)
    )
    difference_low = np.percentile(incart_draws - ds2_draws, 2.5)
    assert summary.loc["incart_minus_ds2", "record_flag_rate_ci_low"] == pytest.approx(
        difference_low
    )
    # Q beats count in the OOD shares: each toy set has one.
    assert summary.loc["ds2", "n_beats"] == len(sets["ds2"])


def test_registered_point_interval_uses_the_real_draws():
    proba, y = toy_proba(600, seed=4)
    labels = CLASS_NAMES[y]
    groups = np.repeat(["a", "b", "c", "d", "e", "f"], 100)
    q = 0.45
    singleton = prediction_sets(proba, np.full(4, q)).sum(axis=1) == 1
    counts = resample_counts(6, 300, 0)
    curve = abstain_curve(proba, labels, singleton, groups, counts, 0.95, 1 - q)
    registered = curve[curve["registered"]].iloc[0]
    predicted = CLASS_NAMES[proba.argmax(axis=1)]
    _, matrices = group_confusions(labels[singleton], predicted[singleton], groups[singleton])
    draws = bootstrap_scores(matrices, counts, macro_f1)
    assert registered["macro_f1_kept_ci_low"] == pytest.approx(np.percentile(draws, 2.5))
    assert registered["macro_f1_kept_ci_high"] == pytest.approx(np.percentile(draws, 97.5))
    abstained = ~singleton & (labels == "S")
    assert registered["n_abstained_S"] == abstained.sum()
    assert registered["n_abstained_S_predicted_right"] == (abstained & (predicted == "S")).sum()


def test_no_abstention_must_match_the_final_scores():
    abstain = pd.DataFrame(
        {
            "set": ["ds2"],
            "key": ["cnn_causal"],
            "cutoff": [0.25],
            "registered": [False],
            "share_abstained": [0.0],
            "macro_f1_kept": [0.5],
        }
    )
    scores = pd.DataFrame(
        {"set": ["ds2"], "model": ["cnn"], "pipeline": ["causal"], "macro_f1": [0.5]}
    )
    check_no_abstention_matches_final(abstain, scores)
    scores["macro_f1"] = 0.51
    with pytest.raises(RuntimeError):
        check_no_abstention_matches_final(abstain, scores)
