import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from ecg import h3
from ecg.config import REPO_ROOT, load_config
from ecg.final_eval import member_paths
from ecg.models.cnn import BeatCNN
from ecg.models.gbm import per_class_weights

CONFIG = load_config()
FS = CONFIG.signal.fs
WARMUP = 7 * FS
LABEL_END = h3.LABEL_SECONDS * FS
FROZEN_CNN_PRESENT = all(p.exists() for _, _, p in member_paths("cnn", "causal", CONFIG))


def patient_table(records=("a", "b"), n=12, start=WARMUP, step=30_000):
    rows = []
    for record in records:
        for i in range(n):
            rows.append({"record": record, "sample": start + i * step, "aami_class": "N"})
    return pd.DataFrame(rows)


def test_beats_before_minute_5_are_candidates_and_the_rest_test_beats():
    table = pd.DataFrame(
        {"record": "a", "sample": [WARMUP, LABEL_END - 1, LABEL_END], "aami_class": "N"}
    )
    is_candidate, is_test = h3.patient_split(table, FS, WARMUP)
    assert is_candidate.tolist() == [True, True, False]
    assert is_test.tolist() == [False, False, True]


def test_a_beat_in_the_warm_up_or_a_q_beat_is_refused():
    early = pd.DataFrame({"record": "a", "sample": [WARMUP - 1], "aami_class": "N"})
    with pytest.raises(ValueError, match="warm-up"):
        h3.patient_split(early, FS, WARMUP)
    q_beat = pd.DataFrame({"record": "a", "sample": [WARMUP], "aami_class": "Q"})
    with pytest.raises(ValueError, match="Q beats"):
        h3.patient_split(q_beat, FS, WARMUP)


def test_labelled_beats_are_the_first_k_candidates_of_the_record_in_time_order():
    table = pd.DataFrame(
        {
            "record": ["a", "b", "a", "a", "a"],
            "sample": [9000, 3000, 5000, 3000, LABEL_END + 10],
            "aami_class": "N",
        }
    )
    is_candidate, _ = h3.patient_split(table, FS, WARMUP)
    assert h3.labelled_rows(table, is_candidate, "a", 2).tolist() == [3, 2]
    # Fewer candidates than k: all of them, never a test beat.
    assert h3.labelled_rows(table, is_candidate, "a", 500).tolist() == [3, 2, 0]


def test_weights_are_scaled_on_the_combined_beats_then_patient_beats_times_10():
    y_pool = np.array([0] * 90 + [1] * 10)
    y_patient = np.array([1, 1, 0])
    weights = h3.training_weights(y_pool, y_patient)
    combined = per_class_weights(np.concatenate([y_pool, y_patient]))
    np.testing.assert_allclose(weights[:100], combined[y_pool])
    np.testing.assert_allclose(weights[100:], 10 * combined[y_patient])
    assert weights[:100].mean() != pytest.approx(1.0)  # no renormalisation after the factor


def test_weighted_loss_equals_cross_entropy_with_class_weights():
    torch.manual_seed(0)
    logits, y = torch.randn(50, 4), torch.randint(0, 4, (50,))
    class_weights = torch.tensor([0.5, 2.0, 1.0, 3.0])
    expected = nn.CrossEntropyLoss(weight=class_weights)(logits, y)
    got = h3.weighted_cross_entropy(logits, y, class_weights[y])
    torch.testing.assert_close(got, expected)


def test_head_on_cached_inputs_gives_the_full_model_logits():
    torch.manual_seed(0)
    model = BeatCNN(n_rr=4, dropout=0.3).eval()
    windows = np.random.default_rng(0).normal(size=(300, 252)).astype(np.float32)
    rr = np.random.default_rng(1).normal(size=(300, 4))
    inputs = h3.head_inputs(model, windows, rr)
    with torch.no_grad():
        full = model(torch.as_tensor(windows)[:, None, :], torch.as_tensor(rr).float()).numpy()
    np.testing.assert_allclose(h3.head_logits(model.head, inputs), full, atol=1e-6)


def test_fine_tuning_is_seeded_and_leaves_the_frozen_head_unchanged():
    torch.manual_seed(0)
    head = BeatCNN(n_rr=4, dropout=0.3).head
    before = [p.detach().clone() for p in head.parameters()]
    inputs = torch.randn(600, 80)
    y = np.random.default_rng(0).integers(0, 4, 600)
    weights = np.ones(600)
    first = h3.fine_tune_head(head, inputs, y, weights, seed=3)
    second = h3.fine_tune_head(head, inputs, y, weights, seed=3)
    other = h3.fine_tune_head(head, inputs, y, weights, seed=4)
    for a, b in zip(first.parameters(), second.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    for a, b in zip(head.parameters(), before, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert not first.training
    assert not torch.equal(first[1].weight, other[1].weight)


def test_gbm_trains_the_fixed_number_of_rounds():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(400, 3)), columns=["a", "b", "c"])
    y = np.repeat([0, 1, 2, 3], 100)
    booster = h3.fit_gbm(X, y, np.ones(400), seed=0, config=CONFIG)
    assert booster.num_trees() == h3.GBM_ROUNDS * 4


def test_k_0_is_shared_and_equal_training_sets_share_a_key():
    pool = patient_table(records=("p",), n=4).assign(record="p")
    patients = patient_table(records=("a", "b"), n=12)
    plan = h3.Plan(pool, patients, ["a", "b"], h3.K_VALUES, False, CONFIG)
    assert plan.fit_key("a", 0) == plan.fit_key("b", 0) == (None, None, 0)
    # Beats at 7 s plus steps of 30,000 samples: 4 fall before minute 5, so k 20 and 500
    # label the same 4 beats.
    assert plan.fit_key("a", 20) == plan.fit_key("a", 500) == (None, "a", 4)
    held_out = h3.Plan(pool, patients, ["a", "b"], h3.K_VALUES, True, CONFIG)
    assert held_out.fit_key("a", 0) != held_out.fit_key("b", 0)
    assert len(held_out.pool_rows("p")) == 0


def toy_test_set():
    rows = []
    for record in ("r1", "r2", "r3", "r4"):
        rows += [{"record": record, "aami_class": c} for c in ["N"] * 8 + ["S"] * 2]
    return pd.DataFrame(rows)


def test_gains_are_paired_and_the_verdict_needs_the_interval_above_0():
    test = toy_test_set()
    truth = test["aami_class"].to_numpy()
    all_normal = np.full(len(test), "N")
    predictions = {"gbm": {0: all_normal, 100: truth}, "cnn": {0: all_normal, 100: all_normal}}
    rows = h3.gain_rows(test, predictions, {"ds2": ["r1", "r2", "r3", "r4"]}, 0, 200, 0.95)
    scores = pd.DataFrame(rows)
    gbm = scores[(scores["model"] == "gbm") & (scores["k"] == 100)].iloc[0]
    assert gbm["macro_f1"] == pytest.approx(1.0)
    assert gbm["s_f1_gain"] == pytest.approx(1.0)
    assert gbm["macro_f1_gain_ci_low"] > 0
    verdicts = h3.verdicts(scores, "ds2").set_index("model")["verdict"]
    assert verdicts["gbm"] == "supported" and verdicts["cnn"] == "not supported"


def test_gbm_predictions_line_up_with_the_test_table(monkeypatch):
    class Constant:
        def __init__(self, value):
            self.value = value

        def predict(self, X, raw_score):
            return np.full((len(X), 4), self.value)

    def fake_fit(X, y, weights, seed, config):
        return Constant(float(len(y)))  # the training size tells the fits apart

    monkeypatch.setattr(h3, "fit_gbm", fake_fit)
    monkeypatch.setattr(h3, "pipeline_columns", lambda pipeline, morph: ["x"])
    pool = patient_table(records=("p",), n=6).assign(x=0.0)
    patients = pd.concat(
        [patient_table(records=("a",), n=8), patient_table(records=("b",), n=6, step=60_000)],
        ignore_index=True,
    ).assign(x=0.0)
    plan = h3.Plan(pool, patients, ["a", "b"], (0, 20), False, CONFIG)
    logits = h3.predict_gbm(plan, CONFIG)
    test = plan.test_table()
    assert logits[20].shape == (len(h3.GBM_SEEDS), len(test), 4)
    # k 20 labels every candidate: 4 for a and 2 for b, so a's fit sees 6 + 4 beats and
    # b's sees 6 + 2. Each test beat must carry its own record's fit.
    expected = np.where(test["record"] == "a", 10.0, 8.0)
    assert np.all(logits[20][:, :, 0] == expected)
    assert np.all(logits[0] == 6)


def test_scoring_refuses_until_every_model_and_k_is_saved(tmp_path):
    pool = patient_table(records=("p",), n=4)
    plan = h3.Plan(pool, patient_table(records=("a",), n=12), ["a"], (0, 20), False, CONFIG)
    h3.save_plan(tmp_path, plan)
    n_test = len(plan.test_table())
    h3.save_logits(tmp_path, "gbm", {0: np.zeros((3, n_test, 4)), 20: np.zeros((3, n_test, 4))})
    with pytest.raises(RuntimeError, match="cnn"):
        h3.load_predictions(tmp_path, (0, 20))
    h3.save_logits(tmp_path, "cnn", {0: np.zeros((15, n_test, 4))})
    with pytest.raises(RuntimeError, match="missing for k"):
        h3.load_predictions(tmp_path, (0, 20))


def test_gain_intervals_use_the_final_evaluation_draws():
    from ecg.bootstrap import bootstrap_scores, group_confusions, resample_counts
    from ecg.evaluate import h1_statistics, interval

    test = toy_test_set()
    pred = test["aami_class"].to_numpy().copy()
    pred[::3] = "N"
    predictions = {"gbm": {0: pred, 100: pred}}
    rows = h3.gain_rows(test, predictions, {"ds2": ["r1", "r2", "r3", "r4"]}, 7, 300, 0.95)
    # final_eval.score_all draws resample_counts(records.nunique(), n, seed) over np.unique order
    counts = resample_counts(test["record"].nunique(), 300, 7)
    _, matrices = group_confusions(test["aami_class"], pred, test["record"])
    low, high, _ = interval(bootstrap_scores(matrices, counts, h1_statistics)[:, 0], 0.95)
    assert (rows[0]["macro_f1_ci_low"], rows[0]["macro_f1_ci_high"]) == (low, high)


def test_h3_never_names_the_external_test_set():
    source = (REPO_ROOT / "src" / "ecg" / "h3.py").read_text(encoding="utf-8").lower()
    assert "incart" not in source


@pytest.mark.data
@pytest.mark.skipif(not FROZEN_CNN_PRESENT, reason="needs the frozen models in models/cv")
def test_cached_inputs_match_a_frozen_member_on_ds1_beats():
    from ecg.__main__ import load_features, load_windows
    from ecg.cv import scored_beats, scored_windows
    from ecg.final_eval import cnn_member_logits
    from ecg.preprocess import central_crop

    config = CONFIG.model_copy(update={"cnn": CONFIG.cnn.model_copy(update={"device": "cpu"})})
    features = load_features(config)
    windows = load_windows(config, features, "causal")
    table = scored_beats(features).iloc[:2000].reset_index(drop=True)
    wide = scored_windows(features, windows)[:2000]
    path = member_paths("cnn", "causal", config)[0][2]
    plan = h3.Plan(table, table, [], (0,), False, config)
    central = central_crop(wide, config.signal.shift_margin)
    model, pool_in, _ = h3.member_inputs(path, plan, central, central)
    expected = cnn_member_logits(path, "causal", table, wide, config)
    np.testing.assert_allclose(h3.head_logits(model.head, pool_in), expected, atol=1e-6)
