import numpy as np
import pandas as pd
import pytest

from ecg.config import load_config
from ecg.data.beats import record_beats
from ecg.data.records import Record
from ecg.features import (
    BOOKKEEPING_COLUMNS,
    CAUSAL_RR,
    OFFLINE_RR,
    feature_columns,
    feature_settings_hash,
    morphology_columns,
    morphology_features,
    pipeline_columns,
    pipeline_windows,
    qrs_bounds,
    record_features,
    rr_features,
    running_median_corr,
)
from ecg.preprocess import bandpass, central_crop, robust_scale

CONFIG = load_config()
FS = 360


def test_rr_prev_and_next_from_known_intervals():
    samples = np.array([0, 360, 720, 1260])  # RR = 1 s, 1 s, 1.5 s
    rr = rr_features(samples, FS, "offline", local_beats=10)
    np.testing.assert_allclose(rr["rr_prev"], [np.nan, 1.0, 1.0, 1.5])
    np.testing.assert_allclose(rr["rr_next"], [1.0, 1.0, 1.5, np.nan])
    np.testing.assert_allclose(rr["rr_ratio"], [np.nan, 1.0, 1.0 / 1.5, np.nan])


def test_local_rr_uses_the_last_intervals_including_rr_prev():
    samples = np.array([0, 360, 720, 1260])
    rr = rr_features(samples, FS, "offline", local_beats=10)
    # Beat 3: local mean of (1, 1, 1.5) = 7/6.
    assert rr["rr_prev_local"][3] == pytest.approx(1.5 / (7 / 6))
    # Beat 2: local mean of (1, 1) = 1, next RR is 1.5.
    assert rr["rr_next_local"][2] == pytest.approx(1.5)


def test_local_rr_window_stops_at_local_beats():
    # 11 intervals of 1 s, then one of 2 s. With a 10-beat window the first interval drops out.
    rr_s = [1.0] * 11 + [2.0]
    samples = np.concatenate([[0], np.cumsum(rr_s)]) * FS
    rr = rr_features(samples.astype(int), FS, "offline", local_beats=10)
    assert rr["rr_prev_local"].iloc[-1] == pytest.approx(2.0 / ((9 * 1.0 + 2.0) / 10))


def test_record_rr_is_whole_record_median_offline_and_running_median_causal():
    samples = np.array([0, 360, 1080, 1800, 2520])  # RR = 1, 2, 2, 2 s
    offline = rr_features(samples, FS, "offline", local_beats=10)
    causal = rr_features(samples, FS, "causal", local_beats=10)
    assert offline["rr_prev_rec"][1] == pytest.approx(1.0 / 2.0)  # median of all = 2
    assert causal["rr_prev_rec"][1] == pytest.approx(1.0)  # median so far = 1
    assert causal["rr_prev_rec"][2] == pytest.approx(2.0 / 1.5)  # median of (1, 2)


def test_feature_sets_by_pipeline():
    samples = np.array([0, 360, 720])
    assert list(rr_features(samples, FS, "offline", 10).columns) == OFFLINE_RR
    assert list(rr_features(samples, FS, "causal", 10).columns) == CAUSAL_RR
    with pytest.raises(ValueError):
        rr_features(samples, FS, "online", 10)


def test_causal_rr_never_uses_later_beats():
    samples = np.array([0, 360, 700, 1100, 1400, 1800])
    changed = samples.copy()
    changed[4:] += 100
    a = rr_features(samples, FS, "causal", 10).iloc[:4]
    b = rr_features(changed, FS, "causal", 10).iloc[:4]
    pd.testing.assert_frame_equal(a, b)


def test_unsorted_samples_raise():
    with pytest.raises(ValueError):
        rr_features(np.array([0, 720, 360]), FS, "offline", 10)


def synthetic_record(symbols, rr_s=0.8, seconds=30):
    """A noisy record with spikes at regular beats, and its full beat-table rows."""
    rng = np.random.default_rng(0)
    signal = rng.normal(scale=0.01, size=seconds * FS)
    samples = (np.arange(len(symbols)) * rr_s * FS + FS).astype(np.int64)
    signal[samples] += 1.0
    rec = Record("mitdb", "900", FS, signal, samples, np.asarray(symbols))
    beats = record_beats(rec, subject="900", split="DS1")
    return rec, beats


def test_rr_counts_q_beats_so_removing_one_changes_its_neighbours():
    symbols = ["N"] * 10 + ["Q"] + ["N"] * 10
    rec, beats = synthetic_record(symbols)
    with_q, _ = record_features(beats, rec, CONFIG)
    assert "Q" in with_q["aami_class"].tolist()  # Q is kept through feature building

    # The same record with the Q beat removed from the table and the annotations.
    keep = np.asarray(symbols) != "Q"
    rec_no_q = Record(
        rec.db, rec.record_id, FS, rec.signal, rec.beat_samples[keep], rec.beat_symbols[keep]
    )
    no_q, _ = record_features(beats[keep].reset_index(drop=True), rec_no_q, CONFIG)

    before_q = rec.beat_samples[9]
    after_q = rec.beat_samples[11]
    rr_with = with_q.set_index("sample")
    rr_without = no_q.set_index("sample")
    assert rr_with.loc[before_q, "rr_next"] == pytest.approx(0.8)
    assert rr_without.loc[before_q, "rr_next"] == pytest.approx(1.6)
    assert rr_with.loc[after_q, "rr_prev"] == pytest.approx(0.8)
    assert rr_without.loc[after_q, "rr_prev"] == pytest.approx(1.6)
    assert rr_with.loc[after_q, "causal_rr_prev"] == pytest.approx(0.8)


def test_record_features_drop_edges_and_have_no_missing_rr():
    rec, beats = synthetic_record(["N"] * 30)
    feats, _ = record_features(beats, rec, CONFIG)
    # Beats sit at 360 + 288k: k = 0..7 fall before the 7 s warm-up, and the last is dropped.
    assert len(feats) == 21
    rr_cols = OFFLINE_RR + [f"causal_{c}" for c in CAUSAL_RR]
    assert not feats[rr_cols].isna().any().any()
    assert (feats["snap_shift"] == 0).all()  # spikes sit exactly on the annotations


def test_record_features_refuse_a_mismatched_table():
    rec, beats = synthetic_record(["N"] * 10)
    with pytest.raises(ValueError):
        record_features(beats.iloc[1:], rec, CONFIG)


def triangle_window(start=80, peak=90, end=100, n=252):
    w = np.zeros(n)
    w[start : peak + 1] = np.linspace(0.0, 1.0, peak - start + 1)
    w[peak : end + 1] = np.linspace(1.0, 0.0, end - peak + 1)
    return w


def test_qrs_bounds_on_a_triangle():
    windows = triangle_window()[None, :]
    onset, offset = qrs_bounds(windows, peak=90, half_width=36, slope_fraction=0.2)
    assert onset.tolist() == [80]
    assert offset.tolist() == [100]


def test_morphology_amplitudes_and_width():
    w = triangle_window()
    w[60] = -0.3  # Q dip, 30 samples before R (within 100 ms)
    w[120] = -0.4  # S dip, 30 samples after R
    w[200] = 0.5  # T-wave peak (after R + 150 ms = index 144)
    w[240] = -0.2
    feats = morphology_features(w[None, :], CONFIG.signal, CONFIG.morphology)
    row = feats.iloc[0]
    assert row["r_amp"] == 1.0
    assert row["q_amp"] == -0.3
    assert row["s_amp"] == -0.4
    assert row["t_max"] == 0.5
    assert row["t_min"] == -0.2


def test_qrs_width_in_ms_and_energy():
    feats = morphology_features(triangle_window()[None, :], CONFIG.signal, CONFIG.morphology)
    assert feats.loc[0, "qrs_width_ms"] == pytest.approx(20 * 1000 / FS)
    expected_energy = (triangle_window()[80:101] ** 2).sum()
    assert feats.loc[0, "qrs_energy"] == pytest.approx(expected_energy)


def test_median_correlation_flags_the_odd_beat():
    w = triangle_window()
    windows = np.stack([w, w, -w])
    feats = morphology_features(windows, CONFIG.signal, CONFIG.morphology)
    np.testing.assert_allclose(feats["median_corr"], [1.0, 1.0, -1.0])


def test_downsampled_beat_has_32_points():
    feats = morphology_features(triangle_window()[None, :], CONFIG.signal, CONFIG.morphology)
    ds_cols = [c for c in feats.columns if c.startswith("ds_")]
    assert ds_cols == [f"ds_{i:02d}" for i in range(32)]
    # The peak at index 90 of 252 lands near point 90 * 32 / 252 ≈ 11.4.
    assert feats[ds_cols].iloc[0].to_numpy().argmax() in (11, 12)


def test_feature_column_counts():
    morph = CONFIG.morphology
    assert len(feature_columns("offline", morph)) == 6 + 8 + 32
    assert len(feature_columns("causal", morph)) == 3 + 8 + 32
    assert len(feature_columns("none", morph)) == 8 + 32
    causal = pipeline_columns("causal", morph)
    assert len(causal) == 3 + 8 + 32 and all(c.startswith("causal_") for c in causal)
    assert pipeline_columns("offline", morph) == feature_columns("offline", morph)
    with pytest.raises(ValueError):
        feature_columns("both", morph)


@pytest.mark.parametrize("rr_set", ["none", "offline", "causal"])
@pytest.mark.parametrize("pipeline", ["offline", "causal"])
def test_no_id_or_bookkeeping_column_is_ever_a_model_input(rr_set, pipeline):
    columns = feature_columns(rr_set, CONFIG.morphology, pipeline)
    forbidden = {
        "db",
        "record",
        "subject",
        "sample",
        "symbol",
        "aami_class",
        "split",
        "fold",
        "snap_shift",
        "snap_on_boundary",
        "causal_snap_shift",
        "causal_snap_on_boundary",
        "causal_scale_mv",
    }
    assert forbidden == set(BOOKKEEPING_COLUMNS)
    assert not forbidden & set(columns)
    assert len(set(columns)) == len(columns)


def test_feature_columns_exist_in_the_feature_table():
    rec, beats = synthetic_record(["N"] * 30)
    feats, _ = record_features(beats, rec, CONFIG)
    for rr_set in ("none", "offline", "causal"):
        for pipeline in ("offline", "causal"):
            assert set(feature_columns(rr_set, CONFIG.morphology, pipeline)) <= set(feats.columns)
    morph = morphology_features(triangle_window()[None, :], CONFIG.signal, CONFIG.morphology)
    assert list(morph.columns) == morphology_columns(CONFIG.morphology)


def test_feature_settings_hash_tracks_only_feature_sections():
    base = feature_settings_hash(CONFIG)
    gbm_changed = CONFIG.model_copy(
        update={"gbm": CONFIG.gbm.model_copy(update={"num_leaves": 31})}
    )
    morph_changed = CONFIG.model_copy(
        update={"morphology": CONFIG.morphology.model_copy(update={"qrs_slope_fraction": 0.3})}
    )
    assert feature_settings_hash(gbm_changed) == base
    assert feature_settings_hash(morph_changed) != base


def test_window_rule_drops_keep_ids_rr_and_morphology_aligned():
    n = 30 * FS
    regular = list(range(400, n - 400, 288))
    # Beat 2 sits 100 samples from the start (< 90 + 5 + 18) and the second-to-last beat
    # 150 samples from the end (< 162 + 5 + 18), so the window rule drops both. The warm-up
    # is switched off here, otherwise it would drop the early beats first.
    samples = np.array([50, 100] + regular + [n - 150, n - 60])
    rng = np.random.default_rng(1)
    signal = rng.normal(scale=0.01, size=n)
    signal[samples] += 1.0
    symbols = np.array(["N"] * len(samples))
    symbols[5] = "V"  # a marker to check rows stay aligned
    rec = Record("mitdb", "901", FS, signal, samples, symbols)
    beats = record_beats(rec, subject="901", split="DS1")
    no_warmup = CONFIG.causal.model_copy(update={"filter_settle_s": 0.0, "min_history_s": 0.0})

    feats, _ = record_features(beats, rec, CONFIG.model_copy(update={"causal": no_warmup}))
    np.testing.assert_array_equal(feats["sample"], samples[2:-2])
    # The first kept beat's RR reaches back to the dropped beat at sample 100.
    assert feats.loc[0, "rr_prev"] == pytest.approx((samples[2] - 100) / FS)
    assert feats.loc[feats["sample"] == samples[5], "aami_class"].item() == "V"
    assert (feats["r_amp"] > 0).all()  # every window is centred on its own spike


def test_running_median_corr_uses_only_earlier_windows():
    rng = np.random.default_rng(5)
    windows = rng.normal(size=(6, 252))
    corr = running_median_corr(windows)
    assert np.isnan(corr[0])  # no earlier beat to compare with
    assert corr[1] == pytest.approx(np.corrcoef(windows[1], windows[0])[0, 1])
    template = np.median(windows[:4], axis=0)
    assert corr[4] == pytest.approx(np.corrcoef(windows[4], template)[0, 1])
    changed = windows.copy()
    changed[4:] += rng.normal(size=(2, 252))
    np.testing.assert_array_equal(running_median_corr(changed)[:4], corr[:4])


def test_first_kept_beat_has_no_causal_median_corr():
    rec, beats = synthetic_record(["N"] * 40, seconds=40)
    feats, _ = record_features(beats, rec, CONFIG)
    assert np.isnan(feats.loc[0, "causal_median_corr"])
    assert feats.loc[1:, "causal_median_corr"].notna().all()
    assert feats["median_corr"].notna().all()


def test_window_scaling_record_mad_offline_and_past_mad_causal():
    rec, beats = synthetic_record(["N"] * 40, seconds=40)
    samples = beats["sample"].to_numpy()[10:20]
    sig, margin = CONFIG.signal, CONFIG.signal.shift_margin
    offsets = np.arange(-sig.window_before - margin, sig.window_after + margin)

    wide, peaks, _, _ = pipeline_windows(rec.signal, samples, CONFIG, "offline")
    filtered = bandpass(rec.signal, sig, "offline")
    raw = filtered[peaks[:, None] + offsets]
    centred = raw - np.median(raw[:, margin:-margin], axis=1, keepdims=True)
    np.testing.assert_allclose(wide, centred / robust_scale(filtered))

    wide, peaks, _, returned_scale = pipeline_windows(rec.signal, samples, CONFIG, "causal")
    filtered = bandpass(rec.signal, sig, "causal")
    raw = filtered[peaks[:, None] + offsets]
    centred = raw - np.median(raw[:, margin:-margin], axis=1, keepdims=True)
    scale = np.array([robust_scale(filtered[max(1800, p - 3600) : p]) for p in peaks])
    np.testing.assert_allclose(wide, centred / scale[:, None])
    np.testing.assert_allclose(returned_scale, scale)


def test_causal_features_and_window_ignore_signal_after_the_window_end():
    rec, beats = synthetic_record(["N"] * 40, seconds=40)
    feats, windows = record_features(beats, rec, CONFIG)
    i = 12
    snapped = feats.loc[i, "sample"] + feats.loc[i, "causal_snap_shift"]
    window_end = snapped + CONFIG.signal.window_after - 1  # peak + 161

    changed_signal = rec.signal.copy()
    rng = np.random.default_rng(6)
    changed_signal[window_end + 1 :] += rng.normal(scale=0.5, size=len(rec.signal) - window_end - 1)
    changed = Record(rec.db, rec.record_id, FS, changed_signal, rec.beat_samples, rec.beat_symbols)
    feats2, windows2 = record_features(beats, changed, CONFIG)

    causal = [c for c in feats.columns if c.startswith("causal_")]
    pd.testing.assert_frame_equal(feats.loc[:i, causal], feats2.loc[:i, causal])
    margin = CONFIG.signal.shift_margin
    np.testing.assert_array_equal(
        central_crop(windows["causal"][: i + 1], margin),
        central_crop(windows2["causal"][: i + 1], margin),
    )
    # The offline pipeline does see the change (zero-phase filter, record-wide scale).
    assert not np.allclose(feats.loc[i, "r_amp"], feats2.loc[i, "r_amp"])
