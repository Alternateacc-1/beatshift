import io
import json
import logging

import numpy as np
import pandas as pd
import pytest
import wfdb
from fastapi.testclient import TestClient
from golden import snippet_path

from ecg.api import inference
from ecg.api.app import app, logger

client = TestClient(app)
METADATA = json.loads((inference.MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
STRIP = np.load(snippet_path("mitdb_101"))


def npy_bytes(signal) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, np.asarray(signal))
    return buffer.getvalue()


def post_npy(signal, fs="360", units="mV", name="strip.npy"):
    data = {k: v for k, v in {"fs": fs, "units": units}.items() if v is not None}
    return client.post("/v1/analyze", files={"files": (name, npy_bytes(signal))}, data=data)


def test_health():
    assert client.get("/health").json() == {"status": "ok", "model": "ecg_cnn_causal_v1"}


def test_version_reports_the_model_metadata():
    version = client.get("/version").json()
    assert version["onnx_sha256"] == METADATA["onnx_sha256"]
    assert version["config_hash"] == METADATA["config_hash"]
    assert version["conformal_q"] == METADATA["conformal"]["q"]
    assert version["headline_metrics"] == METADATA["headline_metrics"]


def test_valid_upload_gives_beats_counts_and_disclaimer():
    response = post_npy(STRIP)
    assert response.status_code == 200
    body = response.json()
    assert body["n_beats"] == len(body["beats"]) > 0
    assert sum(body["counts"].values()) == body["n_beats"]
    assert body["disclaimer"] == inference.DISCLAIMER
    assert inference.WARMUP_NOTE in body["notes"]
    assert min(b["time_s"] for b in body["beats"]) >= 7.0
    for beat in body["beats"]:
        assert abs(sum(beat["probabilities"].values()) - 1) < 1e-5
        assert len(beat["prediction_set"]) <= 1
        assert beat["low_confidence"] == (beat["prediction_set"] == [])


def test_low_confidence_uses_the_stored_q_exactly():
    q = METADATA["conformal"]["q"]
    top = 1 - q
    proba = np.array([[top, 1 - top, 0, 0], [np.nextafter(top, 0), 1 - top, 0, 0]])
    flags = inference.low_confidence(inference.marginal_set(proba, q))
    assert flags.tolist() == [False, True]


def test_csv_upload_with_a_header_line():
    text = "ecg_mv\n" + "\n".join(f"{v:.6f}" for v in STRIP)
    response = client.post(
        "/v1/analyze",
        files={"files": ("strip.csv", text.encode())},
        data={"fs": "360", "units": "mV"},
    )
    assert response.status_code == 200
    assert response.json()["n_beats"] > 0


def test_resampled_upload_says_so():
    from scipy.signal import resample_poly

    response = post_npy(resample_poly(STRIP, 250, 360), fs="250")
    assert response.status_code == 200
    body = response.json()
    assert "Resampled from 250 Hz to 360 Hz." in body["notes"]
    assert body["n_beats"] > 0


def write_wfdb(folder, names=("MLII", "V1"), units="mV"):
    signals = np.column_stack([STRIP, STRIP * 0.5])
    wfdb.wrsamp(
        "rec",
        fs=360,
        units=[units, units],
        sig_name=list(names),
        p_signal=signals,
        fmt=["16", "16"],
        write_dir=str(folder),
    )
    return {
        "rec.hea": (folder / "rec.hea").read_bytes(),
        "rec.dat": (folder / "rec.dat").read_bytes(),
    }


def post_wfdb(parts, lead=None):
    files = [("files", (name, content)) for name, content in parts.items()]
    data = {"lead": lead} if lead else {}
    return client.post("/v1/analyze", files=files, data=data)


def test_wfdb_upload_picks_mlii_by_name(tmp_path):
    response = post_wfdb(write_wfdb(tmp_path, names=("V1", "MLII")))
    assert response.status_code == 200
    body = response.json()
    assert body["lead"] == "MLII"
    assert "Lead used: MLII." in body["notes"]


def test_wfdb_upload_without_a_known_lead_lists_the_leads(tmp_path):
    response = post_wfdb(write_wfdb(tmp_path, names=("V1", "V5")))
    assert response.status_code == 422
    assert "V1" in response.json()["detail"]
    assert post_wfdb(write_wfdb(tmp_path, names=("V1", "V5")), lead="V5").status_code == 200


def test_wfdb_upload_in_microvolts_is_refused(tmp_path):
    response = post_wfdb(write_wfdb(tmp_path, units="uV"))
    assert response.status_code == 422
    assert "mV" in response.json()["detail"]


def test_upload_over_20_mb_gives_413():
    big = b"\0" * (inference.MAX_UPLOAD_BYTES + 1)
    response = client.post("/v1/analyze", files={"files": ("x.npy", big)}, data={"fs": "360"})
    assert response.status_code == 413


@pytest.mark.parametrize(
    "fs, units, message",
    [
        (None, "mV", "fs is required"),
        ("99", "mV", "between 100 and 1000"),
        ("1001", "mV", "between 100 and 1000"),
        ("360.5", "mV", "whole number"),
        ("360", None, "units"),
        ("360", "uV", "units"),
    ],
)
def test_bad_fs_or_units_give_422(fs, units, message):
    response = post_npy(STRIP, fs=fs, units=units)
    assert response.status_code == 422
    assert message in response.json()["detail"]


def test_nan_too_long_two_channels_and_unknown_files_give_422():
    with_nan = STRIP.copy()
    with_nan[100] = np.nan
    assert post_npy(with_nan).status_code == 422
    too_long = np.tile(STRIP, 61)[: 360 * 60 * 30 + 1]
    assert "30 minutes" in post_npy(too_long).json()["detail"]
    assert post_npy(np.column_stack([STRIP, STRIP])).status_code == 422
    assert post_npy(STRIP, name="strip.txt").status_code == 422


def flat_strip(peak_to_peak, seconds=10):
    t = np.arange(360 * seconds) / 360
    return peak_to_peak / 2 * np.sin(2 * np.pi * 0.2 * t)


def test_a_flat_line_is_refused_just_below_the_limit_and_accepted_just_above():
    below = post_npy(flat_strip(0.999 * inference.FLAT_PEAK_TO_PEAK_MV))
    assert below.status_code == 422
    assert "flat line" in below.json()["detail"]
    above = post_npy(flat_strip(1.01 * inference.FLAT_PEAK_TO_PEAK_MV))
    assert above.status_code == 200


def test_a_strip_with_no_detections_returns_an_empty_beat_list():
    body = post_npy(flat_strip(1.01 * inference.FLAT_PEAK_TO_PEAK_MV)).json()
    assert body["n_detected"] == 0
    assert body["beats"] == [] and body["n_beats"] == 0
    assert inference.NO_BEATS_NOTE in body["notes"]
    assert body["out_of_range"]["share"] is None
    assert body["out_of_range"]["warning"] is False


def test_a_3_s_strip_has_detections_but_all_fall_in_the_warm_up():
    noise = np.random.default_rng(0).normal(0, 0.01, 360 * 3)
    response = post_npy(noise)
    assert response.status_code == 200
    body = response.json()
    assert body["n_detected"] > 0
    assert body["beats"] == []
    assert inference.WARMUP_NOTE in body["notes"]
    assert inference.NO_BEATS_NOTE in body["notes"]


@pytest.mark.parametrize("n_samples", [2, 36, 300])
def test_a_strip_under_1_s_returns_an_empty_beat_list(n_samples):
    strip = np.random.default_rng(0).normal(0, 0.05, n_samples)
    response = post_npy(strip)
    assert response.status_code == 200
    body = response.json()
    assert body["n_detected"] == 0 and body["beats"] == []
    assert inference.NO_BEATS_NOTE in body["notes"]


def test_a_partly_flat_strip_still_returns_200():
    strip = STRIP.copy()
    strip[360 * 15 : 360 * 20] = 0.0
    response = post_npy(strip)
    assert response.status_code == 200
    times = [b["time_s"] for b in response.json()["beats"]]
    assert not any(15 < t < 20 for t in times)


def test_out_of_range_warning_needs_the_minimum_number_of_beats():
    body = post_npy(STRIP).json()
    part = body["out_of_range"]
    assert part["n_beats_checked"] < inference.MIN_OUT_OF_RANGE_BEATS
    assert part["warning"] is False and part["share"] is not None
    assert any(note.startswith("Too few beats") for note in body["notes"])


def test_out_of_range_warning_fires_above_the_limit_with_enough_beats():
    model = inference.load_model()
    table = {
        "causal_rr_prev": np.full(120, 5.0),  # far outside the DS1 band
        "causal_scale_mv": np.full(120, 0.1),
        "causal_r_amp": np.full(120, 10.0),
    }
    central = np.random.default_rng(0).normal(0, 0.1, size=(120, 252))
    notes = []
    outside = inference.beat_out_of_range(pd.DataFrame(table), central, model)
    part = inference._out_of_range(outside, model, notes)
    assert part["share"] == 1.0 and part["warning"] is True
    assert "fitted on 30-minute recordings" in notes[-1]


def test_one_json_log_line_per_request_without_signal_values():
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logger.addHandler(handler)
    try:
        post_npy(STRIP)
    finally:
        logger.removeHandler(handler)
    assert len(records) == 1
    entry = records[0].msg
    assert entry["path"] == "/v1/analyze" and entry["status"] == 200
    assert entry["n_samples"] == len(STRIP) and entry["n_beats"] > 0
    assert all(not isinstance(v, list | dict) for v in entry.values())


def test_every_response_carries_a_request_id_that_matches_its_log_line():
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logger.addHandler(handler)
    try:
        response = client.get("/health")
    finally:
        logger.removeHandler(handler)
    request_id = response.headers["X-Request-ID"]
    assert len(request_id) == 12 and records[0].msg["request_id"] == request_id


def test_a_plain_caller_request_id_is_echoed_and_an_unsafe_one_replaced():
    echoed = client.get("/health", headers={"X-Request-ID": "trace-42.a_b"})
    assert echoed.headers["X-Request-ID"] == "trace-42.a_b"
    for unsafe in ("has space", "x" * 65, "line\\nbreak"):
        replaced = client.get("/health", headers={"X-Request-ID": unsafe})
        assert replaced.headers["X-Request-ID"] != unsafe


def test_refused_uploads_also_carry_a_request_id():
    response = client.post("/v1/analyze", headers={"Content-Length": str(10**9)})
    assert response.status_code == 413 and response.headers["X-Request-ID"]


def test_the_service_refuses_a_model_file_that_does_not_match_its_hash(tmp_path):
    (tmp_path / "metadata.json").write_text(json.dumps(METADATA), encoding="utf-8")
    (tmp_path / "model.onnx").write_bytes(b"not the model")
    with pytest.raises(RuntimeError, match="SHA-256"):
        inference.load_model(tmp_path)


def test_the_service_refuses_other_feature_settings(tmp_path):
    changed = {**METADATA, "feature_settings_hash": "000000000000"}
    (tmp_path / "metadata.json").write_text(json.dumps(changed), encoding="utf-8")
    (tmp_path / "model.onnx").write_bytes((inference.MODEL_DIR / "model.onnx").read_bytes())
    with pytest.raises(RuntimeError, match="feature settings"):
        inference.load_model(tmp_path)


def test_empty_and_complex_npy_files_give_422():
    response = client.post(
        "/v1/analyze", files={"files": ("strip.npy", b"")}, data={"fs": "360", "units": "mV"}
    )
    assert response.status_code == 422
    complex_response = post_npy(STRIP.astype(np.complex128))
    assert complex_response.status_code == 422
    assert "real numbers" in complex_response.json()["detail"]


def test_csv_with_a_byte_order_mark_keeps_its_first_sample():
    text = "\ufeff" + "\n".join(f"{v:.6f}" for v in STRIP)
    response = client.post(
        "/v1/analyze",
        files={"files": ("strip.csv", text.encode("utf-8"))},
        data={"fs": "360", "units": "mV"},
    )
    assert response.status_code == 200
    assert response.json()["duration_s"] == len(STRIP) / 360


def test_two_files_with_the_same_name_give_422():
    files = [("files", ("strip.npy", npy_bytes(STRIP))), ("files", ("strip.npy", b""))]
    response = client.post("/v1/analyze", files=files, data={"fs": "360", "units": "mV"})
    assert response.status_code == 422
    assert "named" in response.json()["detail"]


def test_a_dat_file_with_another_name_than_the_header_gives_422(tmp_path):
    # The header could read MLII from rec.dat; an upload of some other .dat is refused, so
    # samples of another lead are never reported as MLII.
    parts = write_wfdb(tmp_path)
    parts["other.dat"] = parts.pop("rec.dat")
    response = post_wfdb(parts)
    assert response.status_code == 422
    assert "rec.dat" in response.json()["detail"]


def test_a_multi_segment_wfdb_header_gives_422():
    header = b"rec/2 1 360 720\nseg1 360\nseg2 360\n"
    response = post_wfdb({"rec.hea": header, "rec.dat": b"\0" * 16})
    assert response.status_code == 422
    assert "multi-segment" in response.json()["detail"]


def test_a_post_without_content_length_gives_411():
    response = client.post(
        "/v1/analyze",
        content=iter([b"x" * 10]),
        headers={"content-type": "multipart/form-data; boundary=x"},
    )
    assert response.status_code == 411


def test_a_request_that_fails_inside_still_writes_one_log_line(monkeypatch):
    def fail(strip, model):
        raise RuntimeError("boom")

    monkeypatch.setattr(inference, "analyze", fail)
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logger.addHandler(handler)
    try:
        response = TestClient(app, raise_server_exceptions=False).post(
            "/v1/analyze",
            files={"files": ("strip.npy", npy_bytes(STRIP))},
            data={"fs": "360", "units": "mV"},
        )
    finally:
        logger.removeHandler(handler)
    assert response.status_code == 500
    assert [r.msg["status"] for r in records] == [500]


def test_five_minutes_of_noise_give_beats_and_the_out_of_range_warning():
    # XQRS finds "beats" in pure noise and the model labels them; the warning is what flags it.
    noise = np.random.default_rng(1).normal(0, 0.05, 360 * 300)
    body = post_npy(noise).json()
    assert body["n_beats"] >= inference.MIN_OUT_OF_RANGE_BEATS
    assert body["out_of_range"]["share"] == 1.0
    assert body["out_of_range"]["warning"] is True
    assert all(beat["out_of_range"] for beat in body["beats"])


def test_the_out_of_range_share_is_the_mean_of_the_per_beat_flags():
    body = post_npy(np.load(snippet_path("mitdb_201"))).json()
    flags = [beat["out_of_range"] for beat in body["beats"]]
    assert flags and body["out_of_range"]["share"] == np.mean(flags)
