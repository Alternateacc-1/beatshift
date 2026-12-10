import numpy as np
from synthetic import synthetic_record

from ecg.rpeaks import (
    DROPPED,
    EXTRA,
    IGNORED,
    MATCHED,
    NOT_DETECTED,
    SCORED,
    detect_peaks,
    match_outcomes,
    match_peaks,
    tolerance_samples,
)


def test_tolerance_is_150_ms():
    assert tolerance_samples(360) == 54


def test_match_includes_the_tolerance_and_excludes_one_more():
    reference = np.array([1000, 2000])
    assert list(match_peaks(reference, np.array([1054, 2055]), 54)) == [0, -1]
    assert list(match_peaks(reference, np.array([946, 1945]), 54)) == [0, -1]


def test_match_is_one_to_one():
    # One detection between two reference beats goes to the closer one only.
    match = match_peaks(np.array([1000, 1040]), np.array([1030]), 54)
    assert list(match) == [-1, 0]


def test_match_with_no_detections():
    assert list(match_peaks(np.array([10, 20]), np.array([], dtype=np.int64), 54)) == [-1, -1]


def test_match_outcomes_cover_every_case():
    ref = np.array([1000, 2000, 3000, 4000, 5000])
    # beat 3 is Q (not scored); beat 4 has no detection
    ref_scored = np.array([True, True, True, False, True])
    det = np.array([1010, 2010, 2990, 4005, 6000])
    det_kept = np.array([True, False, True, True, True])
    match, ref_status, det_status = match_outcomes(ref, ref_scored, det, det_kept, 54)

    assert list(match) == [0, 1, 2, 3, -1]
    assert list(ref_status) == [MATCHED, DROPPED, MATCHED, "", NOT_DETECTED]
    assert list(det_status) == [SCORED, DROPPED, SCORED, IGNORED, EXTRA]


def test_xqrs_finds_the_beats_of_a_clean_synthetic_record():
    rec = synthetic_record(seconds=40)
    detected = detect_peaks(rec.signal, rec.fs)
    match = match_peaks(rec.beat_samples, detected, tolerance_samples(rec.fs))
    # XQRS learns for its first seconds; afterwards nearly every beat should be found
    # (it can miss some of the wide synthetic V beats).
    late = rec.beat_samples > 10 * rec.fs
    assert (match[late] >= 0).mean() > 0.9
    assert np.all(np.diff(detected) > 0)
