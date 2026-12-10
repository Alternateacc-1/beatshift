"""R-peak detection with XQRS, and one-to-one matching of detections to reference beats.

Used for the detected-peak rows of the final evaluation (pre-registration, Deviations,
point 3). XQRS filters the whole record forwards and backwards, so it is not causal.
"""

import numpy as np
from wfdb.processing import compare_annotations, xqrs_detect

# Pre-registered: a detection matches a reference beat at most 150 ms away.
MATCH_TOLERANCE_MS = 150

# Status of a scored reference beat, and of a detection.
MATCHED = "matched"
NOT_DETECTED = "not_detected"
DROPPED = "dropped"  # its detection was removed by the edge rule or the scale rule
SCORED = "scored"
EXTRA = "extra"
IGNORED = "ignored"  # matched to a Q beat or to a beat outside the scored set


def detect_peaks(signal: np.ndarray, fs: int) -> np.ndarray:
    """XQRS R-peak positions (in samples) over the whole record, with default settings."""
    peaks = xqrs_detect(sig=signal, fs=fs, verbose=False)
    return np.unique(np.asarray(peaks, dtype=np.int64))


def tolerance_samples(fs: int) -> int:
    """The matching tolerance in samples (54 at 360 Hz)."""
    return round(MATCH_TOLERANCE_MS * fs / 1000)


def match_peaks(reference: np.ndarray, detected: np.ndarray, tolerance: int) -> np.ndarray:
    """Index of the detection matched to each reference beat, or -1 if none.

    One-to-one, using wfdb's compare_annotations. A pair matches when the two positions
    are at most `tolerance` samples apart; compare_annotations only matches strictly inside
    its window, so it is given tolerance + 1.
    """
    if len(reference) == 0 or len(detected) == 0:
        return np.full(len(reference), -1, dtype=np.int64)
    comparator = compare_annotations(np.asarray(reference), np.asarray(detected), tolerance + 1)
    return comparator.matching_sample_nums.astype(np.int64)


def match_outcomes(
    ref_samples: np.ndarray,
    ref_scored: np.ndarray,
    det_samples: np.ndarray,
    det_kept: np.ndarray,
    tolerance: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Match the detections of one record to all its reference beats.

    Returns, for each reference beat, the matched detection index (-1 if none) and its
    status (MATCHED, NOT_DETECTED or DROPPED for scored beats, "" for the others), and for
    each detection its status: SCORED, EXTRA or IGNORED if it was kept, DROPPED if not.
    """
    match = match_peaks(ref_samples, det_samples, tolerance)
    ref_status = np.full(len(ref_samples), "", dtype=object)
    has_match = match >= 0
    match_kept = np.zeros(len(ref_samples), dtype=bool)
    match_kept[has_match] = det_kept[match[has_match]]
    ref_status[ref_scored & ~has_match] = NOT_DETECTED
    ref_status[ref_scored & has_match & ~match_kept] = DROPPED
    ref_status[ref_scored & has_match & match_kept] = MATCHED

    det_status = np.where(det_kept, EXTRA, DROPPED).astype(object)
    matched_dets = match[has_match]
    matched_scored = ref_scored[has_match]
    kept_dets = det_kept[matched_dets]
    det_status[matched_dets[kept_dets & matched_scored]] = SCORED
    det_status[matched_dets[kept_dets & ~matched_scored]] = IGNORED
    return match, ref_status, det_status
