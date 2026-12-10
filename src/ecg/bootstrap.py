"""Record-level (or patient-level) bootstrap for scores computed from confusion matrices.

Beats from the same record are not independent, so the bootstrap resamples whole records
(MIT-BIH) or patients (INCART) with replacement. Each record contributes its own confusion
matrix; a resample is the sum of the drawn records' matrices, weighted by how many times
each was drawn. The paired version applies the same draws to two models scored on the
same beats, so the difference keeps the pairing.
"""

import numpy as np

from ecg.metrics import confusion_matrix


def group_confusions(y_true, y_pred, groups) -> tuple[np.ndarray, np.ndarray]:
    """One 4x4 confusion matrix per group; returns the group names and a (G, 4, 4) array."""
    groups = np.asarray(groups)
    names = np.unique(groups)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    matrices = np.stack([confusion_matrix(y_true[groups == g], y_pred[groups == g]) for g in names])
    return names, matrices


def resample_counts(n_groups: int, n_resamples: int, seed: int) -> np.ndarray:
    """How many times each group is drawn in each resample of n_groups draws with replacement."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_groups, np.full(n_groups, 1.0 / n_groups), size=n_resamples)


def bootstrap_scores(matrices: np.ndarray, counts: np.ndarray, metric) -> np.ndarray:
    """The metric of every resample; metric takes one 4x4 confusion matrix."""
    resampled = np.einsum("rg,gij->rij", counts, matrices)
    return np.array([metric(cm) for cm in resampled])


def paired_differences(
    matrices_a: np.ndarray, matrices_b: np.ndarray, counts: np.ndarray, metric
) -> np.ndarray:
    """metric(A) - metric(B) for each resample, both models drawing the same groups."""
    return bootstrap_scores(matrices_a, counts, metric) - bootstrap_scores(
        matrices_b, counts, metric
    )


def difference_of_drops(
    a_first: np.ndarray,
    a_second: np.ndarray,
    b_first: np.ndarray,
    b_second: np.ndarray,
    first_counts: np.ndarray,
    second_counts: np.ndarray,
    metric,
) -> np.ndarray:
    """[metric(A, first) - metric(A, second)] - [metric(B, first) - metric(B, second)] per resample.

    This is H2's statistic: the drop from the first test set to the second for model A,
    minus the same drop for model B. A and B share the draws within each test set (paired);
    the two test sets are drawn independently, each with its own counts.
    """
    if len(first_counts) != len(second_counts):
        raise ValueError("both test sets need the same number of resamples")
    drop_a = bootstrap_scores(a_first, first_counts, metric) - bootstrap_scores(
        a_second, second_counts, metric
    )
    drop_b = bootstrap_scores(b_first, first_counts, metric) - bootstrap_scores(
        b_second, second_counts, metric
    )
    return drop_a - drop_b


def percentile_interval(values: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Percentile confidence interval, ignoring resamples where the metric is undefined."""
    values = values[np.isfinite(values)]
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)
