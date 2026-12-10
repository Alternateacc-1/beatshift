"""Inter-patient split of MIT-BIH (de Chazal et al. 2004) and record-grouped folds on DS1."""

import numpy as np

DS1 = (
    "101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
    "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230",
)  # fmt: skip
DS2 = (
    "100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
    "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234",
)  # fmt: skip
PACED = ("102", "104", "107", "217")

# Records 201 and 202 come from the same man, so the split is record-disjoint
# but not fully subject-disjoint.
SAME_SUBJECT = {"202": "201"}


def parse_incart_patients(text: str) -> dict[str, str]:
    """Map each INCART record to its patient, from files-patients-diagnoses.txt."""
    lines = [line.strip() for line in text.splitlines()]
    record_to_patient = {}
    for i, line in enumerate(lines):
        if not line.startswith("patient "):
            continue
        patient = f"P{int(line.split()[1]):02d}"
        # The line after "patient N" lists that patient's records; the next one is the diagnosis.
        records = lines[i + 1].split() if i + 1 < len(lines) else []
        if not records:
            raise ValueError(f"no records listed for {line!r}")
        for record_id in records:
            if record_id in record_to_patient:
                raise ValueError(f"record {record_id} is listed for more than one patient")
            record_to_patient[record_id] = patient
    return record_to_patient


def subject_of(record_id: str) -> str:
    """Return the MIT-BIH subject ID for a record."""
    return SAME_SUBJECT.get(record_id, record_id)


def split_of(record_id: str) -> str:
    """Return 'DS1' or 'DS2' for a MIT-BIH record; paced or unknown records raise."""
    if record_id in DS1:
        return "DS1"
    if record_id in DS2:
        return "DS2"
    raise ValueError(f"record {record_id} is not in DS1 or DS2")


def make_folds(
    s_counts: dict[str, int],
    v_counts: dict[str, int],
    n_folds: int = 5,
    n_tries: int = 5000,
    seed: int = 0,
) -> dict[str, int]:
    """Assign records to folds so every fold has S and V beats.

    Tries `n_tries` seeded shuffles, deals each one round-robin into folds, and
    keeps the assignment whose smallest per-fold S count is largest (then the
    smallest V count). S beats sit in a handful of records, so a plain random
    split can easily leave a fold with almost none.
    """
    records = sorted(s_counts)
    rng = np.random.default_rng(seed)
    best, best_score = None, None
    for _ in range(n_tries):
        order = rng.permutation(records)
        folds = {record: i % n_folds for i, record in enumerate(order)}
        s_per_fold = [sum(s_counts[r] for r in records if folds[r] == k) for k in range(n_folds)]
        v_per_fold = [sum(v_counts[r] for r in records if folds[r] == k) for k in range(n_folds)]
        if min(s_per_fold) == 0 or min(v_per_fold) == 0:
            continue
        score = (min(s_per_fold), min(v_per_fold))
        if best_score is None or score > best_score:
            best, best_score = folds, score
    if best is None:
        raise ValueError("no fold assignment found with S and V beats in every fold")
    return dict(sorted(best.items()))
