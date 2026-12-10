import re

import numpy as np
import pytest
import wfdb

from ecg.data.records import read_record
from ecg.data.splits import parse_incart_patients

pytestmark = pytest.mark.data


@pytest.fixture(scope="module")
def patient_map(incart_dir):
    text = (incart_dir / "files-patients-diagnoses.txt").read_text(encoding="utf-8")
    return parse_incart_patients(text)


def test_patient_map_has_75_records_from_32_patients(patient_map):
    assert sorted(patient_map) == [f"I{i:02d}" for i in range(1, 76)]
    assert len(set(patient_map.values())) == 32


def test_patient_map_agrees_with_record_headers(incart_dir, patient_map):
    # Each header also carries a "# patient N" comment, written independently of the list file.
    for record_id, patient in patient_map.items():
        header = (incart_dir / f"{record_id}.hea").read_text(encoding="utf-8")
        number = int(re.search(r"#\s*patient\s+(\d+)", header).group(1))
        assert patient == f"P{number:02d}", record_id


def test_incart_records_keep_their_patient_in_the_beat_table(beats, patient_map):
    incart = beats[beats["split"] == "INCART"]
    assert incart.groupby("record")["subject"].nunique().max() == 1
    assert incart.groupby("record")["subject"].first().to_dict() == patient_map
    assert incart["subject"].nunique() == 32
    assert (incart["fold"] == -1).all()


def test_incart_lead_ii_is_read_by_name(incart_dir):
    full = wfdb.read_record(incart_dir / "I01", layout="uniform").to_legacy_record()
    lead_ii = full.sig_name.index("II")
    assert lead_ii != 0
    # Read at the native 257 Hz so the signal can be compared sample for sample.
    rec = read_record("incartdb", "I01", incart_dir.parent, target_fs=257)
    np.testing.assert_array_equal(rec.signal, full.p_signal[:, lead_ii])


def test_incart_beats_lie_inside_the_resampled_signal(beats):
    incart = beats[beats["split"] == "INCART"]
    # 462,600 samples at 257 Hz is exactly 648,000 samples at 360 Hz.
    assert incart["sample"].min() >= 0
    assert incart["sample"].max() < 648_000


def test_incart_has_no_unmapped_beat_symbols(beats):
    incart = beats[beats["split"] == "INCART"]
    assert set(incart["symbol"]) <= set("NVRAFjnSQB")
