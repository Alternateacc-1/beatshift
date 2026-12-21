import hashlib
import json

import pytest

import ecg.stage2.download as download
from ecg.stage2.download import stage2_files, stage2_manifest_entries, write_stage2_manifest


def test_only_the_noise_records_of_nstdb_are_fetched():
    files = stage2_files("nstdb", ["118e24", "bw", "em", "ma"])
    assert files == ["bw.hea", "bw.dat", "em.hea", "em.dat", "ma.hea", "ma.dat"]


def test_svdb_records_come_with_their_annotations():
    assert stage2_files("svdb", ["800"]) == ["800.hea", "800.dat", "800.atr"]


def test_an_unknown_database_stops():
    with pytest.raises(ValueError):
        stage2_files("mitdb", ["100"])


def test_the_stage2_manifest_never_touches_the_v1_manifest(tmp_path):
    (tmp_path / "manifest.json").write_text("{}\n", encoding="utf-8")
    first = write_stage2_manifest({"svdb/800.hea": "aa"}, tmp_path)
    second = write_stage2_manifest({"nstdb/em.hea": "bb"}, tmp_path)
    saved = json.loads((tmp_path / "manifest_stage2.json").read_text(encoding="utf-8"))
    assert saved == {"nstdb/em.hea": "bb", "svdb/800.hea": "aa"}
    assert first != second
    data = (tmp_path / "manifest_stage2.json").read_bytes()
    assert second == hashlib.sha256(data).hexdigest()[:12]
    assert (tmp_path / "manifest.json").read_text(encoding="utf-8") == "{}\n"


def test_a_changed_file_is_refused(tmp_path):
    (tmp_path / "raw" / "svdb").mkdir(parents=True)
    path = tmp_path / "raw" / "svdb" / "800.hea"
    path.write_bytes(b"header")
    write_stage2_manifest({"svdb/800.hea": download.sha256_of(path)}, tmp_path)
    assert list(stage2_manifest_entries(tmp_path, "svdb")) == ["svdb/800.hea"]
    path.write_bytes(b"changed")
    with pytest.raises(RuntimeError):
        stage2_manifest_entries(tmp_path, "svdb")
    with pytest.raises(ValueError):
        stage2_manifest_entries(tmp_path, "nstdb")
