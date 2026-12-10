import hashlib

import pytest

from ecg.data import download
from ecg.data.download import files_to_fetch, parse_checksums, sha256_of, update_manifest


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_parse_checksums_handles_binary_marker_and_blank_lines():
    text = "ABC123  100.hea\n\ndef456 *100.dat\n"
    assert parse_checksums(text) == {"100.hea": "abc123", "100.dat": "def456"}


def test_sha256_of_matches_hashlib(tmp_path):
    path = tmp_path / "f.bin"
    path.write_bytes(b"heartbeat" * 1000)
    assert sha256_of(path) == digest(b"heartbeat" * 1000)


def test_files_to_fetch_lists_record_files_and_extras():
    sums = {name: "x" for name in ["100.hea", "100.dat", "100.atr", "notes.txt"]}
    assert files_to_fetch(sums, ["100"], ["notes.txt"]) == [
        "100.hea",
        "100.dat",
        "100.atr",
        "notes.txt",
    ]


def test_files_to_fetch_raises_for_unlisted_file():
    with pytest.raises(ValueError):
        files_to_fetch({"100.hea": "x"}, ["100"], [])


@pytest.fixture
def fake_physionet(monkeypatch):
    """Serve one fake record and count how often each file is downloaded."""
    served = {"100.hea": b"header", "100.dat": b"signal", "100.atr": b"labels"}
    published = {name: digest(data) for name, data in served.items()}
    downloads = []

    def fake_fetch_text(url):
        if url.endswith("SHA256SUMS.txt"):
            return "".join(f"{h}  {n}\n" for n, h in published.items())
        if url.endswith("RECORDS"):
            return "100\n"
        raise AssertionError(url)

    def fake_download_file(url, dest):
        name = url.rsplit("/", 1)[1]
        downloads.append(name)
        dest.write_bytes(served[name])

    monkeypatch.setattr(download, "_fetch_text", fake_fetch_text)
    monkeypatch.setattr(download, "_download_file", fake_download_file)
    return served, published, downloads


def test_download_database_verifies_every_file(tmp_path, fake_physionet):
    _, published, downloads = fake_physionet
    verified = download.download_database("mitdb", tmp_path)
    assert verified == {f"mitdb/{n}": h for n, h in published.items()}
    assert sorted(downloads) == sorted(published)


def test_download_database_skips_files_that_already_match(tmp_path, fake_physionet):
    _, _, downloads = fake_physionet
    download.download_database("mitdb", tmp_path)
    downloads.clear()
    download.download_database("mitdb", tmp_path)
    assert downloads == []


def test_download_database_raises_on_checksum_mismatch(tmp_path, fake_physionet):
    served, _, _ = fake_physionet
    served["100.dat"] = b"tampered"
    with pytest.raises(RuntimeError, match="100.dat"):
        download.download_database("mitdb", tmp_path)


def test_manifest_hash_is_the_hash_of_the_file_on_disk(tmp_path):
    path = tmp_path / "manifest.json"
    reported = update_manifest({"mitdb/100.hea": "aa"}, path)
    assert reported == sha256_of(path)[:12]


def test_update_manifest_merges_and_hash_tracks_content(tmp_path):
    path = tmp_path / "manifest.json"
    first = update_manifest({"mitdb/100.hea": "aa"}, path)
    second = update_manifest({"incartdb/I01.hea": "bb"}, path)
    assert first != second
    assert '"mitdb/100.hea": "aa"' in path.read_text(encoding="utf-8")
    assert update_manifest({}, path) == second
