"""Download the Stage 2 databases (NSTDB noise records, SVDB) into their own manifest.

The v1 downloader and data/manifest.json are frozen, so Stage 2 files are verified against
PhysioNet's SHA-256 sums the same way but recorded in data/manifest_stage2.json.
"""

import hashlib
import json
from pathlib import Path

from ecg.data.download import (
    PHYSIONET_URL,
    _download_file,
    _fetch_text,
    parse_checksums,
    sha256_of,
)

STAGE2_VERSIONS = {"nstdb": "1.0.0", "svdb": "1.0.0"}
MANIFEST_NAME = "manifest_stage2.json"
# Only the three noise records of NSTDB are used; its noisy ECG records are not.
NSTDB_NOISE = ["bw", "em", "ma"]


def stage2_files(db: str, records: list[str]) -> list[str]:
    """The files to fetch: noise records have no annotations, SVDB records do."""
    if db == "nstdb":
        return [f"{r}{ext}" for r in NSTDB_NOISE for ext in (".hea", ".dat")]
    if db == "svdb":
        return [f"{r}{ext}" for r in records for ext in (".hea", ".dat", ".atr")]
    raise ValueError(f"unknown Stage 2 database {db!r}")


def download_stage2(db: str, raw_dir: Path) -> dict[str, str]:
    """Download and verify one Stage 2 database; return {path: sha256}."""
    base = f"{PHYSIONET_URL}/{db}/{STAGE2_VERSIONS[db]}"
    sums = parse_checksums(_fetch_text(f"{base}/SHA256SUMS.txt"))
    records = _fetch_text(f"{base}/RECORDS").split()
    names = stage2_files(db, records)
    missing = [n for n in names if n not in sums]
    if missing:
        raise ValueError(f"files not listed in SHA256SUMS.txt: {missing}")
    out_dir = raw_dir / db
    out_dir.mkdir(parents=True, exist_ok=True)
    verified = {}
    for name in names:
        dest = out_dir / name
        if not dest.exists() or sha256_of(dest) != sums[name]:
            _download_file(f"{base}/{name}", dest)
        digest = sha256_of(dest)
        if digest != sums[name]:
            raise RuntimeError(f"checksum mismatch for {db}/{name}")
        verified[f"{db}/{name}"] = digest
    return verified


def write_stage2_manifest(verified: dict[str, str], data_dir: Path) -> str:
    """Merge verified hashes into the Stage 2 manifest and return its hash (first 12 hex)."""
    path = data_dir / MANIFEST_NAME
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    manifest.update(verified)
    data = (json.dumps(dict(sorted(manifest.items())), indent=1) + "\n").encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()[:12]


def stage2_manifest_entries(data_dir: Path, db: str) -> dict[str, str]:
    """The manifest entries of one database, checked against the files on disk."""
    path = data_dir / MANIFEST_NAME
    manifest = json.loads(path.read_text(encoding="utf-8"))
    entries = {k: v for k, v in manifest.items() if k.startswith(f"{db}/")}
    if not entries:
        raise ValueError(f"{db} is not in {MANIFEST_NAME}; run the download first")
    for name, digest in entries.items():
        if sha256_of(data_dir / "raw" / name) != digest:
            raise RuntimeError(f"{name} differs from {MANIFEST_NAME}")
    return entries
