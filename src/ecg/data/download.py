"""Download PhysioNet databases and verify every file against the published SHA-256 sums."""

import hashlib
import json
import urllib.request
from pathlib import Path

PHYSIONET_URL = "https://physionet.org/files"
VERSIONS = {"mitdb": "1.0.0", "incartdb": "1.0.0"}
RECORD_EXTENSIONS = (".hea", ".dat", ".atr")
EXTRA_FILES = {"mitdb": [], "incartdb": ["files-patients-diagnoses.txt"]}
USER_AGENT = "ecg-data-downloader"


def parse_checksums(text: str) -> dict[str, str]:
    """Parse a SHA256SUMS.txt file into {file name: hex digest}."""
    sums = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        # sha256sum marks files hashed in binary mode with a leading '*'.
        sums[name.strip().lstrip("*")] = digest.lower()
    return sums


def sha256_of(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def files_to_fetch(sums: dict[str, str], records: list[str], extra: list[str]) -> list[str]:
    """List the record files plus extras, failing if any is missing from the checksum list."""
    names = [f"{r}{ext}" for r in records for ext in RECORD_EXTENSIONS] + list(extra)
    missing = [n for n in names if n not in sums]
    if missing:
        raise ValueError(f"files not listed in SHA256SUMS.txt: {missing}")
    return names


def _fetch_text(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read().decode("utf-8")


def _download_file(url: str, dest: Path) -> None:
    # Write to a temporary name first, so an interrupted download never looks complete.
    partial = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, open(partial, "wb") as f:
            while chunk := response.read(1 << 20):
                f.write(chunk)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    partial.replace(dest)


def download_database(db: str, raw_dir: Path) -> dict[str, str]:
    """Download the record files of `db` into raw_dir/db, verify them, and return {path: sha256}."""
    base = f"{PHYSIONET_URL}/{db}/{VERSIONS[db]}"
    sums = parse_checksums(_fetch_text(f"{base}/SHA256SUMS.txt"))
    records = _fetch_text(f"{base}/RECORDS").split()
    out_dir = raw_dir / db
    out_dir.mkdir(parents=True, exist_ok=True)

    verified = {}
    for name in files_to_fetch(sums, records, EXTRA_FILES[db]):
        dest = out_dir / name
        if not dest.exists() or sha256_of(dest) != sums[name]:
            _download_file(f"{base}/{name}", dest)
        digest = sha256_of(dest)
        if digest != sums[name]:
            raise RuntimeError(f"checksum mismatch for {db}/{name}")
        verified[f"{db}/{name}"] = digest
    return verified


def update_manifest(verified: dict[str, str], manifest_path: Path) -> str:
    """Merge verified hashes into the manifest file and return the manifest's own hash."""
    manifest = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update(verified)
    data = (json.dumps(dict(sorted(manifest.items())), indent=1) + "\n").encode("utf-8")
    manifest_path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()[:12]
