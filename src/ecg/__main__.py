"""Command-line entry point: python -m ecg <stage>."""

import argparse
import json

import pandas as pd

from ecg.config import RESULTS_DIR, load_config, resolve_data_dir
from ecg.data.beats import assign_folds, class_counts, per_record_counts, record_beats
from ecg.data.download import VERSIONS, download_database, update_manifest
from ecg.data.records import read_record
from ecg.data.splits import DS1, DS2, parse_incart_patients, split_of, subject_of


def run_download(db: str) -> None:
    """Download and verify one PhysioNet database."""
    data_dir = resolve_data_dir(load_config())
    verified = download_database(db, data_dir / "raw")
    manifest_hash = update_manifest(verified, data_dir / "manifest.json")
    print(f"{db}: {len(verified)} files verified, manifest hash {manifest_hash}")


def run_build_beats() -> None:
    """Build the beat table, the DS1 folds and the class-count tables."""
    config = load_config()
    data_dir = resolve_data_dir(config)
    raw_dir = data_dir / "raw"
    fs = config.signal.fs

    frames = [
        record_beats(read_record("mitdb", r, raw_dir, fs), subject_of(r), split_of(r))
        for r in DS1 + DS2
    ]
    patients_file = raw_dir / "incartdb" / "files-patients-diagnoses.txt"
    incart_patients = parse_incart_patients(patients_file.read_text(encoding="utf-8"))
    for record_id, patient in sorted(incart_patients.items()):
        rec = read_record("incartdb", record_id, raw_dir, fs)
        frames.append(record_beats(rec, patient, "INCART"))
    table = pd.concat(frames, ignore_index=True)
    table, folds = assign_folds(table, config.cv.n_folds, config.cv.fold_seed)

    processed = data_dir / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    table.to_parquet(processed / "beats.parquet", index=False)

    counts = class_counts(table)
    RESULTS_DIR.mkdir(exist_ok=True)
    folds_text = json.dumps(folds, indent=1) + "\n"
    (RESULTS_DIR / "folds.json").write_text(folds_text, encoding="utf-8", newline="\n")
    counts.to_csv(RESULTS_DIR / "class_counts.csv", lineterminator="\n")
    per_record_counts(table).to_csv(RESULTS_DIR / "class_counts_by_record.csv", lineterminator="\n")
    print(counts)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m ecg")
    stages = parser.add_subparsers(dest="stage", required=True)
    download = stages.add_parser("download", help="download and verify a PhysioNet database")
    download.add_argument("db", choices=sorted(VERSIONS))
    stages.add_parser("build-beats", help="build the beat table, folds and class counts")
    args = parser.parse_args(argv)

    if args.stage == "download":
        run_download(args.db)
    elif args.stage == "build-beats":
        run_build_beats()


if __name__ == "__main__":
    main()
