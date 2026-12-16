#!/usr/bin/env python3
"""Create deterministic patient-level K-fold tumor splits."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path


def validate_patient_partitions(partitions: dict[str, list[str]]) -> None:
    """Fail when any patient occurs in more than one train/validation/test partition."""

    seen: dict[str, str] = {}
    for partition, patients in partitions.items():
        for patient in patients:
            previous = seen.get(patient)
            if previous is not None and previous != partition:
                raise ValueError(f"Patient leakage: {patient!r} appears in {previous} and {partition}")
            seen[patient] = partition


def _read_patient_folds(manifest_path: Path) -> dict[str, int]:
    patients: dict[str, list[int]] = defaultdict(list)
    with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"patient_id", "include", "tumor_label_path", "fold"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Manifest missing columns: {sorted(missing)}")
        for row_number, row in enumerate(reader, start=2):
            if row["include"].strip().lower() not in {"1", "true", "yes", "y"}:
                continue
            if not row["tumor_label_path"].strip():
                continue
            patient = row["patient_id"].strip()
            if not patient:
                raise ValueError(f"Manifest row {row_number}: patient_id is empty")
            value = row["fold"].strip()
            if value:
                try:
                    patients[patient].append(int(value))
                except ValueError as error:
                    raise ValueError(f"Manifest row {row_number}: invalid fold {value!r}") from error
            else:
                patients.setdefault(patient, [])
    result: dict[str, int] = {}
    for patient, values in patients.items():
        distinct = set(values)
        if len(distinct) > 1:
            raise ValueError(
                f"Patient timepoints are split across folds for {patient!r}: {sorted(distinct)}"
            )
        result[patient] = values[0] if values else 0
    return result


def make_splits(
    manifest_path: Path,
    output_root: Path,
    folds: int = 5,
    validation_fraction: float = 0.2,
    seed: int = 42,
) -> dict[str, object]:
    if folds < 2:
        raise ValueError("folds must be at least 2")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    patient_folds = _read_patient_folds(manifest_path)
    if not patient_folds:
        raise ValueError("No included patients with tumor masks were found")

    rng = random.Random(seed)
    assigned: dict[int, list[str]] = {fold: [] for fold in range(1, folds + 1)}
    unassigned: list[str] = []
    for patient, fold in sorted(patient_folds.items()):
        if fold == 0:
            unassigned.append(patient)
        elif 1 <= fold <= folds:
            assigned[fold].append(patient)
        else:
            raise ValueError(f"Patient {patient!r} has fold {fold}, outside 1..{folds}")
    rng.shuffle(unassigned)
    for patient in unassigned:
        target = min(assigned, key=lambda fold: (len(assigned[fold]), fold))
        assigned[target].append(patient)

    output_root.mkdir(parents=True, exist_ok=True)
    all_fold_records: dict[str, object] = {}
    for test_fold in range(1, folds + 1):
        test_patients = sorted(assigned[test_fold])
        development = sorted(patient for fold, patients in assigned.items() if fold != test_fold for patient in patients)
        rng = random.Random(seed + test_fold)
        rng.shuffle(development)
        validation_count = max(1, round(len(development) * validation_fraction))
        if validation_count >= len(development):
            validation_count = max(0, len(development) - 1)
        partitions = {
            "train": sorted(development[validation_count:]),
            "validation": sorted(development[:validation_count]),
            "test": test_patients,
        }
        validate_patient_partitions(partitions)
        fold_dir = output_root / f"fold{test_fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        for partition, patients in partitions.items():
            (fold_dir / f"{partition}.txt").write_text(
                "".join(f"{patient}\n" for patient in patients),
                encoding="utf-8",
            )
        (fold_dir / "fit.txt").write_text(
            "".join(f"{patient}\n" for patient in partitions["train"] + partitions["validation"]),
            encoding="utf-8",
        )
        record = {"counts": {name: len(values) for name, values in partitions.items()}}
        (fold_dir / "manifest.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        all_fold_records[f"fold{test_fold}"] = record
    return {
        "schema": "impactseg-tumor-patient-splits/v1",
        "folds": folds,
        "validation_fraction": validation_fraction,
        "patient_count": len(patient_folds),
        "records": all_fold_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = make_splits(args.manifest, args.output_root, args.folds, args.validation_fraction, args.seed)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
