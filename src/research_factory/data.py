"""Synthetic demo data, manifests, validation, and patient-level splits."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from .canonical import sha256_file, write_json
from .events import DEMO_TIMESTAMP, record_event

LABELS = ("class_a", "class_b", "class_c")


class DataValidationError(ValueError):
    """Raised for malformed, restricted, or leakage-prone data."""


def create_synthetic_dataset(run_dir: str | Path) -> Path:
    """Generate a deterministic, moderately separable expression-like matrix."""
    rng = np.random.RandomState(2026)
    samples_per_class = 60
    n_features = 60
    rows: list[dict[str, Any]] = []
    for class_index, label in enumerate(LABELS):
        for within_class in range(samples_per_class):
            patient_number = class_index * samples_per_class + within_class
            latent = rng.normal(0.0, 1.0, size=6)
            noise = rng.normal(0.0, 1.25, size=n_features)
            features = noise
            features[:6] += latent
            start = class_index * 6
            features[start : start + 6] += 1.15
            row: dict[str, Any] = {
                "sample_id": f"S{patient_number:04d}",
                "patient_id": f"P{patient_number:04d}",
                "label": label,
            }
            row.update(
                {
                    f"gene_{index:03d}": round(float(value), 8)
                    for index, value in enumerate(features)
                }
            )
            rows.append(row)
    frame = pd.DataFrame(rows).sort_values("sample_id").reset_index(drop=True)
    target = Path(run_dir) / "data" / "dataset.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=False, lineterminator="\n", float_format="%.8f")
    record_event(run_dir, "data", "generated", samples=len(frame), features=n_features)
    return target


def write_dataset_manifest(dataset_path: str | Path, run_dir: str | Path) -> dict[str, Any]:
    frame = pd.read_csv(dataset_path)
    genes = [column for column in frame.columns if column.startswith("gene_")]
    manifest = {
        "schema_version": "1.0",
        "dataset_id": "synthetic-expression-v1",
        "source": {
            "kind": "generated_synthetic",
            "generator": "research_factory.data.create_synthetic_dataset",
            "retrieved_at": DEMO_TIMESTAMP,
            "access": "public_unrestricted_synthetic",
            "license": "CC0-like synthetic demo fixture",
        },
        "organism": "synthetic",
        "tissue": "not_applicable",
        "disease": "not_applicable",
        "measurement_technology": "simulated_continuous_expression",
        "processing": "deterministic seeded simulation",
        "file": {
            "relative_path": "data/dataset.csv",
            "sha256": sha256_file(dataset_path),
            "bytes": Path(dataset_path).stat().st_size,
        },
        "samples": len(frame),
        "patients": int(frame["patient_id"].nunique()),
        "features": len(genes),
        "labels": {
            str(key): int(value)
            for key, value in frame["label"].value_counts().sort_index().items()
        },
        "missing_labels": int(frame["label"].isna().sum()),
        "exclusions": [],
        "related_publications": [],
        "non_clinical": True,
    }
    write_json(Path(run_dir) / "data" / "dataset_manifest.json", manifest)
    return manifest


def validate_dataset(run_dir: str | Path) -> dict[str, Any]:
    root = Path(run_dir)
    dataset_path = root / "data" / "dataset.csv"
    manifest_path = root / "data" / "dataset_manifest.json"
    from .canonical import read_json

    manifest = read_json(manifest_path)
    frame = pd.read_csv(dataset_path)
    checks = {
        "checksum_matches_manifest": sha256_file(dataset_path) == manifest["file"]["sha256"],
        "sample_ids_unique": not frame["sample_id"].duplicated().any(),
        "patient_ids_unique": not frame["patient_id"].duplicated().any(),
        "labels_complete": not frame["label"].isna().any(),
        "three_expected_classes": set(frame["label"]) == set(LABELS),
        "gene_columns_present": len([c for c in frame.columns if c.startswith("gene_")]) > 0,
        "synthetic_unrestricted": manifest["source"]["access"] == "public_unrestricted_synthetic",
    }
    report = {
        "schema_version": "1.0",
        "checks": checks,
        "passed": all(checks.values()),
        "dataset_manifest_sha256": sha256_file(manifest_path),
    }
    write_json(root / "data" / "validation.json", report)
    if not report["passed"]:
        raise DataValidationError("Dataset validation failed")
    record_event(run_dir, "data", "validated")
    return report


def create_patient_split(run_dir: str | Path, plan: dict[str, Any]) -> Path:
    root = Path(run_dir)
    frame = pd.read_csv(root / "data" / "dataset.csv")
    patient_table = frame[["patient_id", "label"]].drop_duplicates()
    if patient_table["patient_id"].duplicated().any():
        raise DataValidationError("A patient maps to more than one label")
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=float(plan["split"]["test_fraction"]),
        random_state=int(plan["split"]["seed"]),
    )
    train_idx, test_idx = next(
        splitter.split(patient_table[["patient_id"]], patient_table["label"])
    )
    assignments = patient_table.copy()
    assignments["split"] = ""
    assignments.iloc[train_idx, assignments.columns.get_loc("split")] = "train"
    assignments.iloc[test_idx, assignments.columns.get_loc("split")] = "test"
    assignments = assignments.sort_values("patient_id").reset_index(drop=True)
    target = root / "data" / "splits.csv"
    assignments.to_csv(target, index=False, lineterminator="\n")
    record_event(run_dir, "data", "split", train=len(train_idx), test=len(test_idx))
    return target
