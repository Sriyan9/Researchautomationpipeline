from __future__ import annotations

import copy
from pathlib import Path

import pandas as pd
import pytest
import yaml

from research_factory.data import (
    DataValidationError,
    create_patient_split,
    create_synthetic_dataset,
    validate_dataset,
    write_dataset_manifest,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def plan() -> dict:
    return yaml.safe_load((PROJECT_ROOT / "config" / "demo" / "plan.yaml").read_text())


@pytest.fixture
def valid_run(tmp_path: Path) -> Path:
    dataset = create_synthetic_dataset(tmp_path)
    write_dataset_manifest(dataset, tmp_path)
    validate_dataset(tmp_path)
    return tmp_path


def test_synthetic_data_is_deterministic_and_manifested(tmp_path) -> None:
    run_a = tmp_path / "a"
    run_b = tmp_path / "b"
    data_a = create_synthetic_dataset(run_a)
    data_b = create_synthetic_dataset(run_b)
    manifest_a = write_dataset_manifest(data_a, run_a)
    manifest_b = write_dataset_manifest(data_b, run_b)

    assert data_a.read_bytes() == data_b.read_bytes()
    assert manifest_a["file"]["sha256"] == manifest_b["file"]["sha256"]
    assert manifest_a["patients"] == manifest_a["samples"] == 180
    assert manifest_a["non_clinical"] is True


def test_checksum_tampering_is_a_blocking_validation_failure(valid_run) -> None:
    dataset = valid_run / "data" / "dataset.csv"
    dataset.write_bytes(dataset.read_bytes() + b"\n")

    with pytest.raises(DataValidationError, match="validation failed"):
        validate_dataset(valid_run)


def test_duplicate_patient_is_a_blocking_validation_failure(tmp_path) -> None:
    dataset = create_synthetic_dataset(tmp_path)
    write_dataset_manifest(dataset, tmp_path)
    frame = pd.read_csv(dataset)
    frame.loc[1, "patient_id"] = frame.loc[0, "patient_id"]
    frame.to_csv(dataset, index=False)
    # Rewriting the manifest proves this is an invariant failure, not merely a
    # checksum failure.
    write_dataset_manifest(dataset, tmp_path)

    with pytest.raises(DataValidationError, match="validation failed"):
        validate_dataset(tmp_path)


def test_patient_split_is_disjoint_complete_and_deterministic(valid_run, plan) -> None:
    split_path = create_patient_split(valid_run, copy.deepcopy(plan))
    first = split_path.read_bytes()
    assignments = pd.read_csv(split_path)

    assert set(assignments["split"]) == {"train", "test"}
    assert assignments["patient_id"].is_unique
    assert len(assignments) == 180
    assert not set(assignments.query("split == 'train'")["patient_id"]) & set(
        assignments.query("split == 'test'")["patient_id"]
    )

    create_patient_split(valid_run, copy.deepcopy(plan))
    assert split_path.read_bytes() == first
