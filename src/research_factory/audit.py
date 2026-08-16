"""Independent artifact auditor.

This module intentionally does not import ``research_factory.experiments`` or any
training registry. It treats predictions as untrusted external artifacts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .canonical import read_json, sha256_file, write_json
from .events import record_event
from .planning import MANDATORY_MODELS, require_plan_approval


def _metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def audit_run(run_dir: str | Path) -> dict[str, Any]:
    """Recompute results and fail closed on integrity or leakage findings."""
    root = Path(run_dir)
    plan, approval = require_plan_approval(root)
    manifest = read_json(root / "data" / "dataset_manifest.json")
    frame = pd.read_csv(root / "data" / "dataset.csv")
    splits = pd.read_csv(root / "data" / "splits.csv")
    checks: list[dict[str, Any]] = []

    def check(check_id: str, passed: bool, severity: str, detail: str) -> None:
        checks.append(
            {"check_id": check_id, "passed": bool(passed), "severity": severity, "detail": detail}
        )

    check(
        "dataset_checksum",
        sha256_file(root / "data" / "dataset.csv") == manifest["file"]["sha256"],
        "error",
        "Dataset bytes must match the frozen manifest.",
    )
    patient_split_counts = splits.groupby("patient_id")["split"].nunique()
    check(
        "patient_split_isolation",
        bool((patient_split_counts == 1).all()),
        "error",
        "Every patient must occur in exactly one split.",
    )
    check(
        "split_values",
        set(splits["split"]) == {"train", "test"},
        "error",
        "Only train and test split values are accepted.",
    )
    dataset_patients = set(frame["patient_id"].astype(str))
    split_patients = set(splits["patient_id"].astype(str))
    check(
        "split_patient_coverage",
        split_patients == dataset_patients and not splits["patient_id"].duplicated().any(),
        "error",
        "Split assignments must cover every dataset patient exactly once.",
    )
    test_patients = set(splits.loc[splits["split"] == "test", "patient_id"].astype(str))
    train_patients = set(splits.loc[splits["split"] == "train", "patient_id"].astype(str))
    check(
        "no_train_test_patient_overlap",
        train_patients.isdisjoint(test_patients),
        "error",
        "Train and test patient sets must be disjoint.",
    )
    check(
        "mandatory_models_present",
        MANDATORY_MODELS.issubset(set(plan["models"])),
        "error",
        "All mandatory baselines must be present in the frozen plan.",
    )

    recomputed: dict[str, Any] = {}
    for model_name in plan["models"]:
        model_dir = root / "experiments" / model_name
        prediction_path = model_dir / "predictions.csv"
        stored = read_json(model_dir / "metrics.json")
        fit_scope = read_json(model_dir / "fit_scope.json")
        predictions = pd.read_csv(prediction_path).sort_values("sample_id")
        actual = _metrics(predictions["true_label"], predictions["predicted_label"])
        expected_test = frame[frame["patient_id"].astype(str).isin(test_patients)][
            ["sample_id", "patient_id", "label"]
        ].copy()
        expected_test["sample_id"] = expected_test["sample_id"].astype(str)
        expected_test["patient_id"] = expected_test["patient_id"].astype(str)
        observed = predictions[["sample_id", "patient_id", "true_label"]].copy()
        observed["sample_id"] = observed["sample_id"].astype(str)
        observed["patient_id"] = observed["patient_id"].astype(str)
        aligned = expected_test.merge(
            observed,
            on=["sample_id", "patient_id"],
            how="outer",
            indicator=True,
            validate="one_to_one",
        )
        labels_aligned = bool(
            (aligned["_merge"] == "both").all()
            and (aligned["label"].astype(str) == aligned["true_label"].astype(str)).all()
        )
        recomputed[model_name] = {
            "metrics": actual,
            "predictions_sha256": sha256_file(prediction_path),
        }
        check(
            f"{model_name}.prediction_hash",
            stored["predictions_sha256"] == sha256_file(prediction_path),
            "error",
            "Stored prediction hash must match prediction bytes.",
        )
        check(
            f"{model_name}.metric_recomputation",
            all(abs(actual[key] - float(stored["metrics"][key])) <= 1e-12 for key in actual),
            "error",
            "All metrics must recompute from raw predictions.",
        )
        check(
            f"{model_name}.test_coverage",
            set(predictions["patient_id"].astype(str)) == test_patients
            and not predictions["sample_id"].duplicated().any(),
            "error",
            "Predictions must cover exactly the test patients.",
        )
        check(
            f"{model_name}.label_alignment",
            labels_aligned,
            "error",
            "Prediction sample/patient keys and true labels must match the dataset test rows.",
        )
        classes = {str(value) for value in stored["classes"]}
        probability_columns = [f"probability_{value}" for value in stored["classes"]]
        probabilities_valid = bool(
            set(predictions["predicted_label"].astype(str)).issubset(classes)
            and all(column in predictions for column in probability_columns)
            and np.isfinite(predictions[probability_columns].to_numpy()).all()
            and (predictions[probability_columns].to_numpy() >= 0).all()
            and (predictions[probability_columns].to_numpy() <= 1).all()
            and np.allclose(predictions[probability_columns].sum(axis=1), 1.0, atol=1e-6)
        )
        check(
            f"{model_name}.probability_integrity",
            probabilities_valid,
            "error",
            "Predicted classes and class probabilities must be complete and internally consistent.",
        )
        check(
            f"{model_name}.fit_scope",
            set(map(str, fit_scope["fit_patient_ids"])) == train_patients
            and set(map(str, fit_scope["fit_patient_ids"])).isdisjoint(test_patients)
            and fit_scope["preprocessing_fit_after_split"] is True,
            "error",
            "Fit scope must equal the training patients and exclude test patients.",
        )
        check(
            f"{model_name}.not_suspiciously_perfect",
            actual["balanced_accuracy"] < 0.999999,
            "warning",
            "Perfect classification requires manual investigation.",
        )

    # Independent shuffled-label negative control using a separately constructed model.
    # A malformed split records a blocking failure instead of preventing the audit
    # report from being written.
    control_score: float | None = None
    if not splits["patient_id"].duplicated().any():
        merged = frame.merge(
            splits[["patient_id", "split"]], on="patient_id", validate="many_to_one"
        )
        features = [column for column in frame if column.startswith("gene_")]
        train = merged[merged["split"] == "train"].sort_values("sample_id")
        test = merged[merged["split"] == "test"].sort_values("sample_id")
        rng = np.random.RandomState(991)
        shuffled = train["label"].to_numpy(copy=True)
        rng.shuffle(shuffled)
        control_model = Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(solver="lbfgs", max_iter=1000, random_state=991),
                ),
            ]
        )
        control_model.fit(train[features], shuffled)
        control_score = float(
            balanced_accuracy_score(test["label"], control_model.predict(test[features]))
        )
    check(
        "shuffled_label_control",
        control_score is not None and control_score <= 0.55,
        "error",
        (
            f"Shuffled-label balanced accuracy was {control_score:.6f}; expected near chance."
            if control_score is not None
            else "Shuffled-label control could not run because the split was malformed."
        ),
    )

    hard_failures = [item for item in checks if not item["passed"] and item["severity"] == "error"]
    report = {
        "schema_version": "1.0",
        "plan_sha256": approval["subject_sha256"],
        "dataset_manifest_sha256": sha256_file(root / "data" / "dataset_manifest.json"),
        "checks": checks,
        "negative_controls": {
            "shuffled_label_balanced_accuracy": control_score,
            "threshold": 0.55,
        },
        "recomputed_metrics": recomputed,
        "overall_status": "passed" if not hard_failures else "failed",
        "hard_failure_count": len(hard_failures),
        "notes": [
            "Failure to beat a baseline is a valid negative result, not an integrity failure.",
            "A passing audit supports artifact integrity, not novelty or clinical utility.",
        ],
    }
    write_json(root / "audit" / "recomputed_metrics.json", recomputed)
    write_json(root / "audit" / "report.json", report)
    record_event(root, "audit", report["overall_status"], failures=len(hard_failures))
    if hard_failures:
        raise RuntimeError(f"Audit failed with {len(hard_failures)} high-severity finding(s)")
    return report
