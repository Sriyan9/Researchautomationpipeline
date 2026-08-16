"""Pre-specified baseline training and raw prediction persistence."""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .canonical import sha256_file, write_json
from .events import record_event
from .planning import MANDATORY_MODELS, require_plan_approval


def _metric_values(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def _build_model(name: str, seed: int, pca_components: int) -> Any:
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    if name == "logistic":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        solver="lbfgs",
                        max_iter=1000,
                        random_state=seed,
                    ),
                ),
            ]
        )
    if name == "pca_logistic":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("pca", PCA(n_components=pca_components, svd_solver="full")),
                (
                    "classifier",
                    LogisticRegression(
                        solver="lbfgs",
                        max_iter=1000,
                        random_state=seed,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unknown or unavailable model: {name}")


def run_baselines(run_dir: str | Path) -> dict[str, Any]:
    """Run all frozen-plan baselines and persist raw test-set predictions."""
    root = Path(run_dir)
    plan, approval = require_plan_approval(root)
    if approval["scope"] != "DEMONSTRATION_ONLY_NON_PUBLISHABLE":
        raise ValueError("This runner only supports the explicitly approved demo scope")
    if not MANDATORY_MODELS.issubset(set(plan["models"])):
        raise ValueError("Frozen plan does not include all mandatory baselines")

    frame = pd.read_csv(root / "data" / "dataset.csv")
    splits = pd.read_csv(root / "data" / "splits.csv")
    merged = frame.merge(
        splits[["patient_id", "split"]], on="patient_id", how="left", validate="many_to_one"
    )
    if merged["split"].isna().any():
        raise ValueError("Some samples lack split assignments")
    feature_columns = [column for column in frame.columns if column.startswith("gene_")]
    train = merged[merged["split"] == "train"].sort_values("sample_id")
    test = merged[merged["split"] == "test"].sort_values("sample_id")
    seed = int(plan["random_seeds"][0])
    pca_components = int(plan["preprocessing"]["pca_components"])

    summary: dict[str, Any] = {
        "schema_version": "1.0",
        "plan_sha256": approval["subject_sha256"],
        "dataset_sha256": sha256_file(root / "data" / "dataset.csv"),
        "models": {},
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    for model_name in plan["models"]:
        model = _build_model(model_name, seed, pca_components)
        model.fit(train[feature_columns], train["label"])
        predicted = model.predict(test[feature_columns])
        probabilities = model.predict_proba(test[feature_columns])
        classes = [str(value) for value in model.classes_]
        prediction_frame = test[["sample_id", "patient_id", "label"]].copy()
        prediction_frame = prediction_frame.rename(columns={"label": "true_label"})
        prediction_frame["predicted_label"] = predicted
        prediction_frame["model"] = model_name
        prediction_frame["seed"] = seed
        prediction_frame["split"] = "test"
        for class_index, class_name in enumerate(classes):
            prediction_frame[f"probability_{class_name}"] = probabilities[:, class_index]
        prediction_frame = prediction_frame.sort_values("sample_id")

        model_dir = root / "experiments" / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        predictions_path = model_dir / "predictions.csv"
        prediction_frame.to_csv(
            predictions_path, index=False, lineterminator="\n", float_format="%.10f"
        )
        metrics = {
            "schema_version": "1.0",
            "model": model_name,
            "seed": seed,
            "metrics": _metric_values(test["label"], predicted),
            "test_samples": len(test),
            "predictions_sha256": sha256_file(predictions_path),
            "classes": classes,
            "hyperparameters": model.get_params(deep=True),
            "warnings": [],
        }
        # Convert non-JSON-safe estimator objects in deep parameters to stable text.
        metrics["hyperparameters"] = {
            key: value if isinstance(value, (str, int, float, bool, type(None))) else str(value)
            for key, value in metrics["hyperparameters"].items()
        }
        write_json(model_dir / "metrics.json", metrics)
        fit_scope = {
            "schema_version": "1.0",
            "model": model_name,
            "fit_patient_ids": sorted(train["patient_id"].astype(str).tolist()),
            "fit_sample_ids": sorted(train["sample_id"].astype(str).tolist()),
            "preprocessing_fit_after_split": True,
        }
        write_json(model_dir / "fit_scope.json", fit_scope)
        summary["models"][model_name] = metrics
        record_event(root, "experiment", "completed", model=model_name, seed=seed)
    write_json(root / "experiments" / "summary.json", summary)
    return summary
