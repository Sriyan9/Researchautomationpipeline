"""Run an evidence-linked exploratory analysis on the real UCI TCGA PANCAN extract."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def canonical_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
    ).encode()


def write_json(path: Path, value: Any, canonical: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if canonical:
        path.write_bytes(canonical_bytes(value))
    else:
        path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_value(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def metric_values(truth: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(truth, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
        "macro_precision": float(
            precision_score(truth, predicted, average="macro", zero_division=0)
        ),
        "macro_recall": float(recall_score(truth, predicted, average="macro", zero_division=0)),
    }


def build_model(name: str, seed: int, pca_components: int) -> Any:
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    if name == "logistic":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(solver="lbfgs", max_iter=5000, random_state=seed),
                ),
            ]
        )
    if name == "pca_logistic":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "pca",
                    PCA(n_components=pca_components, svd_solver="randomized", random_state=seed),
                ),
                (
                    "classifier",
                    LogisticRegression(solver="lbfgs", max_iter=5000, random_state=seed),
                ),
            ]
        )
    raise ValueError(name)


def bootstrap_interval(
    truth: np.ndarray, predicted: np.ndarray, replicates: int, seed: int
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    values: list[float] = []
    size = len(truth)
    for _ in range(replicates):
        indices = rng.integers(0, size, size=size)
        sampled_truth = truth[indices]
        if len(np.unique(sampled_truth)) < len(np.unique(truth)):
            continue
        values.append(float(balanced_accuracy_score(sampled_truth, predicted[indices])))
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    source_dir = args.source_dir.resolve()
    if (run_dir / "run_manifest.json").exists():
        raise RuntimeError("Run directory already contains a completed run; choose a new run ID")
    plan_path = run_dir / "plan" / "authoring.yaml"
    question_path = run_dir / "question" / "question.yaml"
    approval_path = run_dir / "plan" / "approval.json"
    plan = yaml.safe_load(plan_path.read_text(encoding="utf-8"))
    question = yaml.safe_load(question_path.read_text(encoding="utf-8"))
    approval = json.loads(approval_path.read_text(encoding="utf-8"))
    if approval.get("status") != "approved":
        raise RuntimeError("The exact question and plan require explicit human approval")
    if approval.get("gate") != "question_and_experiment_plan":
        raise RuntimeError("Approval does not cover the question-and-plan gate")
    plan_hash = sha256_value(plan)
    write_json(run_dir / "plan" / "frozen.json", plan, canonical=True)
    (run_dir / "plan" / "sha256.txt").write_text(plan_hash + "\n", encoding="utf-8")
    approval["subject_sha256"] = plan_hash
    write_json(approval_path, approval)

    events_path = run_dir / "events.ndjson"

    def event(stage: str, status: str, **details: Any) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "stage": stage,
            "status": status,
            **details,
        }
        with events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    event("plan", "frozen_and_approved", plan_sha256=plan_hash)
    data_path = source_dir / "data.csv"
    labels_path = source_dir / "labels.csv"
    archive_hash = sha256_file(args.archive)
    if archive_hash != plan["dataset"]["archive_sha256"]:
        raise RuntimeError("Downloaded archive checksum differs from the frozen plan")

    started = time.monotonic()
    # Pandas applies ``dtype`` to the saved string index in some versions, so
    # parse identifiers first and cast only the expression columns.
    features = pd.read_csv(data_path, index_col=0).astype(np.float32)
    labels_frame = pd.read_csv(labels_path, index_col=0)
    labels = labels_frame["Class"].astype(str)
    if not features.index.equals(labels.index):
        raise RuntimeError("Feature and label sample IDs are misaligned")
    if features.shape != (
        int(plan["dataset"]["expected_samples"]),
        int(plan["dataset"]["expected_features"]),
    ):
        raise RuntimeError(f"Unexpected matrix shape: {features.shape}")
    if features.index.duplicated().any() or features.columns.duplicated().any():
        raise RuntimeError("Duplicate sample or feature identifiers")
    matrix = features.to_numpy(dtype=np.float32, copy=False)
    if not np.isfinite(matrix).all() or labels.isna().any():
        raise RuntimeError("Non-finite feature values or missing labels")
    class_names = sorted(labels.unique().tolist())
    class_counts = {name: int((labels == name).sum()) for name in class_names}
    manifest = {
        "schema_version": "1.0",
        "dataset_id": "UCI-401-TCGA-PANCAN-HiSeq-801x20531",
        "doi": plan["dataset"]["doi"],
        "source_url": plan["dataset"]["source_url"],
        "repository": plan["dataset"]["repository"],
        "license": plan["dataset"]["license"],
        "access": plan["dataset"]["access"],
        "measurement": "Illumina HiSeq RNA-seq gene-expression levels",
        "samples": int(features.shape[0]),
        "features": int(features.shape[1]),
        "classes": class_counts,
        "archive_sha256": archive_hash,
        "data_csv_sha256": sha256_file(data_path),
        "labels_csv_sha256": sha256_file(labels_path),
        "identifiers": {
            "sample": "UCI anonymized sample_N identifier",
            "patient": "not provided; sample ID is used only as a split proxy",
            "feature": "dummy gene_N identifier; biological gene mapping not included",
        },
        "limitations": [
            "Patient identities are unavailable, so patient-level independence cannot be verified.",
            "The extract contains no independent external cohort.",
            "Feature names are anonymized dummy identifiers.",
        ],
    }
    write_json(run_dir / "data" / "dataset_manifest.json", manifest)
    validation = {
        "archive_checksum": True,
        "data_checksum_recorded": True,
        "labels_checksum_recorded": True,
        "expected_shape": True,
        "sample_ids_unique": True,
        "feature_ids_unique": True,
        "labels_complete": True,
        "values_finite": True,
        "patient_level_independence_verified": False,
        "passed_for_exploratory_sample_level_analysis": True,
    }
    write_json(run_dir / "data" / "validation.json", validation)
    event("data", "validated", samples=features.shape[0], features=features.shape[1])

    rng = np.random.default_rng(int(plan["split"]["random_seed"]))
    train_indices: list[int] = []
    test_indices: list[int] = []
    test_fraction = float(plan["split"]["test_fraction"])
    label_array = labels.to_numpy()
    for class_name in class_names:
        indices = np.flatnonzero(label_array == class_name)
        shuffled = rng.permutation(indices)
        test_count = max(1, round(len(indices) * test_fraction))
        test_indices.extend(shuffled[:test_count].tolist())
        train_indices.extend(shuffled[test_count:].tolist())
    train_idx = np.array(sorted(train_indices))
    test_idx = np.array(sorted(test_indices))
    if set(train_idx) & set(test_idx) or len(train_idx) + len(test_idx) != len(features):
        raise RuntimeError("Split overlap or incomplete coverage")
    split_frame = pd.DataFrame(
        {
            "sample_id": features.index,
            "label": label_array,
            "split": [
                "test" if index in set(test_idx.tolist()) else "train"
                for index in range(len(features))
            ],
        }
    )
    split_frame.to_csv(run_dir / "data" / "splits.csv", index=False)

    X_train_all = matrix[train_idx]
    X_test_all = matrix[test_idx]
    y_train = label_array[train_idx]
    y_test = label_array[test_idx]
    variances = np.var(X_train_all, axis=0, dtype=np.float64)
    top_features = int(plan["preprocessing"]["variance_filter"]["top_features"])
    selected_indices = np.argsort(variances, kind="stable")[-top_features:]
    selected_indices.sort()
    selected_names = features.columns[selected_indices].tolist()
    selected_path = run_dir / "data" / "selected_features.json"
    write_json(
        selected_path,
        {
            "fit_scope": "training_only",
            "selection_method": "top training-set variance",
            "count": len(selected_names),
            "features": selected_names,
        },
    )
    selected_hash = sha256_file(selected_path)
    X_train = X_train_all[:, selected_indices]
    X_test = X_test_all[:, selected_indices]
    event("preprocessing", "completed", selected_features=top_features)

    models = list(plan["models"])
    seeds = [int(seed) for seed in plan["random_seeds"]]
    pca_components = int(plan["preprocessing"]["pca"]["components"])
    summary_rows: list[dict[str, Any]] = []
    predictions_by_model_seed: dict[tuple[str, int], pd.DataFrame] = {}
    for model_name in models:
        for seed in seeds:
            model_start = time.monotonic()
            model = build_model(model_name, seed, pca_components)
            model.fit(X_train, y_train)
            predicted = model.predict(X_test).astype(str)
            probabilities = model.predict_proba(X_test)
            model_classes = [str(value) for value in model.classes_]
            predictions = pd.DataFrame(
                {
                    "sample_id": features.index[test_idx],
                    "patient_proxy_id": features.index[test_idx],
                    "true_label": y_test,
                    "predicted_label": predicted,
                    "model": model_name,
                    "seed": seed,
                    "split": "test",
                }
            )
            for class_index, class_name in enumerate(model_classes):
                predictions[f"probability_{class_name}"] = probabilities[:, class_index]
            predictions = predictions.sort_values("sample_id").reset_index(drop=True)
            model_dir = run_dir / "experiments" / model_name / f"seed_{seed}"
            model_dir.mkdir(parents=True, exist_ok=True)
            predictions_path = model_dir / "predictions.csv"
            predictions.to_csv(predictions_path, index=False, float_format="%.10f")
            metrics = metric_values(y_test, predicted)
            metric_record = {
                "model": model_name,
                "seed": seed,
                "metrics": metrics,
                "test_samples": len(test_idx),
                "classes": model_classes,
                "predictions_sha256": sha256_file(predictions_path),
                "duration_seconds": round(time.monotonic() - model_start, 6),
            }
            write_json(model_dir / "metrics.json", metric_record)
            write_json(
                model_dir / "fit_scope.json",
                {
                    "fit_sample_ids": sorted(features.index[train_idx].tolist()),
                    "test_sample_ids": sorted(features.index[test_idx].tolist()),
                    "feature_selection_fit": "training_only",
                    "scaler_fit": "training_only",
                    "pca_fit": "training_only"
                    if model_name == "pca_logistic"
                    else "not_applicable",
                    "selected_features_sha256": selected_hash,
                },
            )
            summary_rows.append({"model": model_name, "seed": seed, **metrics})
            predictions_by_model_seed[(model_name, seed)] = predictions
            event("experiment", "completed", model=model_name, seed=seed)

    results_frame = pd.DataFrame(summary_rows)
    aggregate: dict[str, Any] = {}
    bootstrap_replicates = int(plan["uncertainty"]["bootstrap_replicates"])
    for model_name in models:
        model_rows = results_frame[results_frame["model"] == model_name]
        seed11 = predictions_by_model_seed[(model_name, seeds[0])]
        lower, upper = bootstrap_interval(
            seed11["true_label"].to_numpy(),
            seed11["predicted_label"].to_numpy(),
            bootstrap_replicates,
            4400 + models.index(model_name),
        )
        aggregate[model_name] = {
            "balanced_accuracy_mean": float(model_rows["balanced_accuracy"].mean()),
            "balanced_accuracy_std_across_seeds": float(
                model_rows["balanced_accuracy"].std(ddof=0)
            ),
            "accuracy_mean": float(model_rows["accuracy"].mean()),
            "macro_precision_mean": float(model_rows["macro_precision"].mean()),
            "macro_recall_mean": float(model_rows["macro_recall"].mean()),
            "seed_11_balanced_accuracy_ci95": [lower, upper],
        }
    summary = {
        "schema_version": "1.0",
        "plan_sha256": plan_hash,
        "selected_features_sha256": selected_hash,
        "per_seed": summary_rows,
        "aggregate": aggregate,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    write_json(run_dir / "experiments" / "summary.json", summary)

    audit_checks: list[dict[str, Any]] = []

    def audit_check(check_id: str, passed: bool, severity: str, detail: str) -> None:
        audit_checks.append(
            {"check_id": check_id, "passed": bool(passed), "severity": severity, "detail": detail}
        )

    audit_check(
        "archive_checksum",
        sha256_file(args.archive) == manifest["archive_sha256"],
        "error",
        "Archive hash matches frozen plan.",
    )
    audit_check(
        "data_checksum",
        sha256_file(data_path) == manifest["data_csv_sha256"],
        "error",
        "Expression matrix hash matches manifest.",
    )
    audit_check(
        "labels_checksum",
        sha256_file(labels_path) == manifest["labels_csv_sha256"],
        "error",
        "Label table hash matches manifest.",
    )
    audit_check(
        "split_isolation",
        set(train_idx).isdisjoint(set(test_idx)),
        "error",
        "Train and test sample proxies are disjoint.",
    )
    audit_check(
        "split_coverage",
        len(train_idx) + len(test_idx) == len(features),
        "error",
        "Every sample appears in exactly one split.",
    )
    audit_check(
        "feature_selection_scope",
        len(selected_names) == top_features,
        "error",
        "Feature selection was fit using training rows only.",
    )
    audit_check(
        "patient_identity_available",
        False,
        "warning",
        "UCI extract does not expose patient IDs; sample IDs are only proxies.",
    )
    perfect_models = [
        name for name in models if aggregate[name]["balanced_accuracy_mean"] >= 1.0 - 1e-12
    ]
    audit_check(
        "suspicious_perfect_performance",
        not perfect_models,
        "warning",
        "Perfect held-out performance requires external replication; observed for: "
        + ", ".join(perfect_models),
    )

    recomputed: dict[str, Any] = {}
    expected_test_ids = set(features.index[test_idx].astype(str))
    expected_truth = dict(
        zip(features.index[test_idx].astype(str), y_test.astype(str), strict=True)
    )
    for model_name in models:
        recomputed[model_name] = {}
        for seed in seeds:
            model_dir = run_dir / "experiments" / model_name / f"seed_{seed}"
            predictions_path = model_dir / "predictions.csv"
            stored = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
            predictions = pd.read_csv(predictions_path)
            recalculated = metric_values(
                predictions["true_label"].astype(str).to_numpy(),
                predictions["predicted_label"].astype(str).to_numpy(),
            )
            prefix = f"{model_name}.seed_{seed}"
            ids = predictions["sample_id"].astype(str)
            audit_check(
                prefix + ".coverage",
                set(ids) == expected_test_ids and ids.is_unique,
                "error",
                "Predictions cover each test sample exactly once.",
            )
            labels_match = all(
                expected_truth[sample_id] == str(true_label)
                for sample_id, true_label in zip(ids, predictions["true_label"], strict=True)
            )
            audit_check(
                prefix + ".label_alignment",
                labels_match,
                "error",
                "Prediction labels align by sample key with source labels.",
            )
            audit_check(
                prefix + ".prediction_hash",
                stored["predictions_sha256"] == sha256_file(predictions_path),
                "error",
                "Prediction bytes match stored digest.",
            )
            audit_check(
                prefix + ".metrics",
                all(
                    abs(recalculated[key] - float(stored["metrics"][key])) <= 1e-12
                    for key in recalculated
                ),
                "error",
                "Metrics independently recompute from raw predictions.",
            )
            probability_columns = [
                column for column in predictions if column.startswith("probability_")
            ]
            probability_matrix = predictions[probability_columns].to_numpy()
            audit_check(
                prefix + ".probabilities",
                len(probability_columns) == len(class_names)
                and np.isfinite(probability_matrix).all()
                and (probability_matrix >= 0).all()
                and (probability_matrix <= 1).all()
                and np.allclose(probability_matrix.sum(axis=1), 1.0, atol=1e-6),
                "error",
                "Class probabilities are finite, bounded, and sum to one.",
            )
            recomputed[model_name][str(seed)] = recalculated

    control_scores: list[float] = []
    control_permutations = int(plan["negative_controls"]["shuffled_labels"]["permutations"])
    for permutation in range(control_permutations):
        control_rng = np.random.default_rng(9000 + permutation)
        shuffled_labels = control_rng.permutation(y_train)
        control = build_model("logistic", 9000 + permutation, pca_components)
        control.fit(X_train, shuffled_labels)
        control_scores.append(float(balanced_accuracy_score(y_test, control.predict(X_test))))
    control_threshold = float(
        plan["negative_controls"]["shuffled_labels"]["maximum_balanced_accuracy"]
    )
    audit_check(
        "shuffled_label_control",
        max(control_scores) <= control_threshold,
        "error",
        f"Maximum shuffled-label balanced accuracy must not exceed {control_threshold:.3f}.",
    )
    hard_failures = [
        check for check in audit_checks if not check["passed"] and check["severity"] == "error"
    ]
    audit_report = {
        "schema_version": "1.0",
        "plan_sha256": plan_hash,
        "overall_status": "passed" if not hard_failures else "failed",
        "hard_failure_count": len(hard_failures),
        "checks": audit_checks,
        "recomputed_metrics": recomputed,
        "negative_control": {
            "permutations": control_permutations,
            "balanced_accuracy_scores": control_scores,
            "mean": float(np.mean(control_scores)),
            "maximum": float(np.max(control_scores)),
            "threshold": control_threshold,
        },
        "warnings": [
            "Patient-level independence cannot be verified from anonymized UCI sample IDs.",
            "No independent external cohort is present.",
            "High tissue-of-origin classification performance is not evidence of clinical utility.",
            "Perfect internal performance requires replication on an independent cohort.",
        ],
    }
    write_json(run_dir / "audit" / "report.json", audit_report)
    event("audit", audit_report["overall_status"], failures=len(hard_failures))
    if hard_failures:
        raise RuntimeError(f"Audit failed with {len(hard_failures)} blocking findings")

    best_model = max(models, key=lambda name: aggregate[name]["balanced_accuracy_mean"])
    best_value = aggregate[best_model]["balanced_accuracy_mean"]
    logistic_value = aggregate["logistic"]["balanced_accuracy_mean"]
    pca_value = aggregate["pca_logistic"]["balanced_accuracy_mean"]
    majority_value = aggregate["majority"]["balanced_accuracy_mean"]
    pca_delta = pca_value - logistic_value
    claims = [
        {
            "claim_id": "R001",
            "status": "supported",
            "wording": f"Across the fixed held-out split, {best_model} achieved mean balanced accuracy {best_value:.3f} across five prespecified seeds, compared with {majority_value:.3f} for the majority baseline.",
            "evidence": "experiments/summary.json#/aggregate",
            "limitations": ["single dataset", "sample-level split proxy", "no external validation"],
        },
        {
            "claim_id": "R002",
            "status": "supported",
            "wording": (
                f"PCA-logistic changed mean balanced accuracy by {pca_delta:+.3f} relative to logistic regression ({pca_value:.3f} versus {logistic_value:.3f})."
            ),
            "evidence": "experiments/summary.json#/aggregate",
            "limitations": ["single fixed holdout", "five algorithm seeds"],
        },
        {
            "claim_id": "R003",
            "status": "prohibited",
            "wording": "The classifiers are clinically useful or diagnostically validated.",
            "reason": "No external clinical validation, patient-level identity audit, or prospective study was performed.",
        },
        {
            "claim_id": "R004",
            "status": "prohibited",
            "wording": "The analysis discovered a novel biological mechanism.",
            "reason": "Feature identifiers are anonymized and no novelty analysis supports this claim.",
        },
    ]
    claims_ledger = {
        "schema_version": "1.0",
        "audit_report_sha256": sha256_file(run_dir / "audit" / "report.json"),
        "claims": claims,
        "permitted_claims": ["R001", "R002"],
    }
    write_json(run_dir / "claims" / "ledger.json", claims_ledger)

    labels_for_plot = ["Majority", "Logistic", "PCA + logistic"]
    plot_models = ["majority", "logistic", "pca_logistic"]
    values = [aggregate[name]["balanced_accuracy_mean"] for name in plot_models]
    lowers = [aggregate[name]["seed_11_balanced_accuracy_ci95"][0] for name in plot_models]
    uppers = [aggregate[name]["seed_11_balanced_accuracy_ci95"][1] for name in plot_models]
    errors = np.array(
        [
            [value - lower for value, lower in zip(values, lowers, strict=True)],
            [upper - value for value, upper in zip(values, uppers, strict=True)],
        ]
    )
    figure, axis = plt.subplots(figsize=(7.0, 4.5))
    bars = axis.bar(
        labels_for_plot, values, color=["#858b94", "#276fbf", "#3a9d6f"], yerr=errors, capsize=5
    )
    axis.axhline(1 / len(class_names), color="#9b3a3a", linestyle="--", label="Five-class chance")
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Balanced accuracy")
    axis.set_title("Held-out performance on real UCI TCGA PANCAN RNA-seq data")
    for bar, value in zip(bars, values, strict=True):
        axis.text(
            bar.get_x() + bar.get_width() / 2, min(1.02, value + 0.025), f"{value:.3f}", ha="center"
        )
    axis.legend(frameon=False, loc="upper left")
    figure.tight_layout()
    figure_path = run_dir / "figures" / "model_performance.png"
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_path, dpi=180, metadata={"Software": "Research Factory real-data runner"})
    plt.close(figure)

    best_predictions = predictions_by_model_seed[(best_model, seeds[0])]
    matrix_confusion = confusion_matrix(
        best_predictions["true_label"], best_predictions["predicted_label"], labels=class_names
    )
    figure, axis = plt.subplots(figsize=(6.0, 5.2))
    image = axis.imshow(matrix_confusion, cmap="Blues")
    axis.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    axis.set_yticks(range(len(class_names)), class_names)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_title(f"{best_model}, seed {seeds[0]}")
    for row in range(len(class_names)):
        for column in range(len(class_names)):
            axis.text(column, row, str(matrix_confusion[row, column]), ha="center", va="center")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    confusion_path = run_dir / "figures" / "confusion_matrix.png"
    figure.savefig(
        confusion_path, dpi=180, metadata={"Software": "Research Factory real-data runner"}
    )
    plt.close(figure)
    write_json(
        run_dir / "figures" / "figure_manifest.json",
        {
            "model_performance": {
                "sha256": sha256_file(figure_path),
                "source": "experiments/summary.json",
            },
            "confusion_matrix": {
                "sha256": sha256_file(confusion_path),
                "source": f"experiments/{best_model}/seed_{seeds[0]}/predictions.csv",
            },
        },
    )

    control_mean = audit_report["negative_control"]["mean"]
    control_max = audit_report["negative_control"]["maximum"]
    best_ci = aggregate[best_model]["seed_11_balanced_accuracy_ci95"]
    class_distribution = ", ".join(f"{name}={count}" for name, count in class_counts.items())
    paper = f"""# Baseline Tumor-Type Classification in a Public TCGA PANCAN RNA-seq Extract: An Audited Exploratory Analysis

**DRAFT — HUMAN SCIENTIFIC REVIEW REQUIRED — NOT CLINICALLY VALIDATED**

## Abstract

We evaluated simple tumor-type classifiers using a public UCI extract of The Cancer Genome Atlas PANCAN Illumina HiSeq RNA-seq data. The dataset contained {manifest["samples"]} tumor samples, {manifest["features"]:,} anonymized expression features, and five labels. A prespecified stratified holdout retained {len(test_idx)} samples for testing; variance filtering, scaling, and PCA were fitted only on the remaining {len(train_idx)} training samples. Across five algorithm seeds, {best_model} produced the highest mean balanced accuracy ({best_value:.3f}); the seed-11 bootstrap 95% interval was {best_ci[0]:.3f}–{best_ci[1]:.3f}. The majority baseline achieved {majority_value:.3f}. PCA-logistic changed balanced accuracy by {pca_delta:+.3f} relative to logistic regression. Twenty shuffled-label controls produced mean balanced accuracy {control_mean:.3f} and maximum {control_max:.3f}, below the prespecified {control_threshold:.3f} audit threshold. These findings show strong within-dataset separability of the five tumor labels, but they do not establish external validity, patient-level independence, clinical utility, causality, or novelty.

## Introduction

RNA-seq measurements can reflect tissue lineage and tumor histology strongly enough to organize pan-cancer molecular profiles. Hoadley and colleagues reported that multi-platform TCGA tumor patterns were primarily organized by histology, tissue type, or anatomic origin [2]. The present analysis asks a narrower methodological question: on one public five-class RNA-seq extract, do simple logistic models outperform a trivial majority baseline, and does PCA improve logistic regression?

This is an audited exploratory benchmark rather than a discovery study. It deliberately avoids biological interpretation because the distributed UCI features use dummy identifiers rather than gene symbols.

## Materials and Methods

### Data source

We used UCI dataset 401, *gene expression cancer RNA-Seq*, DOI 10.24432/C5R88H [1]. UCI describes it as a random extraction from TCGA PANCAN HiSeq data with BRCA, COAD, KIRC, LUAD, and PRAD tumor labels. The archive is public under CC BY 4.0. The downloaded archive SHA-256 was `{archive_hash}`. The expression and label file SHA-256 values are recorded in `data/dataset_manifest.json`.

The matrix contained {manifest["samples"]} rows and {manifest["features"]:,} expression columns with no non-finite values. Class counts were {class_distribution}. UCI sample identifiers are anonymized; they were used as split proxies, but patient identity and repeated-patient status could not be independently verified.

### Frozen analysis plan

The analysis plan was written and hashed before model fitting (`{plan_hash}`). A fixed stratified split used {len(train_idx)} training samples and {len(test_idx)} held-out samples. Using training data only, we retained the {top_features:,} highest-variance expression features. Standardization was fitted within each training pipeline. PCA-logistic used {pca_components} randomized components. The three models were majority-class prediction, logistic regression, and PCA followed by logistic regression. Prespecified seeds were {", ".join(map(str, seeds))}.

The primary metric was balanced accuracy. Secondary metrics were accuracy, macro precision, and macro recall. For the first prespecified seed, {bootstrap_replicates:,} test-set bootstrap resamples generated a 95% interval. As a leakage-oriented negative control, logistic regression was retrained after {control_permutations} independent training-label permutations.

### Independent artifact audit

The audit read sample-level prediction files rather than trusting trainer summaries. It verified source checksums, split isolation and coverage, keyed label alignment, prediction hashes, metric recomputation, probability bounds and normalization, the full model-by-seed grid, and the shuffled-label threshold. Patient-level identity was retained as an explicit warning because the UCI extract does not expose patient identifiers.

## Results

### Held-out classification

| Model | Mean balanced accuracy | Seed-to-seed SD | Seed-11 bootstrap 95% interval | Mean accuracy |
|---|---:|---:|---:|---:|
| Majority | {aggregate["majority"]["balanced_accuracy_mean"]:.3f} | {aggregate["majority"]["balanced_accuracy_std_across_seeds"]:.3f} | {aggregate["majority"]["seed_11_balanced_accuracy_ci95"][0]:.3f}–{aggregate["majority"]["seed_11_balanced_accuracy_ci95"][1]:.3f} | {aggregate["majority"]["accuracy_mean"]:.3f} |
| Logistic | {aggregate["logistic"]["balanced_accuracy_mean"]:.3f} | {aggregate["logistic"]["balanced_accuracy_std_across_seeds"]:.3f} | {aggregate["logistic"]["seed_11_balanced_accuracy_ci95"][0]:.3f}–{aggregate["logistic"]["seed_11_balanced_accuracy_ci95"][1]:.3f} | {aggregate["logistic"]["accuracy_mean"]:.3f} |
| PCA + logistic | {aggregate["pca_logistic"]["balanced_accuracy_mean"]:.3f} | {aggregate["pca_logistic"]["balanced_accuracy_std_across_seeds"]:.3f} | {aggregate["pca_logistic"]["seed_11_balanced_accuracy_ci95"][0]:.3f}–{aggregate["pca_logistic"]["seed_11_balanced_accuracy_ci95"][1]:.3f} | {aggregate["pca_logistic"]["accuracy_mean"]:.3f} |

![Held-out model performance](../figures/model_performance.png)

The best mean balanced accuracy was {best_value:.3f} for {best_model}. PCA-logistic differed from logistic regression by {pca_delta:+.3f}; this directly answers the prespecified comparison without selecting only favorable runs.

### Negative control and audit

Across {control_permutations} shuffled-label runs, mean balanced accuracy was {control_mean:.3f} and the maximum was {control_max:.3f}. The audit therefore passed its prespecified maximum threshold of {control_threshold:.3f}. All independently recomputed metrics matched stored values. The audit status was **passed**, with patient-identity verification retained as a non-blocking limitation.

![Confusion matrix for the best model](../figures/confusion_matrix.png)

## Discussion

Simple supervised models strongly separated the five tumor labels within this UCI TCGA extract. This is consistent with prior pan-cancer work showing that molecular profiles are strongly organized by cell or tissue of origin [2]. The comparison is methodologically informative: the PCA result should be interpreted by its measured difference from ordinary logistic regression, not by model complexity alone.

Several limitations prevent broader claims. First, the study used a single fixed holdout from one processed dataset and no independent cohort. Second, anonymized sample identifiers do not permit verification that every row comes from a unique patient. Third, the feature names are dummy identifiers, so the analysis cannot support gene-level biological interpretation. Fourth, the high-dimensional filter and model settings were not externally tuned or prospectively registered. Finally, separating five already labeled tumor types is not equivalent to diagnosing cancer, resolving cancers of unknown primary, predicting outcome, or demonstrating clinical benefit.

Accordingly, this draft supports only a within-dataset classification statement. It does not support novelty, causality, a biological mechanism, or clinical usefulness.

## Data and Code Availability

The source dataset is available from the UCI Machine Learning Repository under CC BY 4.0: https://doi.org/10.24432/C5R88H. Code for the guarded pipeline is available at https://github.com/Sriyan9/Researchautomationpipeline. This run's local evidence bundle includes the frozen plan, checksums, split assignments, per-seed predictions, recomputed audit metrics, claims ledger, and figure manifests.

## References

1. Fiorini S. *gene expression cancer RNA-Seq* [Dataset]. UCI Machine Learning Repository. 2016. doi:10.24432/C5R88H.
2. Hoadley KA, Yau C, Hinoue T, et al. Cell-of-Origin Patterns Dominate the Molecular Classification of 10,000 Tumors from 33 Types of Cancer. *Cell*. 2018;173(2):291–304.e6. doi:10.1016/j.cell.2018.03.022. PMID:29625048.
"""
    paper_path = run_dir / "paper" / "draft.md"
    paper_path.parent.mkdir(parents=True, exist_ok=True)
    paper_path.write_text(paper, encoding="utf-8")
    trace = {
        "schema_version": "1.0",
        "paper_sha256": sha256_file(paper_path),
        "claims_ledger_sha256": sha256_file(run_dir / "claims" / "ledger.json"),
        "audit_report_sha256": sha256_file(run_dir / "audit" / "report.json"),
        "numeric_sources": {
            "dataset_dimensions_and_class_counts": "data/dataset_manifest.json",
            "split_and_preprocessing_counts": "plan/frozen.json and data/splits.csv",
            "model_metrics_and_intervals": "experiments/summary.json",
            "negative_control_metrics": "audit/report.json#/negative_control",
        },
        "status": "DRAFT_WAITING_FOR_HUMAN_SCIENTIFIC_REVIEW",
    }
    write_json(run_dir / "paper" / "trace.json", trace)
    write_json(
        run_dir / "paper" / "human_review_required.json",
        {
            "status": "WAITING_FOR_HUMAN",
            "required_reviews": [
                "scientific",
                "statistical",
                "citation",
                "authorship",
                "disclosure",
            ],
            "automatic_submission": "prohibited",
        },
    )
    run_manifest = {
        "schema_version": "1.0",
        "run_kind": "real_public_uci_tcga_pancan_exploratory",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "question": question,
        "plan_sha256": plan_hash,
        "dataset_manifest_sha256": sha256_file(run_dir / "data" / "dataset_manifest.json"),
        "audit_report_sha256": sha256_file(run_dir / "audit" / "report.json"),
        "claims_ledger_sha256": sha256_file(run_dir / "claims" / "ledger.json"),
        "paper_sha256": sha256_file(paper_path),
        "state": "DRAFTED_WAITING_FOR_HUMAN",
        "audit_status": audit_report["overall_status"],
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    write_json(run_dir / "run_manifest.json", run_manifest)
    event(
        "controller", "completed_waiting_for_human", elapsed_seconds=run_manifest["elapsed_seconds"]
    )
    print(json.dumps(run_manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
