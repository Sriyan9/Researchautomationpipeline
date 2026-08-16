from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score

from research_factory.audit import audit_run
from research_factory.canonical import sha256_file, write_json
from research_factory.claims import build_claims_ledger
from research_factory.controller import run_demo
from research_factory.manuscript import render_manuscript


@pytest.fixture(scope="module")
def completed_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    target = tmp_path_factory.mktemp("pipeline") / "run"
    result = run_demo(target, verify_reproducibility=False)
    assert result["state"] == "DRAFTED_WAITING_FOR_HUMAN"
    return target


def _clone_run(source: Path, target: Path) -> Path:
    import shutil

    shutil.copytree(source, target)
    return target


def test_complete_demo_reproduces_from_clean_directory(tmp_path: Path) -> None:
    result = run_demo(tmp_path / "run", verify_reproducibility=True)

    assert result["reproducibility"] == "passed"
    report = json.loads(
        (tmp_path / "run" / "reproducibility" / "report.json").read_text(encoding="utf-8")
    )
    assert report["mismatches"] == 0
    assert (tmp_path / "run" / "manuscript" / "human_review_required.json").exists()


def test_auditor_rejects_metric_tampering(completed_run: Path, tmp_path: Path) -> None:
    run = _clone_run(completed_run, tmp_path / "metric-tamper")
    metrics_path = run / "experiments" / "logistic" / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["metrics"]["balanced_accuracy"] = 0.999
    write_json(metrics_path, metrics)

    with pytest.raises(RuntimeError, match="Audit failed"):
        audit_run(run)

    report = json.loads((run / "audit" / "report.json").read_text(encoding="utf-8"))
    failed = {item["check_id"] for item in report["checks"] if not item["passed"]}
    assert "logistic.metric_recomputation" in failed


def test_auditor_rejects_true_label_rewrite_even_with_updated_metrics(
    completed_run: Path, tmp_path: Path
) -> None:
    run = _clone_run(completed_run, tmp_path / "label-tamper")
    predictions_path = run / "experiments" / "logistic" / "predictions.csv"
    predictions = pd.read_csv(predictions_path)
    original = predictions.loc[0, "true_label"]
    predictions.loc[0, "true_label"] = "class_b" if original != "class_b" else "class_a"
    predictions.to_csv(predictions_path, index=False, lineterminator="\n", float_format="%.10f")

    metrics_path = run / "experiments" / "logistic" / "metrics.json"
    stored = json.loads(metrics_path.read_text(encoding="utf-8"))
    truth = predictions["true_label"]
    predicted = predictions["predicted_label"]
    stored["predictions_sha256"] = sha256_file(predictions_path)
    stored["metrics"] = {
        "accuracy": float(accuracy_score(truth, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
        "macro_precision": float(
            precision_score(truth, predicted, average="macro", zero_division=0)
        ),
        "macro_recall": float(recall_score(truth, predicted, average="macro", zero_division=0)),
    }
    write_json(metrics_path, stored)

    with pytest.raises(RuntimeError, match="Audit failed"):
        audit_run(run)

    report = json.loads((run / "audit" / "report.json").read_text(encoding="utf-8"))
    failed = {item["check_id"] for item in report["checks"] if not item["passed"]}
    assert "logistic.label_alignment" in failed


def test_patient_overlap_blocks_audit_and_downstream_claims(
    completed_run: Path, tmp_path: Path
) -> None:
    run = _clone_run(completed_run, tmp_path / "patient-overlap")
    splits_path = run / "data" / "splits.csv"
    splits = pd.read_csv(splits_path)
    train_index = splits.index[splits["split"] == "train"][0]
    test_patient = splits.loc[splits["split"] == "test", "patient_id"].iloc[0]
    splits.loc[train_index, "patient_id"] = test_patient
    splits.to_csv(splits_path, index=False, lineterminator="\n")

    with pytest.raises(RuntimeError, match="Audit failed"):
        audit_run(run)
    with pytest.raises(RuntimeError, match="failed audit"):
        build_claims_ledger(run)


def test_claim_approval_hash_blocks_manuscript_tampering(
    completed_run: Path, tmp_path: Path
) -> None:
    run = _clone_run(completed_run, tmp_path / "claim-tamper")
    ledger_path = run / "claims" / "ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    ledger["claims"][0]["wording"] += " It proves clinical usefulness."
    write_json(ledger_path, ledger)

    with pytest.raises(RuntimeError, match="approval does not match"):
        render_manuscript(run)
