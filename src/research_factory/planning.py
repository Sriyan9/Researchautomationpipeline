"""Plan validation, freezing, and hash-bound demo approval."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .canonical import read_json, sha256_value, write_json
from .events import DEMO_TIMESTAMP, record_event

MANDATORY_MODELS = {"majority", "logistic", "pca_logistic"}


class PlanError(ValueError):
    """Raised when a plan or approval violates a safety invariant."""


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise PlanError(f"Expected a YAML object in {path}")
    return value


def validate_plan(plan: dict[str, Any]) -> None:
    required = {
        "schema_version",
        "plan_id",
        "purpose",
        "question_id",
        "dataset_id",
        "primary_metric",
        "models",
        "split",
        "random_seeds",
        "negative_controls",
    }
    missing = sorted(required - set(plan))
    if missing:
        raise PlanError(f"Plan is missing required fields: {', '.join(missing)}")
    models = set(plan["models"])
    if not MANDATORY_MODELS.issubset(models):
        missing_models = sorted(MANDATORY_MODELS - models)
        raise PlanError(f"Mandatory baselines missing: {', '.join(missing_models)}")
    if "vae" in models:
        raise PlanError(
            "The VAE runner is optional but not implemented in this MVP; refusing to skip it silently"
        )
    if plan["split"].get("unit") != "patient":
        raise PlanError("Only patient-level splits are permitted")
    if plan["primary_metric"] != "balanced_accuracy":
        raise PlanError("The MVP primary metric must be balanced_accuracy")
    if "shuffled_labels" not in plan["negative_controls"]:
        raise PlanError("The shuffled-label negative control is mandatory")
    seeds = plan["random_seeds"]
    if not seeds or not all(isinstance(seed, int) for seed in seeds):
        raise PlanError("random_seeds must contain at least one integer")


def freeze_plan(plan_path: str | Path, run_dir: str | Path) -> tuple[dict[str, Any], str]:
    plan = load_yaml(plan_path)
    validate_plan(plan)
    plan_hash = sha256_value(plan)
    destination = Path(run_dir) / "plan"
    write_json(destination / "frozen.json", plan, canonical=True)
    (destination / "sha256.txt").write_text(plan_hash + "\n", encoding="utf-8")
    record_event(run_dir, "plan", "frozen", plan_sha256=plan_hash)
    return plan, plan_hash


def approve_demo_plan(run_dir: str | Path, plan: dict[str, Any], plan_hash: str) -> dict[str, Any]:
    if plan.get("purpose") != "demonstration" or plan.get("demo_only") is not True:
        raise PlanError("Automated demo approval is forbidden for non-demonstration plans")
    if not str(plan.get("dataset_id", "")).startswith("synthetic-"):
        raise PlanError("Automated demo approval is restricted to synthetic datasets")
    approval = {
        "schema_version": "1.0",
        "gate": "experiment_plan",
        "subject_sha256": plan_hash,
        "approver": "built-in synthetic demo fixture",
        "approved_at": DEMO_TIMESTAMP,
        "scope": "DEMONSTRATION_ONLY_NON_PUBLISHABLE",
        "acknowledgement": "No human or clinical data; this approval cannot authorize real research.",
    }
    write_json(Path(run_dir) / "plan" / "approval.json", approval)
    record_event(run_dir, "plan", "approved_for_demo", plan_sha256=plan_hash)
    return approval


def require_plan_approval(run_dir: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    root = Path(run_dir)
    plan = read_json(root / "plan" / "frozen.json")
    approval = read_json(root / "plan" / "approval.json")
    current_hash = sha256_value(plan)
    stored_hash = (root / "plan" / "sha256.txt").read_text(encoding="utf-8").strip()
    if current_hash != stored_hash or approval.get("subject_sha256") != current_hash:
        raise PlanError("Frozen plan or approval hash does not match")
    return plan, approval
