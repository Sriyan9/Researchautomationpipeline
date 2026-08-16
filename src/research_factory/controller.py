"""Fail-closed controller for the deterministic demonstration pipeline."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from .audit import audit_run
from .canonical import sha256_file, write_json
from .claims import build_claims_ledger
from .data import (
    create_patient_split,
    create_synthetic_dataset,
    validate_dataset,
    write_dataset_manifest,
)
from .events import DEMO_TIMESTAMP, record_event
from .experiments import run_baselines
from .figures import create_model_comparison
from .manuscript import render_manuscript
from .planning import approve_demo_plan, freeze_plan, load_yaml

RUN_MARKER = ".research_factory_run"


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _prepare_output(output: str | Path, *, force: bool) -> Path:
    root = Path(output).expanduser().resolve()
    if root in {Path.home(), Path("/")}:
        raise ValueError("Refusing to use a home directory or filesystem root as a run directory")
    if root.exists() and any(root.iterdir()):
        if not force:
            raise FileExistsError(f"Run directory is not empty: {root}")
        if not (root / RUN_MARKER).exists():
            raise ValueError(
                "Refusing --force because the directory is not a marked Research Factory run"
            )
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / RUN_MARKER).write_text("research-factory-run-v1\n", encoding="utf-8")
    return root


def run_demo_once(output: str | Path) -> dict[str, Any]:
    """Run the deterministic scientific stages once into a new empty directory."""
    root = _prepare_output(output, force=False)
    configuration = project_root() / "config" / "demo"
    question = load_yaml(configuration / "question.yaml")
    write_json(root / "question" / "question.json", question)
    record_event(
        root, "question", "approved_for_synthetic_demo", question_id=question["question_id"]
    )
    plan, plan_hash = freeze_plan(configuration / "plan.yaml", root)
    approve_demo_plan(root, plan, plan_hash)
    dataset = create_synthetic_dataset(root)
    write_dataset_manifest(dataset, root)
    validate_dataset(root)
    create_patient_split(root, plan)
    run_baselines(root)
    audit = audit_run(root)
    build_claims_ledger(root)
    create_model_comparison(root)
    render_manuscript(root)
    artifact_paths = [
        "question/question.json",
        "plan/frozen.json",
        "data/dataset_manifest.json",
        "experiments/summary.json",
        "audit/report.json",
        "claims/ledger.json",
        "figures/figure_manifest.json",
        "manuscript/trace.json",
    ]
    run_manifest = {
        "schema_version": "1.0",
        "run_kind": "synthetic_deterministic_demo",
        "created_at": DEMO_TIMESTAMP,
        "purpose": "DEMONSTRATION_ONLY_NON_PUBLISHABLE",
        "plan_sha256": plan_hash,
        "artifacts": {relative: sha256_file(root / relative) for relative in artifact_paths},
        "state": "DRAFTED_WAITING_FOR_HUMAN",
    }
    write_json(root / "run_manifest.json", run_manifest)
    record_event(root, "controller", "scientific_stages_completed", audit=audit["overall_status"])
    return run_manifest


def run_demo(
    output: str | Path, *, force: bool = False, verify_reproducibility: bool = True
) -> dict[str, Any]:
    root = _prepare_output(output, force=force)
    # run_demo_once requires an absent/empty target; remove only the marker it just created.
    (root / RUN_MARKER).unlink()
    root.rmdir()
    result = run_demo_once(root)
    if verify_reproducibility:
        from .reproduce import verify_reproduction

        result["reproducibility"] = verify_reproduction(root)["status"]
    else:
        result["reproducibility"] = "skipped"
    return result


def pipeline_status(run_dir: str | Path) -> dict[str, Any]:
    root = Path(run_dir)
    stages = {
        "question": root / "question" / "question.json",
        "plan_frozen": root / "plan" / "frozen.json",
        "plan_approved": root / "plan" / "approval.json",
        "data_validated": root / "data" / "validation.json",
        "experiments": root / "experiments" / "summary.json",
        "audit": root / "audit" / "report.json",
        "claims": root / "claims" / "ledger.json",
        "manuscript": root / "manuscript" / "draft.md",
        "reproducibility": root / "reproducibility" / "report.json",
    }
    status = {name: path.exists() for name, path in stages.items()}
    return {
        "run_dir": str(root.resolve()),
        "stages": status,
        "complete": all(status.values()),
        "human_manuscript_review": "required" if status["manuscript"] else "not_ready",
    }
