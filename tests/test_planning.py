from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from research_factory.canonical import read_json, write_json
from research_factory.planning import (
    PlanError,
    approve_demo_plan,
    freeze_plan,
    require_plan_approval,
    validate_plan,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def demo_plan() -> dict:
    return yaml.safe_load((PROJECT_ROOT / "config" / "demo" / "plan.yaml").read_text())


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda plan: plan.update(primary_metric="accuracy"), "balanced_accuracy"),
        (lambda plan: plan["split"].update(unit="sample"), "patient-level"),
        (lambda plan: plan.update(negative_controls=[]), "shuffled-label"),
        (lambda plan: plan.update(models=["majority", "logistic"]), "baseline"),
        (lambda plan: plan["models"].append("vae"), "not implemented"),
    ],
)
def test_unsafe_experiment_plans_are_rejected(demo_plan, mutation, message) -> None:
    plan = copy.deepcopy(demo_plan)
    mutation(plan)

    with pytest.raises(PlanError, match=message):
        validate_plan(plan)


def test_approval_is_bound_to_frozen_plan_hash(tmp_path) -> None:
    plan, digest = freeze_plan(PROJECT_ROOT / "config" / "demo" / "plan.yaml", tmp_path)
    approval = approve_demo_plan(tmp_path, plan, digest)

    loaded_plan, loaded_approval = require_plan_approval(tmp_path)
    assert loaded_plan == plan
    assert loaded_approval == approval

    tampered = read_json(tmp_path / "plan" / "frozen.json")
    tampered["split"]["seed"] += 1
    write_json(tmp_path / "plan" / "frozen.json", tampered, canonical=True)

    with pytest.raises(PlanError, match="hash does not match"):
        require_plan_approval(tmp_path)


def test_automatic_approval_is_demo_and_synthetic_only(tmp_path, demo_plan) -> None:
    plan = copy.deepcopy(demo_plan)
    plan["purpose"] = "publication"

    with pytest.raises(PlanError, match="non-demonstration"):
        approve_demo_plan(tmp_path, plan, "0" * 64)
