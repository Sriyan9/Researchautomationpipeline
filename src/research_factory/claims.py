"""Evidence-bound claims ledger construction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .canonical import read_json, sha256_file, sha256_value, write_json
from .events import DEMO_TIMESTAMP, record_event


def build_claims_ledger(run_dir: str | Path) -> dict[str, Any]:
    root = Path(run_dir)
    audit = read_json(root / "audit" / "report.json")
    if audit["overall_status"] != "passed":
        raise RuntimeError("Claims cannot be built from a failed audit")
    values = audit["recomputed_metrics"]
    majority = float(values["majority"]["metrics"]["balanced_accuracy"])
    logistic = float(values["logistic"]["metrics"]["balanced_accuracy"])
    pca = float(values["pca_logistic"]["metrics"]["balanced_accuracy"])
    best_name, best_value = max(
        (("logistic", logistic), ("pca_logistic", pca)), key=lambda item: item[1]
    )

    claims: list[dict[str, Any]] = []
    claims.append(
        {
            "claim_id": "C001",
            "claim_class": "within_dataset_comparison",
            "wording": (
                f"On the held-out synthetic test set, {best_name} achieved balanced accuracy "
                f"{best_value:.3f}, compared with {majority:.3f} for the majority baseline."
            ),
            "status": "supported" if best_value > majority else "not_supported",
            "evidence": [
                {
                    "artifact": "audit/report.json",
                    "sha256": sha256_file(root / "audit" / "report.json"),
                    "json_pointer": f"/recomputed_metrics/{best_name}/metrics/balanced_accuracy",
                },
                {
                    "artifact": "audit/report.json",
                    "sha256": sha256_file(root / "audit" / "report.json"),
                    "json_pointer": "/recomputed_metrics/majority/metrics/balanced_accuracy",
                },
            ],
            "limitations": ["Synthetic data", "Single held-out split", "No external cohort"],
        }
    )
    if pca > logistic:
        pca_wording = (
            f"PCA-logistic achieved balanced accuracy {pca:.3f}, exceeding the logistic "
            f"baseline value of {logistic:.3f} in this synthetic split."
        )
    else:
        pca_wording = (
            f"PCA-logistic did not outperform logistic regression: balanced accuracy was "
            f"{pca:.3f} versus {logistic:.3f} in this synthetic split."
        )
    claims.append(
        {
            "claim_id": "C002",
            "claim_class": "within_dataset_comparison",
            "wording": pca_wording,
            "status": "supported",
            "evidence": [
                {
                    "artifact": "audit/report.json",
                    "sha256": sha256_file(root / "audit" / "report.json"),
                    "json_pointer": "/recomputed_metrics/pca_logistic/metrics/balanced_accuracy",
                },
                {
                    "artifact": "audit/report.json",
                    "sha256": sha256_file(root / "audit" / "report.json"),
                    "json_pointer": "/recomputed_metrics/logistic/metrics/balanced_accuracy",
                },
            ],
            "limitations": ["No confidence interval", "No external validation"],
        }
    )
    claims.append(
        {
            "claim_id": "C003",
            "claim_class": "clinical_utility",
            "wording": "The evaluated models are clinically useful.",
            "status": "prohibited",
            "evidence": [],
            "reason": "Synthetic data cannot support a clinical claim.",
            "limitations": ["Clinical claims are prohibited by the frozen plan"],
        }
    )
    ledger = {
        "schema_version": "1.0",
        "audit_report_sha256": sha256_file(root / "audit" / "report.json"),
        "claims": claims,
        "permitted_for_abstract": [
            claim["claim_id"] for claim in claims if claim["status"] == "supported"
        ],
        "rules": {
            "causal_language": "prohibited",
            "clinical_language": "prohibited",
            "unsupported_claims_in_abstract_or_conclusion": False,
        },
    }
    ledger_path = write_json(root / "claims" / "ledger.json", ledger)
    ledger_hash = sha256_value(ledger)
    approval = {
        "schema_version": "1.0",
        "gate": "claims",
        "subject_sha256": ledger_hash,
        "approver": "built-in synthetic demo fixture",
        "approved_at": DEMO_TIMESTAMP,
        "scope": "DEMONSTRATION_ONLY_NON_PUBLISHABLE",
        "artifact_sha256": sha256_file(ledger_path),
    }
    write_json(root / "claims" / "approval.json", approval)
    record_event(root, "claims", "approved_for_demo", claims=len(claims))
    return ledger
