"""Clean-room style deterministic replay for the synthetic demo."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from .canonical import sha256_file, write_json
from .events import record_event

REPRODUCED_ARTIFACTS = [
    "plan/frozen.json",
    "plan/sha256.txt",
    "plan/approval.json",
    "data/dataset.csv",
    "data/dataset_manifest.json",
    "data/validation.json",
    "data/splits.csv",
    "experiments/majority/predictions.csv",
    "experiments/majority/metrics.json",
    "experiments/majority/fit_scope.json",
    "experiments/logistic/predictions.csv",
    "experiments/logistic/metrics.json",
    "experiments/logistic/fit_scope.json",
    "experiments/pca_logistic/predictions.csv",
    "experiments/pca_logistic/metrics.json",
    "experiments/pca_logistic/fit_scope.json",
    "experiments/summary.json",
    "audit/recomputed_metrics.json",
    "audit/report.json",
    "claims/ledger.json",
    "claims/approval.json",
    "figures/model_comparison.png",
    "figures/figure_manifest.json",
    "manuscript/draft.md",
    "manuscript/trace.json",
    "manuscript/human_review_required.json",
]


def verify_reproduction(run_dir: str | Path) -> dict[str, Any]:
    root = Path(run_dir).resolve()
    with tempfile.TemporaryDirectory(prefix="research-factory-replay-") as temporary:
        replay = Path(temporary) / "run"
        # Local import avoids a controller -> reproduce -> controller import cycle.
        from .controller import run_demo_once

        run_demo_once(replay)
        comparisons = []
        for relative in REPRODUCED_ARTIFACTS:
            original = root / relative
            repeated = replay / relative
            matches = (
                original.exists()
                and repeated.exists()
                and sha256_file(original) == sha256_file(repeated)
            )
            comparisons.append(
                {
                    "artifact": relative,
                    "matches": matches,
                    "original_sha256": sha256_file(original) if original.exists() else None,
                    "replayed_sha256": sha256_file(repeated) if repeated.exists() else None,
                }
            )
    failures = [item for item in comparisons if not item["matches"]]
    report: dict[str, Any] = {
        "schema_version": "1.0",
        "status": "passed" if not failures else "failed",
        "comparison_mode": "byte_for_byte_sha256",
        "artifacts_checked": len(comparisons),
        "mismatches": len(failures),
        "comparisons": comparisons,
    }
    write_json(root / "reproducibility" / "report.json", report)
    record_event(root, "reproducibility", report["status"], mismatches=len(failures))
    if failures:
        raise RuntimeError(f"Reproduction failed for {len(failures)} artifact(s)")
    return report
