"""Deterministic figures derived only from independently audited metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .canonical import read_json, sha256_file, write_json
from .events import record_event


def create_model_comparison(run_dir: str | Path) -> dict[str, Any]:
    root = Path(run_dir)
    audit_path = root / "audit" / "report.json"
    audit = read_json(audit_path)
    if audit["overall_status"] != "passed":
        raise RuntimeError("Figures cannot be generated from a failed audit")
    names = ["majority", "logistic", "pca_logistic"]
    values = [audit["recomputed_metrics"][name]["metrics"]["balanced_accuracy"] for name in names]
    labels = ["Majority", "Logistic", "PCA + logistic"]
    plt.rcParams.update({"font.size": 10, "figure.dpi": 120})
    figure, axis = plt.subplots(figsize=(6.4, 4.2))
    bars = axis.bar(labels, values, color=["#8a8f98", "#2a6fbb", "#43a078"])
    axis.axhline(1 / 3, color="#9d3b3b", linestyle="--", linewidth=1, label="3-class chance")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Balanced accuracy")
    axis.set_title("Audited synthetic test-set performance")
    for bar, value in zip(bars, values, strict=True):
        axis.text(bar.get_x() + bar.get_width() / 2, value + 0.025, f"{value:.3f}", ha="center")
    axis.legend(frameon=False, loc="upper left")
    figure.tight_layout()
    output = root / "figures" / "model_comparison.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output,
        metadata={"Software": "research-factory", "Creation Time": "2026-01-01T00:00:00Z"},
    )
    plt.close(figure)
    manifest = {
        "schema_version": "1.0",
        "figure": "figures/model_comparison.png",
        "sha256": sha256_file(output),
        "source_artifact": "audit/report.json",
        "source_sha256": sha256_file(audit_path),
        "json_pointers": [
            f"/recomputed_metrics/{name}/metrics/balanced_accuracy" for name in names
        ],
    }
    write_json(root / "figures" / "figure_manifest.json", manifest)
    record_event(root, "figures", "completed", figure="model_comparison.png")
    return manifest
