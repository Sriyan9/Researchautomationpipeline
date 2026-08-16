"""Strict, evidence-linked manuscript rendering."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape

from .canonical import read_json, sha256_file, sha256_value, write_json
from .events import DEMO_TIMESTAMP, record_event


def render_manuscript(run_dir: str | Path) -> tuple[Path, dict[str, Any]]:
    root = Path(run_dir)
    ledger = read_json(root / "claims" / "ledger.json")
    approval = read_json(root / "claims" / "approval.json")
    if approval["subject_sha256"] != sha256_value(ledger):
        raise RuntimeError("Claims approval does not match the current claims ledger")
    audit = read_json(root / "audit" / "report.json")
    if audit["overall_status"] != "passed":
        raise RuntimeError("A passing audit is required before manuscript generation")
    manifest = read_json(root / "data" / "dataset_manifest.json")
    supported = {
        claim["claim_id"]: claim["wording"]
        for claim in ledger["claims"]
        if claim["status"] == "supported"
    }
    for required in ("C001", "C002"):
        if required not in supported:
            raise RuntimeError(f"Supported claim {required} is required by the strict template")
    template_dir = Path(__file__).with_name("templates")
    environment = Environment(
        loader=FileSystemLoader(template_dir),
        undefined=StrictUndefined,
        autoescape=select_autoescape(default=True),
    )
    template = environment.get_template("draft.md.j2")
    draft = (
        template.render(
            title="Audited baseline classification on deterministic synthetic expression data",
            claims=supported,
            samples=manifest["samples"],
            features=manifest["features"],
            classes=len(manifest["labels"]),
        ).strip()
        + "\n"
    )
    forbidden = ("clinically useful", "caused", "causes", "proves")
    lower = draft.lower()
    if any(term in lower for term in forbidden):
        raise RuntimeError("Draft contains prohibited clinical or causal wording")
    trace_entries = [
        {
            "sentence_id": "S-ABSTRACT-C001",
            "text": supported["C001"],
            "claim_id": "C001",
            "artifact": "claims/ledger.json",
            "json_pointer": "/claims/0/wording",
        },
        {
            "sentence_id": "S-ABSTRACT-C002",
            "text": supported["C002"],
            "claim_id": "C002",
            "artifact": "claims/ledger.json",
            "json_pointer": "/claims/1/wording",
        },
        {
            "sentence_id": "S-METHODS-DATASET",
            "text": f"{manifest['samples']} samples; {manifest['features']} features; {len(manifest['labels'])} classes",
            "claim_id": None,
            "artifact": "data/dataset_manifest.json",
            "json_pointer": "/samples,/features,/labels",
        },
    ]
    traced_numbers = set()
    for entry in trace_entries:
        traced_numbers.update(re.findall(r"\b\d+(?:\.\d+)?\b", entry["text"]))
    # Plan/model labels contain no numeric result values; any decimal result must be traceable.
    draft_decimals = set(re.findall(r"\b\d+\.\d+\b", draft))
    if not draft_decimals.issubset(traced_numbers):
        raise RuntimeError(
            f"Draft contains untraceable numeric values: {draft_decimals - traced_numbers}"
        )
    output = root / "manuscript" / "draft.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(draft, encoding="utf-8")
    trace = {
        "schema_version": "1.0",
        "draft_sha256": sha256_file(output),
        "claims_ledger_sha256": sha256_file(root / "claims" / "ledger.json"),
        "audit_report_sha256": sha256_file(root / "audit" / "report.json"),
        "entries": trace_entries,
        "all_decimal_results_traced": True,
    }
    write_json(root / "manuscript" / "trace.json", trace)
    review_gate = {
        "schema_version": "1.0",
        "gate": "manuscript",
        "subject_sha256": sha256_file(output),
        "status": "WAITING_FOR_HUMAN",
        "scope": "DEMONSTRATION_ONLY_NON_PUBLISHABLE",
        "created_at": DEMO_TIMESTAMP,
    }
    write_json(root / "manuscript" / "human_review_required.json", review_gate)
    record_event(root, "manuscript", "drafted_waiting_for_human")
    return output, trace
