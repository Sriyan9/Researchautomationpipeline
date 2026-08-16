# Research Factory

Research Factory is a safe, reproducible MVP for producing **candidate findings and a
draft manuscript for human review**. It does not declare discoveries, make clinical
claims, or submit manuscripts.

The bundled demo is deterministic and offline. It generates a small synthetic
gene-expression dataset, freezes a pre-specified plan, records a demo-only approval,
runs three mandatory baselines, saves sample-level predictions, audits the results in
an independent module, builds a claims ledger and figure, renders an evidence-linked
draft, and repeats the computation to check reproducibility.

## Quick start

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e .
research-factory demo --output work/demo-run
research-factory status work/demo-run
```

For the exact Python 3.13 environment used to verify this release, install
`requirements.lock` before the editable package. The compatible dependency ranges in
`pyproject.toml` are tested separately on Python 3.10 and 3.12 in CI.

The same pipeline can be run through `python run_pipeline.py ...`. The demo approval
is valid only for synthetic data with `purpose: demonstration`; its manuscript is
marked non-publishable. Real data runs must use explicit human approvals (not yet
automated by this MVP).

## Live discovery adapters

Network access is never used by the demo. When explicitly invoked, these commands
query public metadata APIs and print structured JSON:

```bash
research-factory search-literature "PCA VAE cancer transcriptomics" --limit 5
research-factory discover-gdc "TCGA gene expression" --limit 5
research-factory discover-geo "cancer RNA-seq classification" --limit 5
```

Crossref supports literature discovery, the GDC endpoint searches public file
metadata, and GEO discovery uses NCBI E-utilities. Metadata returned by these commands
is not treated as verified evidence until curated into a manifest.

The weekly Codex automation uses `config/discovery_scope.yaml` as its boundary and
deduplicates unverified results into `literature/candidates.json` and
`data/manifests/candidates.json`. Its dated reports are local, ignored artifacts under
`reports/discovery/`; the automation is prohibited from training, changing a frozen
plan, committing, pushing, claiming novelty, or submitting work.

## Scientific safeguards

- The plan is canonicalized and SHA-256 hashed before training.
- Approval binds the exact plan hash. A change invalidates approval.
- Patient IDs, not rows, are the split unit.
- Preprocessors are fit on training IDs only.
- Majority, logistic regression, and PCA plus logistic regression are mandatory.
- Raw predictions are retained; the auditor independently recomputes every metric.
- Label-shuffling is used as a negative control.
- Unsupported claims remain visible but cannot enter the abstract or conclusion.
- Every numerical result sentence in the draft maps to an artifact and JSON pointer.
- The draft is always labeled `DRAFT — HUMAN REVIEW REQUIRED`.

The optional `vae` extra reserves a dependency boundary for a future pre-specified VAE
runner. A frozen plan that requests a VAE currently fails explicitly; it is never
silently skipped.

## Artifact layout

Each demo run contains immutable-style evidence under `plan/`, `data/`,
`experiments/`, `audit/`, `claims/`, `figures/`, `manuscript/`, and
`reproducibility/`. `events.ndjson` records stage transitions. Running into a populated
directory fails unless `--force` is explicitly supplied; use a new directory for
normal scientific runs.

## Scope

This MVP is educational research infrastructure, not medical software. The synthetic
demo contains no human data. The live adapters expose discovery metadata only and do
not download controlled data.
