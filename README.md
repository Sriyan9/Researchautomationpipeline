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
marked non-publishable. Real data runs must use explicit human approvals. A reusable
runner for the public UCI TCGA PANCAN extract is described below.

## Real UCI TCGA PANCAN run

The guarded real-data runner uses UCI dataset 401: 801 real tumor samples, 20,531
anonymized RNA-seq expression features, and five tumor-type labels. The public source
is CC BY 4.0. The runner verifies its checksum, freezes the plan, requires an explicit
approval record, fits preprocessing only on training rows, runs three baselines over
five seeds, performs 20 shuffled-label controls, recomputes metrics from predictions,
and writes a review-gated paper draft.

Start a new run from the repository root:

```bash
RUN_ID=uci-pancan-$(date +%Y%m%d-%H%M%S)
mkdir -p "runs/$RUN_ID"/{data/raw,data/source,plan,question}

curl -L --fail \
  'https://archive.ics.uci.edu/static/public/401/gene%2Bexpression%2Bcancer%2Brna%2Bseq.zip' \
  -o "runs/$RUN_ID/data/raw/uci-pancan.zip"
shasum -a 256 "runs/$RUN_ID/data/raw/uci-pancan.zip"

unzip -q "runs/$RUN_ID/data/raw/uci-pancan.zip" -d "runs/$RUN_ID/data/raw/unpacked"
tar -xzf "runs/$RUN_ID/data/raw/unpacked/TCGA-PANCAN-HiSeq-801x20531.tar.gz" \
  -C "runs/$RUN_ID/data/source"

cp config/real_uci/plan.yaml "runs/$RUN_ID/plan/authoring.yaml"
cp config/real_uci/question.yaml "runs/$RUN_ID/question/question.yaml"
cp config/real_uci/approval.example.json "runs/$RUN_ID/plan/approval.json"
```

Review the question and plan before seeing results. Then replace the approval
template's placeholders and set `status` to `approved`. Run:

```bash
MPLCONFIGDIR=/tmp/research-factory-mpl python scripts/run_real_uci.py \
  --run-dir "runs/$RUN_ID" \
  --source-dir "runs/$RUN_ID/data/source" \
  --archive "runs/$RUN_ID/data/raw/uci-pancan.zip"
```

Open `runs/$RUN_ID/run_manifest.json`, `audit/report.json`, and `paper/draft.md`.
Never reuse a populated run directory: each rerun gets a new `RUN_ID`. This extract
does not expose patient identifiers, so sample IDs are only split proxies; perfect
internal performance requires independent replication and is not clinical validity.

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
