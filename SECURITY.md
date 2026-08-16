# Security policy

## Supported versions

This repository is an early research prototype. Security fixes are applied to
the current default branch; there are no supported historical release lines.

## Reporting a vulnerability

Please use GitHub's private vulnerability-reporting feature. Do not open a
public issue containing an exploit, credential, human subject information, or
the location of restricted data. Include the affected revision, reproduction
steps, impact, and a minimal proof of concept. Maintainers should acknowledge a
report within seven days and coordinate disclosure after a fix is available.

## Data and credential boundaries

The built-in demo uses deterministic synthetic data only. It is not authorized
to access protected health information, controlled-access genomic data, or
clinical systems. Real-data extensions must establish a documented lawful
basis, repository authorization, data-use terms, retention policy, and human
approval before access.

Never commit raw biomedical data, patient identifiers, repository tokens,
cloud credentials, or environment files. Treat sample and patient identifiers
as sensitive even when the corresponding expression matrix is public. Use
short-lived credentials supplied by an approved secret store, and never expose
them to pull-request jobs, forks, command output, artifacts, or manuscript
drafts.

Public datasets must be retrieved only from allowlisted HTTPS endpoints. Each
file must have an expected accession, access classification, license, and
SHA-256 digest in its dataset manifest. A checksum or access-status mismatch is
a blocking failure, not a warning.

## Pipeline trust boundaries

- The experiment plan is immutable after approval. The runner must verify the
  plan and approval hashes before training.
- Preprocessing and feature selection must be fitted on training patients only.
- The independent auditor reconstructs metrics from sample-level predictions;
  trainer-written summary values are not trusted.
- Shuffled-label controls are mandatory and must use cache keys containing the
  label-vector digest.
- Failed runs, warnings, and planned seeds must be retained. Selective reporting
  is prohibited.
- A manuscript is an unreviewed draft. This software must not make clinical or
  causal claims, assign authorship, or submit work automatically.

Generated run directories are immutable evidence bundles. Store them on
least-privilege infrastructure, validate every artifact digest before reuse,
and follow the relevant data-use agreement when setting retention or deletion
rules.

## Dependency and workflow security

GitHub Actions jobs default to read-only repository permissions. Jobs receiving
secrets or elevated permissions must use protected environments and must not run
untrusted pull-request code. Third-party actions should be pinned to immutable
commit digests and updated through reviewed pull requests.

CI performs tests, static analysis, dependency vulnerability scanning, and
secret-pattern checks. A passing scan does not make a scientific result safe or
valid; the four human gates described in the README remain required.
