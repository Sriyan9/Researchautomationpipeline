"""Explicitly invoked live metadata discovery adapters.

These functions discover candidates only. Their output is never accepted as verified
evidence or downloaded automatically.
"""

from __future__ import annotations

import json
from typing import Any

import requests

USER_AGENT = "research-factory/0.1 (safe research metadata discovery)"
TIMEOUT_SECONDS = 30


class DiscoveryError(RuntimeError):
    """Raised when a live metadata service cannot satisfy a request."""


def _get_json(url: str, *, params: dict[str, Any]) -> dict[str, Any]:
    try:
        response = requests.get(
            url,
            params=params,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            timeout=TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        value = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise DiscoveryError(f"Metadata request failed for {url}: {exc}") from exc
    if not isinstance(value, dict):
        raise DiscoveryError(f"Metadata service returned a non-object response for {url}")
    return value


def search_crossref(query: str, limit: int = 5) -> list[dict[str, Any]]:
    payload = _get_json(
        "https://api.crossref.org/works",
        params={
            "query.bibliographic": query,
            "rows": max(1, min(limit, 100)),
            "select": "DOI,title,published,URL,type,publisher",
        },
    )
    items = payload.get("message", {}).get("items", [])
    records = []
    for item in items:
        date_parts = item.get("published", {}).get("date-parts", [[]])
        year = date_parts[0][0] if date_parts and date_parts[0] else None
        records.append(
            {
                "doi": item.get("DOI"),
                "title": (item.get("title") or [None])[0],
                "year": year,
                "url": item.get("URL"),
                "type": item.get("type"),
                "publisher": item.get("publisher"),
                "verification_status": "candidate_unverified",
            }
        )
    return records


def discover_gdc(query: str, limit: int = 5) -> list[dict[str, Any]]:
    """Discover public GDC files by project ID or experimental strategy."""
    field = (
        "cases.project.project_id" if query.upper().startswith("TCGA-") else "experimental_strategy"
    )
    filters = {"op": "in", "content": {"field": field, "value": [query]}}
    payload = _get_json(
        "https://api.gdc.cancer.gov/files",
        params={
            "filters": json.dumps(filters, separators=(",", ":")),
            "fields": "file_id,file_name,data_type,data_format,experimental_strategy,access,cases.project.project_id",
            "size": max(1, min(limit, 100)),
        },
    )
    hits = payload.get("data", {}).get("hits", [])
    return [
        {
            "file_id": item.get("file_id"),
            "file_name": item.get("file_name"),
            "data_type": item.get("data_type"),
            "data_format": item.get("data_format"),
            "experimental_strategy": item.get("experimental_strategy"),
            "access": item.get("access"),
            "projects": sorted(
                {
                    case.get("project", {}).get("project_id")
                    for case in item.get("cases", [])
                    if case.get("project", {}).get("project_id")
                }
            ),
            "verification_status": "candidate_unverified",
        }
        for item in hits
    ]


def discover_geo(query: str, limit: int = 5) -> list[dict[str, Any]]:
    search = _get_json(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        params={"db": "gds", "term": query, "retmax": max(1, min(limit, 100)), "retmode": "json"},
    )
    identifiers = search.get("esearchresult", {}).get("idlist", [])
    if not identifiers:
        return []
    summary = _get_json(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
        params={"db": "gds", "id": ",".join(identifiers), "retmode": "json"},
    )
    result = summary.get("result", {})
    records = []
    for identifier in identifiers:
        item = result.get(identifier, {})
        records.append(
            {
                "uid": identifier,
                "accession": item.get("accession"),
                "title": item.get("title"),
                "summary": item.get("summary"),
                "taxon": item.get("taxon"),
                "sample_count": item.get("n_samples"),
                "publication_date": item.get("pdat"),
                "verification_status": "candidate_unverified",
            }
        )
    return records
