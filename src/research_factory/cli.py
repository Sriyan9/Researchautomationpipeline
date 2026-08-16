"""Command-line interface."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .audit import audit_run
from .controller import pipeline_status, run_demo
from .discovery import discover_gdc, discover_geo, search_crossref


def _print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="research-factory",
        description="Gated, reproducible research-pipeline MVP",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)
    demo = subcommands.add_parser("demo", help="run the offline deterministic synthetic demo")
    demo.add_argument("--output", type=Path, required=True, help="new run directory")
    demo.add_argument("--force", action="store_true", help="replace an existing marked demo run")
    demo.add_argument(
        "--skip-reproduction", action="store_true", help="skip the clean deterministic replay"
    )
    status = subcommands.add_parser("status", help="show run-stage status")
    status.add_argument("run_dir", type=Path)
    audit = subcommands.add_parser("audit", help="independently re-audit an existing run")
    audit.add_argument("run_dir", type=Path)
    literature = subcommands.add_parser("search-literature", help="query live Crossref metadata")
    literature.add_argument("query")
    literature.add_argument("--limit", type=int, default=5)
    gdc = subcommands.add_parser("discover-gdc", help="query live public GDC file metadata")
    gdc.add_argument("query", help="a project ID such as TCGA-BRCA or experimental strategy")
    gdc.add_argument("--limit", type=int, default=5)
    geo = subcommands.add_parser("discover-geo", help="query live GEO metadata through NCBI")
    geo.add_argument("query")
    geo.add_argument("--limit", type=int, default=5)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        result = run_demo(
            args.output,
            force=args.force,
            verify_reproducibility=not args.skip_reproduction,
        )
    elif args.command == "status":
        result = pipeline_status(args.run_dir)
    elif args.command == "audit":
        result = audit_run(args.run_dir)
    elif args.command == "search-literature":
        result = search_crossref(args.query, args.limit)
    elif args.command == "discover-gdc":
        result = discover_gdc(args.query, args.limit)
    elif args.command == "discover-geo":
        result = discover_geo(args.query, args.limit)
    else:  # pragma: no cover - argparse enforces the command choices
        raise AssertionError(args.command)
    _print_json(result)


if __name__ == "__main__":
    main()
