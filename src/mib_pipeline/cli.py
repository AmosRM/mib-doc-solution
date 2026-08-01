from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from mib_pipeline.pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mib-pipeline",
        description="Process MIB case-packet PDFs into schema-valid predictions.jsonl",
    )
    parser.add_argument("input_pdf_dir", type=Path, help="Directory containing input PDFs")
    parser.add_argument("output_predictions_path", type=Path, help="Output predictions JSONL path")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (stderr)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Parallel PDF workers (default: MIB_WORKERS or 1)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    if not args.input_pdf_dir.is_dir():
        parser.error(f"input_pdf_dir is not a directory: {args.input_pdf_dir}")

    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be at least 1")

    return run_pipeline(
        args.input_pdf_dir,
        args.output_predictions_path,
        workers=args.workers,
    )


if __name__ == "__main__":
    raise SystemExit(main())
