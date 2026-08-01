#!/usr/bin/env python3
"""Render a compact human-readable acceptance report from R0 artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    counts: dict[str, int] = {}
    for row in manifest:
        counts[row["category"]] = counts.get(row["category"], 0) + 1
    overall = summary["metrics"]["overall"]
    runtime = summary["runtime"]
    text = "\n".join(
        [
            "# Risk OCR v4 R0 acceptance report",
            "",
            f"Manifest rows: {len(manifest)}",
            f"Manifest taxonomy: {json.dumps(dict(sorted(counts.items())), sort_keys=True)}",
            f"Production agreement exact cases: {overall['production_exact']}/{overall['cases']}",
            f"Supported-value exact cases: {overall['supported_exact']}/{overall['cases']}",
            f"Oracle exact cases (diagnostic only): {overall['oracle_exact']}/{overall['cases']}",
            f"Production false-clean cases: {overall['false_clean_count']}",
            f"OCR calls: {runtime['ocr_calls']}",
            f"Full-OCR pages: {runtime['full_ocr_pages']}",
            f"Mean/P50/P95 reading ms: {runtime['mean_elapsed_ms']:.3f}/{runtime['p50_elapsed_ms']}/{runtime['p95_elapsed_ms']}",
            f"Total wall seconds: {runtime['total_wall_seconds']:.3f}",
            "",
            "Routing/recognition/agreement interpretation:",
            "- Routing is measured by whether any all-page oracle reading recovers the truth value.",
            "- Recognition is measured by the oracle gap after all pages and variants are read.",
            "- Agreement is measured by the production and supported-value gaps versus the oracle.",
            "- The oracle is truth-aware analysis only and is not a shippable rule.",
        ]
    ) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
