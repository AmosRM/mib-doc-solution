from __future__ import annotations

from pathlib import Path


def discover_pdfs(input_dir: str | Path) -> list[Path]:
    """Return PDF paths in deterministic lexicographic order by filename."""
    root = Path(input_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"input directory does not exist: {root}")

    pdfs = [path for path in root.iterdir() if path.is_file() and path.suffix.lower() == ".pdf"]
    return sorted(pdfs, key=lambda path: path.name.casefold())
