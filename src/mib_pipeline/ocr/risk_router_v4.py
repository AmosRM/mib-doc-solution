"""Deterministic page routing primitives for the Risk OCR v4 experiment."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RiskOCRRoute:
    """A truth-independent set of pages for the full risk OCR ensemble."""

    name: str
    pages: tuple[int, ...]
    screened_pages: int


def route_all_pages(*, page_count: int) -> RiskOCRRoute:
    """Route A: render every page for the full measured ensemble."""
    if page_count < 0:
        raise ValueError("page_count must be non-negative")
    return RiskOCRRoute(
        name="all-pages-full",
        pages=tuple(range(page_count)),
        screened_pages=0,
    )


def route_context_pages(*, page_count: int, context_pages: set[int]) -> RiskOCRRoute:
    """A conservative Route B first stage using only existing visible context.

    This helper deliberately does not infer pages from case IDs, filenames, or
    benchmark labels.  It is kept separate from Route A until a cheap visual
    screen has been benchmarked and shown not to lose recall.
    """
    if page_count < 0:
        raise ValueError("page_count must be non-negative")
    pages = tuple(sorted(page for page in context_pages if 0 <= page < page_count))
    return RiskOCRRoute(name="context-pages", pages=pages, screened_pages=0)
