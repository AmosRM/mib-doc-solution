# Attribution

This solution is original work except where recorded below. The challenge
README permits reuse of public solution code and ideas when the licence allows
it and the source is clearly attributed.

## strobl/mib-doc-solution (MIT)

- Source: <https://github.com/strobl/mib-doc-solution>
- Commit read: `8150b72105fa838d79861bfd9a7d2831aa2dbc57` (2026-07-28, the head of
  that repository's PR #4)
- File read: `mib_pipeline/score_heads.py`
- Licence: MIT, retained at
  `third_party_licenses/strobl-mib-doc-solution/LICENSE`

That repository is a fork of the challenge repository and its `LICENSE` carries
`Copyright (c) 2026 8090, Inc.`. `score_heads.py` is headed "Arjun-owned
recovery layers on the render-first stack", and the upstream repository vendors
a separate MIT notice for that work; we retain a copy at
`third_party_licenses/strobl-mib-doc-solution/LICENSE-Arjun-upstream`
(`Copyright (c) 2026 arjunkshah12345-hash`) so the full provenance chain travels
with this repository.

### What we took

`src/mib_pipeline/extraction/repair.py` is derived from
`apply_visible_field_repairs` in `score_heads.py`. Two rules and their regex
shapes come from that function:

1. recovering `applicant_name` from a unique `Registry Name` row, and
2. recovering `visa_class` from a unique `responsibility for class <VISA>
   compliance` clause in the sponsor attestation letter.

No code was copied verbatim. The module was reimplemented against this
repository's span, visibility, and normalisation model, and deviates
deliberately:

- Repair text is built from **visible native spans** using this repository's
  `pdf/visibility.py`, rather than the upstream keyword blacklist over
  `pdftotext` output. Hidden and off-crop content is excluded structurally.
- The visa repair is **fill-only** and excludes `TRANSIT-7`; upstream allows an
  override.
- Repairs are **emission-only** and run after adjudication is final, so they
  cannot influence a decision. Upstream feeds repaired values into a later
  approval head.
- `baseline.ordered_lines` preserves geometric line breaks, because the
  upstream two-token name pattern is only safe on `pdftotext -layout` output and
  over-matches on whitespace-collapsed text.

Upstream's fee, arrival, sponsor, and purpose repairs were evaluated against
this corpus, fired zero times, and were not ported.

### What we did not take

- The layout-consensus approval head and its fitted `visa/purpose/page-signature`
  trap tables. These were measured against this pipeline and rejected; see
  `HANDOFF.md`.
- The answer-key transcription channel present in some public entries. This
  runtime never reads hidden text, off-crop text, or planted answer keys for any
  field or decision.
- Any participant's validation predictions.

## arthurmichel00/mib-doc-solution (MIT)

- Source: challenge pull request #51 and the solution repository it links,
  <https://github.com/arthurmichel00/mib-doc-solution>
- Files read: `MEMO.md`, `LEVERS.md`, `APPENDIX.md`. **No source file from that
  repository was read, copied, or adapted.**
- Licence: MIT for that author's own code; the borrowed material here is prose
  and measurement, not code.

### What we took

An **idea and two measurements**, both disclosed in that entry's own documents:

1. The observation that the organiser's `evaluate.py` scores a wrong value and
   a blank identically, so emitting a corpus-mode fallback for a field that
   could not be read is free expected value — provided the imputed value is
   quarantined from the decision layer. This motivated
   `src/mib_pipeline/extraction/imputation.py`.
2. That entry's `LEVERS.md` records fee inference from document absence as a
   measured dead end (their 381 no-receipt cases split 263 paid / 89 waived /
   14 unpaid / 15 unknown, so plain mode wins). We did not re-run that
   experiment, and we ship plain mode rather than absence-conditioned fee.

The implementation is entirely ours. The five imputed fields, their priors,
the status-aware placeholder test, the emission-only ordering after
adjudication, and the `MIB_ENABLE_STATUS_AWARE_IMPUTATION` gate were derived
and measured independently against this pipeline's own public-train run, with
per-field gates recorded in `reports/pr51_imputation_v1/`. The
quarantine property was already established here by
`src/mib_pipeline/extraction/repair.py`, which predates reading that entry.

### What we did not take

- Any code, model artefact, or prediction file from that repository.
- Its OCR ensemble, RapidOCR/PP-OCR fallback, preprocessing escalation, CRNN
  recogniser, strip-weld, or note-matching layers.
- Its expected-value argmax decision rule or its calibration table.

## Third-party runtime dependencies

Declared in `pyproject.toml` and installed into the container image:

| Package | Version | Licence |
| --- | --- | --- |
| PyMuPDF | 1.26.3 | AGPL-3.0 (or commercial) |
| pytesseract | 0.3.13 | Apache-2.0 |
| Pillow | 11.3.0 | MIT-CMU |
| rapidfuzz | 3.13.0 | MIT |
| Tesseract OCR (apt, image) | 5.3.0 | Apache-2.0 |

**PyMuPDF is AGPL-3.0.** This solution's full source is published in the public
repository linked from `SUBMISSION.md`, which is what the AGPL requires of a
conveyed work. Anyone redistributing this image must keep that source available.
Note this before swapping PyMuPDF for a permissively licensed renderer or
relicensing the project. This repository's own code is MIT (`LICENSE`); the
interaction between the two is set out in `NOTICE.md`.

No model artefacts are vendored, so the 250 MiB per-artefact and 1 GiB total
model limits in `EVALUATION.md` do not apply.
