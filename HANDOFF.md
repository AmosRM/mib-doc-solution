# MIB Pipeline — Current Handoff

Last updated: 2026-08-01

## Goal and constraints

Build a deterministic, offline, CPU-only PDF pipeline for the MIB document
challenge. The submitted container receives a PDF directory and an output JSONL
path. Runtime is limited to 4 CPUs, 8 GiB RAM, no network, and a read-only root
filesystem.

The scoring cost is asymmetric: an unsafe `APPROVED` is much worse than
`NEEDS_REVIEW`. The pipeline therefore prefers review when decisive evidence is
missing or conflicting.

## What is implemented

1. PyMuPDF extracts visible native text with coordinates.
2. Tesseract is invoked for pages routed to OCR.
3. Extraction produces provenance-bearing field candidates.
4. Regex handles stable structured tokens such as case IDs, sponsor IDs, and
   visa classes.
5. Geometry-based label-to-value pairing handles form fields whose PDF reading
   order is incorrect.
6. Evidence precedence resolves candidates and preserves conflicts.
7. Deterministic rules produce `APPROVED`, `DENIED`, or `NEEDS_REVIEW`.
8. An uncertainty guard prevents approval when critical evidence is unresolved.
9. Output is written atomically as schema-valid JSONL.
10. The complete pipeline runs in the challenge's restricted Docker contract.
11. Visible `Manual Adjudicator Note` findings are extracted as separate,
    provenance-bearing packet-level evidence and outrank lower-tier field rules.
12. Risk flags are recovered from word-level OCR using constrained biometric-page
    context and the closed public flag vocabulary.
13. Residual approval is blocked by explicit unreadable critical fields,
    unresolved low-confidence sponsor-letter pages, and potentially stale
    non-diplomatic arrival dates.
14. Fee receipts are interpreted from visible status, amount, and waiver code
    together; crossed/obscured status cells no longer outrank receipt context.
15. A hard unpaid-fee denial requires a visible, case-linked fee receipt or an
    exact visible manual finding.
16. Degraded image-only fee receipts require a fuzzy receipt header, two
    matching visible case IDs, and a paid/unpaid status; targeted red-channel
    OCR vetoes `SAMPLE DENIAL` watermarks before this lower-confidence path can
    affect adjudication.
17. Development acceptance runs may set `MIB_WORKERS` and use larger Docker
    CPU/RAM limits to process PDFs in parallel. Do not require a slow
    single-worker official-contract run after every accepted change. Recheck
    the official 4-CPU/8-GiB contract with `MIB_WORKERS` unset at release
    checkpoints and before final submission.
18. Damaged declared-purpose rows reconstruct horizontally split labels and
    adjacent value words only against the closed purpose vocabulary. Spatial
    OCR purpose evidence may improve extraction, but cannot by itself enable a
    residual automatic approval.
19. Exact visible packet-receipt dates are accepted only when the page contains
    no case ID other than the active case. In their absence, the public snapshot
    date remains the fallback. A hard stale-arrival denial additionally requires
    trusted native visa and arrival evidence; OCR-only visa evidence remains
    review-safe.
20. Low-native pages whose default OCR contains bounded manual-note or
    approval-reason fragments receive adjudication-only 240-DPI sparse and
    top-region OCR variants. Variant readings stay isolated from generic field
    extraction and from one another. Bounded closed-vocabulary findings require
    active-case linkage; decorative `SAMPLE DENIAL` text no longer invalidates
    an otherwise visible manual note.

## Important decisions

- **PyMuPDF is the production baseline.** LiteParse remains behind an optional
  adapter, but it is not installed in Docker because packaging it must not block
  a valid submission. Do not make adjudication depend on LiteParse objects.
- **Do not use a local or hosted LLM in the submitted runtime.** The challenge
  prohibits LLM/VLM-style runtime solutions, requires no network, and rewards
  deterministic extraction.
- **Use geometry for form values, not reading order.** Many PDFs place the value
  slightly above its label in internal reading order, which previously shifted
  applicant/species/home-world values by one row.
- **Keep regex ownership of visa and sponsor fields.** Moving these stable,
  constrained tokens into the spatial resolver caused measured regressions.
- **One text span may supply only one spatial field.** This prevents one value
  from being reused across neighboring labels.
- **Prefer native PDF text over duplicate OCR text.** OCR is lower-trust support,
  not an equal replacement when usable native text exists.
- **Merge multiline labels only when the combined text is a known alias.** This
  supports `Fee` + `Status` and `Arrival` + `Date` without joining unrelated rows.
- **Optimize false approvals before approval recall.** Re-enable approvals only
  when fee, arrival, visa, and risk evidence are resolved safely.
- **Treat visible manual findings as packet-level evidence.** Preserve the
  established exact path. Newly tolerant findings use isolated OCR variants,
  bounded closed-vocabulary decisions, active-case linkage, and either a
    recognizable manual header/reason or an exact `Finding` anchor. Generic
    decision words, barcode instructions, answer keys, and the decorative
    `SAMPLE DENIAL` text remain non-decisive.
21. Visible denied manual notes can establish packet-wide revoked-sponsor
    policy facts. Native readings are sufficient; OCR-only facts require exact
    four-digit agreement across at least two isolated OCR variants. The
    resulting corpus registry is applied only to existing review decisions
    with a resolved non-`DIP-1` visa and a case-linked sponsor supported by
    native text or exact agreement on two packet pages. Approvals, unresolved
    fields, diplomatic packets, and all manual-finding states are immutable.
22. Case-ID conflicts may resolve from repeated visible packet footers only
    when exactly one identifier has `Packet MIB-###### / page N` evidence on at
    least two distinct pages and each printed page number matches the physical
    page. Competing repeated footer identities fail closed. This recovered 13
    validation packets that otherwise conflicted with a one-page form ID,
    without using filenames, manifests, or a special-case identifier.
23. Bounded emission-only field repairs recover `applicant_name` from the
    registry row and fill `visa_class` from the sponsor attestation clause,
    using visible native text only. They run after adjudication is final.
24. Status-aware emission-only imputation fills only unresolved placeholders
    for five independently measured fields after discovered-policy decisions,
    confidence calibration, and visible-evidence repairs. It is enabled by
    default behind `MIB_ENABLE_STATUS_AWARE_IMPUTATION=0` opt-out; it never
    changes adjudication, confidence, evidence, or risk flags.

- **Repairs are emission-only.** A repair improves the extracted row after the
  decision is fixed. It never feeds adjudication, so it cannot manufacture,
  remove, or soften an approval or denial. Revisit this only with measured
  evidence, and never to unlock an approval.
- **The registry outranks the intake form for identity.** The intake form
  carries a name-swap trap; a unique `Registry Name` row is authoritative and
  may override an already-resolved applicant name.
- **Absent evidence is not an extraction deficit.** Before optimizing a field,
  measure whether the evidence exists in the packet at all. Public labels do
  not mark unrecoverable fields, so raw public accuracy overstates the
  addressable gap. See the rejected fee push below.
- **Damaged decisive pages create uncertainty, not learned case rules.** The
  unreadable sponsor-letter guard routes residual approval to review; it does
  not add a sponsor to a global revocation list.
- **Interpret fee receipts as a document, not a single cell.** A valid
  `DIP-WAIVER` resolves to `waived`; a positive payment can supersede a struck
  or obscured status; a hard `FEE_UNPAID` denial requires case-linked receipt
  provenance.
- **Fuzzy risk recovery requires strong biometric context.** A damaged flag is
  accepted only when the same OCR source contains multiple biometric-form
  markers and the value has a unique match in the closed public vocabulary.
  Registry embargo text, damaged manual-note prose, and missing risk panels do
  not manufacture risk flags.
- **Purpose OCR is extraction evidence, not sole approval evidence.** Adjacent
  visible words may be reconstructed with bounded per-word OCR tolerance, but
  a purpose supported only by spatial Tesseract evidence routes residual
  approval to review. Native evidence and exact manual findings retain their
  established precedence.
- **Staleness denial requires native provenance.** The public 180-day rule may
  turn review into denial only when both the chosen visa and arrival date come
  from sufficiently trusted visible native text. Exact manual findings still
  outrank the rule, and `DIP-1` remains exception-eligible.
- **Learn policy facts from visible evidence, not labels or packet identity.**
  Revocation discovery uses only case-linked denied manual-note reasons. It
  does not consult filenames, case IDs, truth labels, or generation patterns.
  Application is denial-only and uses stricter sponsor provenance than ordinary
  extraction.

## Latest measured result

The accepted post-PR-#51 release scores **117.361739** on all 1,000 labeled
training PDFs, up **1.825556** from the frozen 115.536183 baseline. Components
are 40.496667 extraction, 60.940000 classification, and 15.925072 calibration.
Catastrophic false approvals remain zero.

The status-aware emission candidate changes exactly 1,202 cells: 400
`fee_status`, 183 `visa_class`, 246 `declared_purpose`, 218 `home_world`, and
155 `species_code`. It fixes 406 cells and breaks 13 fee cells. Applicant name,
sponsor ID, arrival date, and risk flags are byte-identical. Resolved values,
including resolved literal `fee_status=unknown`, and visible-evidence repairs
are not replaced. Adjudication, confidence, triggered rules, blocking
unknowns, contradictions, and confidence pathways are byte-identical on all
1,000 cases.

The earlier bounded-repair measurement that touched 105 `applicant_name` and
17 `visa_class` values is historical context from before this PR51 candidate;
it is not the final imputation diff. The current release comparison is the
five-field, 1,202-cell table above, with no decision or confidence changes.

The final 5,000-case validation run emitted 5,000 predictions and 5,000
diagnostics, passed `validate_submission.py --require-complete`, and had no
missing, extra, or duplicate IDs. It ran in 1,897.10 seconds with four
workers. Since validation has no labels, drift was measured by reversing each
diagnostic's recorded `previous_placeholder`: 3,325 cases and 8,158 cells
were imputed, only the five allowlisted fields changed, and decisions and
confidence remained unchanged. Exact hashes and placeholder counts are in
`reports/pr51_imputation_v1/P7_RELEASE_RECEIPT.md`.

Two repairs ship, both in `src/mib_pipeline/extraction/repair.py`:

- `applicant_name` from a unique `Registry Name` row, which overrides the
  resolver. The planetary registry is the authoritative identity record and the
  intake form carries a deliberate name-swap trap. A unique visible `Applicant:`
  or attestation name fills the field only when it is otherwise unset.
- `visa_class` from a unique `class <VISA> compliance` clause in the sponsor
  attestation letter. Fill-only, never an override, and `TRANSIT-7` is excluded
  so a repair can never introduce the hard-denial class. Measurement showed
  override and fill-only were identical (17/17, never touching an existing
  visa), so fill-only was taken as the safer equivalent.

Repairs read **visible native spans only**. Hidden and off-crop content is
already excluded by `pdf/visibility.py`, so a planted answer key cannot supply
a repaired value structurally rather than by keyword blacklist. OCR spans are
excluded so a noisy rendered reading cannot displace a value the resolver
already weighed. `nb.ordered_lines` keeps geometric lines separate in the
repair text: flattening them lets a greedy two-token name pattern run from one
row's value into the next row's label and produce a false unique match.

Ported-but-dead repairs were dropped rather than shipped unexercised: the
fee, arrival, sponsor, and purpose repairs from the same public source fired
zero times against our rows.

The final release passed the official 4-CPU/8-GiB contract with `MIB_WORKERS`
unset, `--network none`, `--read-only`, and a 2-GiB `/tmp`: 1,202.26 seconds
wall time, 1.202 seconds/PDF, well inside the 6 s/PDF budget. A four-worker
contract run completed in 357.07 seconds with byte-identical predictions. The
image is `mib-submission:pr51-imputation-v1`
(`sha256:c561c701e1afa433a88fd79ff04a95294e82dbbb1a90d006ebf87be9748ecfe2`,
115,731,362 bytes). Final artifact hashes are recorded in
`reports/pr51_imputation_v1/P7_RELEASE_RECEIPT.md`.

### Rejected: fee-status OCR recovery

A fee-extraction push was measured and abandoned before implementation. Of the
390 cases where we emit `fee_status: unknown` against a known label, **319 have
no fee evidence anywhere in the packet** — no receipt page, native or
rasterized. Only 54 have a detectable receipt header, **zero** contain the word
`Amount`, and only 17 contain any `$`/`809` token. Filtering to receipts with a
fuzzily legible status token leaves four cases, of which three would be correct
and one wrong: roughly **+0.009 extraction points**.

Of the 56 review cases that a fee-gated approval head would unlock, **51 have
no fee receipt page at all**. Their `paid` label exists only in generator truth.
`EVALUATION.md` states that fields with no visible evidence are marked
`unrecoverable` and removed from that case's extraction maximum, and public
`train_labels.csv` omits that column — so our measured 60.1% fee accuracy is a
floor against a denominator that includes unwinnable fields, not a real deficit.

Removing the fee requirement from an approval gate was also measured: it adds
four approvals, all wrong, and loses 0.28 classification points. The fee gate
earns its place and is not the binding constraint.

One real defect remains unfixed because it is not worth points: the exact
case-ID equality gate at `extraction/fee.py:277` discards an otherwise legible
receipt when OCR damages a single digit (`MaB-000034`, `MIB-c00217`).

### Prior result

The accepted E4/E5/E6 release scores **114.869516** on all 1,000 labeled
training PDFs, up **0.233225** from E1/E2/E3. Components are 38.004444
extraction, 60.940000 classification, and 15.925072 calibration. The exact
five-case diff contains two safer E4 hard-denial recoveries, one correct E5
approval recovery, and two truth-equal E6 fee fields. No previously correct
training approval or denial changed; catastrophic false approvals remain zero.

E4, E5, and E6 were evaluated independently before combination. The combined
5,000-case validation run produced all predictions and diagnostics with zero
errors or omissions and no new approvals. The final image is
`mib-submission:e456`
(`sha256:a80b7cfc0f0c6e0b0b24a46f46d5c087ed6fef201b9d0d0913eaccb4561572f5`).
See `reports/e456_next_v1/ACCEPTANCE_REPORT.md` for exact hashes, diffs,
rejected hypotheses, and separate artifacts.

The accepted E1/E2/E3 extraction release scores **114.636292** on all 1,000
labeled training PDFs, up **0.767417** from the revoked-sponsor baseline. Its
component scores are 37.995556 extraction, 60.790000 classification, and
15.850736 calibration. It has 91 correct approvals and zero catastrophic false
approvals.

E1 gives exact, native intake-form `Manual correction: sponsor is SPN-####`
evidence high-trust precedence only when the page is linked exclusively to the
active case. E2 and E3 add guarded dual-preprocessing OCR for unresolved
biometric risk and fee-receipt rows. Both require agreement across distinct
preprocessing families, exact active-case linkage, and no contradictory
evidence. Neither path overwrites resolved ordinary extraction, and the risk
path never turns missing evidence into `none`.

E1, E2, and E3 were measured independently before combination. Their score
deltas were +0.413539, +0.208972 versus E1, and +0.144906 versus E1,
respectively; every release retained zero catastrophic false approvals. The
combined full validation run emitted all 5,000 predictions and diagnostics
without errors. Its 19 decision changes were exclusively 4
`NEEDS_REVIEW -> APPROVED` and 15 `NEEDS_REVIEW -> DENIED`; no previous
approval or denial changed.

The final image is `mib-submission:e123`. The 62-case affected corpus is
byte-identical at one worker, eight workers, and inside the network-disabled
final image. See `reports/e123_extraction_v1/ACCEPTANCE_REPORT.md` for the exact
diffs, invariants, hashes, and separate evaluation artifacts.

The previous revoked-sponsor registry checkpoint completed a fast parallel Docker run and
official evaluation on all 1,000 labeled training PDFs:

| Metric | Initial | Spatial | Pre-fee | Risk | Purpose | Manual note | Current |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Total | 75.02 | 96.11 | 103.94 | 105.33 | 107.50 | 112.77 | **113.87** |
| Classification | 47.28 | 49.65 | 56.06 | 56.93 | 57.05 | 59.41 | **60.43** |
| Extraction | 15.87 | 34.58 | 34.88 | 35.20 | 37.22 | 37.67 | **37.67** |
| Calibration | 11.87 | 11.88 | 13.00 | 13.20 | 13.23 | 15.69 | **15.77** |
| Valid rows | 1,000/1,000 | 1,000/1,000 | 1,000/1,000 | 1,000/1,000 | 1,000/1,000 | 1,000/1,000 | 1,000/1,000 |

Field accuracy:

| Field | Initial | Spatial | Current |
| --- | ---: | ---: | ---: |
| applicant_name | 7.2% | 48.9% | **72.2%** |
| species_code | 0.9% | 82.7% | **82.7%** |
| home_world | 0.5% | 67.7% | **78.2%** |
| visa_class | 78.1% | 78.1% | **78.1%** |
| sponsor_id | 77.5% | 77.5% | **77.5%** |
| arrival_date | 0.8% | 77.5% | **77.5%** |
| declared_purpose | 2.9% | 59.4% | **75.3%** |
| risk_flags | 70.1% | 67.8% | **73.8%** |
| fee_status | 8.5% | 56.2% | **59.5%** |

The release checkpoint passed under the official 4-CPU/8-GiB single-worker
contract: 1.139 seconds/PDF mean, 2.037 seconds/PDF p95, 1,140 seconds wall
time, and byte-identical predictions versus fast-8. OCR was invoked on all
1,000 PDFs.

Adjudication mix is 88 `APPROVED`, 312 `DENIED`, and 600 `NEEDS_REVIEW`.
All 88 approvals are correct. Catastrophic false approvals remain **zero**.

The registry pass found five visible policy facts: the two applicable public
manual IDs (`SPN-0007`, `SPN-0139`) and three additional IDs
(`SPN-2718`, `SPN-7331`, `SPN-9090`). It changed 17 existing review decisions
to the correct denial, with no field changes and no other adjudication changes.
Five true denials with these sponsors remain review because their sponsor has
only one linked OCR page; this is an intentional provenance boundary. The
focused slice preserved every approval, `DIP-1` case, unresolved visa/sponsor,
manual finding, and already-denied control. See
`reports/revoked_sponsor_registry_v1/ACCEPTANCE_REPORT.md`.

### Safety fixes

- `MIB-000127`: page 3 contains a visible image-only manual adjudicator note:
  `Finding: DENIED` and `Reason: Revoked sponsor: SPN-2718`. The new
  adjudication-evidence channel resolves the OCR finding before residual rules.
- `MIB-000470`: its low-confidence image-only sponsor-letter page now blocks
  residual approval and routes the case to review. `SAMPLE DENIAL` remains
  ignored.
- `MIB-000335`: an intake-form `Arrival Date: UNREADABLE` marker now blocks a
  lower-tier registry date from enabling residual approval.
- `MIB-000605`: a potentially stale non-diplomatic arrival now routes to review
  when packet-specific receipt evidence is unavailable.
- Native fee receipts now resolve 452/452 training labels by combining status,
  amount, and waiver code. Constrained OCR handles observed damage such as
  `walved`, `unpatd`, `Stotus`, and `Stetua` only inside receipt context.
- Damaged manual-note lines are reconstructed geometrically while retaining the
  exact heading and `Finding:` requirements.

The latest risk slice recovered 20 exact labels plus one correct partial label.
Six truly denied cases moved from review to denial, with no approval changes.
Across the full training set, risk accuracy improved from 71.1% to 73.1%, and
the missed-hard-denial failure tag fell from 80 to 74 cases.

The follow-up damaged-layout pass added fuzzy recovery for two-word OCR damage
to `Observed flags` and reduced the value threshold while retaining the closed
vocabulary, unique-match margin, and same-source biometric-context gate. It
changed exactly seven full-corpus predictions, all correctly, raising risk
accuracy from 73.1% to 73.8%. `MIB-000376` moved from review to the correct hard
denial; the other adjudications stayed unchanged.

The applicant-layout pass joins exactly two adjacent OCR name fragments only
when they sit on the same line to the right of a visible `Applicant` label.
It recovered 152 exact names with no loss among previously correct names,
raising applicant accuracy from 48.9% to 64.1%. Adjudications were unchanged.

The home-world pass reconstructs horizontally split `Home World` labels and
joins adjacent value fragments only when they resolve to the closed world
vocabulary. Multiword worlds require multiword visible evidence. It recovered
105 exact values with no loss among previously correct values, raising
home-world accuracy from 67.7% to 78.2%. No other output field changed.

The declared-purpose pass reconstructs horizontally split `Declared Purpose`
labels and adjacent OCR value fragments against the closed purpose vocabulary.
Two-word fuzzy recovery requires two visible words and a bounded per-word
match; lone fragments cannot expand into a multiword purpose. It recovered 159
exact values with no loss among previously correct values, raising purpose
accuracy from 59.4% to 75.3%. No other extracted field changed. A dedicated
guard keeps OCR-only purpose recovery from enabling residual approval, so
classification points remained 57.05 and catastrophic false approvals remained
zero.

The date-policy pass scanned all 1,000 native packets and the 28-case stale
slice under OCR. No visible packet-receipt-date field exists in the training
corpus, so the exact case-linked extractor emitted no training evidence and the
public 2026-07-07 snapshot remains the fallback. The accepted hard rule requires
native visa and arrival provenance before applying the public 180-day limit.
It changed exactly 12 cases from review to their correct denial, with no other
prediction changes. Classification rose from 57.05 to 57.77, calibration rose
from 13.23 to 13.36, and catastrophic false approvals remained zero. The
damaged true `DIP-1` case stayed in review because its conflicting visa evidence
was OCR-only.

The image-only fee slice visually audited all fee-like OCR failures and tested
alternate sparse OCR modes. Most remaining missing fee panels contain no
recoverable fee evidence. The accepted rule recovered exactly one case:
`MIB-000478` changed from `unknown`/`NEEDS_REVIEW` to the correct
`unpaid`/`DENIED`. The full-corpus diff contained no other changes. Faint red
`SAMPLE DENIAL` overlays are detected separately and cannot authorize this
degraded status-only path.

The active-applicant pass resolves the packet case first, attaches page-local
case provenance, and excludes only applicant candidates explicitly linked to a
different visible case. Generic linking does not override fee-receipt-specific
provenance. Exact manual applicant corrections outrank stale intake values, and
biometric names outrank intake names when the biometric slip visibly reports
`identity_conflict`. One-word OCR fragments and archived adjacent applicants
cannot become output names. The full-corpus diff produced 81 additional exact
names with zero losses among previously correct names, raising applicant
accuracy from 64.1% to 72.2%. No adjudication or non-applicant output field
changed. Extraction rose from 37.22 to 37.67 and total score from 108.35 to
108.79; catastrophic false approvals remained zero.

The critical-span pixel pass renders only pages carrying native applicant
candidates or native manual-adjudication tokens at 144 DPI. A decisive native
span becomes untrusted when its bounding box has no meaningful rendered tonal
separation, catching text that remains extractable in the PDF object layer but
was covered by a later opaque overlay. OCR candidates are not rechecked because
they already originate from rendered pixels. Adversarial fixtures verify that
covered applicant names and manual findings cannot resolve, while visible
equivalents retain trust. On all 1,000 training packets it checked 895 applicant
candidates and 447 adjudication tokens with zero rejections and zero render
failures. Predictions were byte-identical to the 108.79 active-linking run, so
this is an accepted safety improvement with no training-score change.

The confidence audit grouped outcomes by stable decision pathway rather than
individual case or damage layout. Five-fold splits by case number reduced
held-out Brier loss from 0.1663 to 0.1188. The accepted bounded map uses 0.99
for exact manual findings, 0.97 for approvals and non-manual denials, 0.85 for
review-flag decisions, 0.30 for uncertainty reviews, 0.20 for safe-default
reviews, and 0.15 for approval-guard reviews. The full run changed confidence
only: Brier improved to 0.1175, calibration rose from 13.35 to 15.30, and total
score rose from 108.79 to 110.74. Extraction, adjudication, and catastrophic
false approvals were unchanged.

Latest verification completed:

- 120 tests pass.
- The official 4-CPU/8-GiB single-worker training checkpoint produced
  1,000/1,000 rows, no errors, 113.87/150, and zero catastrophic false
  approvals.
- Official and fast-8 training predictions are byte-identical:
  `c85afcea5c96bbad86c5e8fc6feb797140b3a92d211a1c380fc6a67c063527c0`.
- The final validation run produced 5,000 unique manifest-matching rows with no
  missing, extra, duplicate, omitted, or errored cases.
- All 4,987 validation predictions emitted before the footer fix remained
  identical. Exactly the 13 formerly omitted packets were added.
- The 13-case repaired slice is byte-identical at one and eight workers and
  matches the full validation run.
- `git diff --check` is clean.

## Latest artifacts

The authoritative current release artifacts are under:

```text
reports/pr51_imputation_v1/
```

The final 1,000-case artifacts are under `official_train/`; the deterministic
four-worker comparison is under `parallel_train/`; the audit, candidate
receipts, P4/P5/P6 gates, and release receipt are in the directory root.

Read `ACCEPTANCE_REPORT.md`, `train/evaluation.json`,
`train/run_diagnostics.jsonl`, `train/predictions.jsonl`,
`validation/run_diagnostics.jsonl`, and `validation/predictions.jsonl`.
The prior 108.79 safety
artifacts remain under `reports/pixel_visibility_train_v1/` and
`reports/active_linking_train_v1/`, the 108.35 artifacts under
`reports/date_policy_train_v1/`, the 107.50 artifacts under
`reports/purpose_train_v1/`, the 106.98 artifacts under
`reports/home_world_train_v1/`, the 106.40 artifacts under
`reports/applicant_train_v1/`, the 105.56 artifacts under
`reports/risk_train_v3/`, the 105.41 artifacts under
`reports/fee_image_train/`, the 105.33 artifacts under `reports/risk_train_v2/`,
and the 104.72 artifacts under
`reports/fee_train_v3/`, the 103.94 artifacts under
`reports/final_train/`, the 96.11 spatial artifacts under
`reports/spatial_train/`, and the original 75.02 artifacts under
`reports/baseline_train/`.

## Recommended next work

1. Prepare the final technical memo and submission archive from the accepted
   image and checksums.
2. Revisit fee recovery only if a new evidence source or layout family is
   identified; current alternate OCR did not recover the remaining absent
   panels.
3. Optimize the OCR router later. OCR currently runs on 100% of PDFs, but
   runtime is comfortably inside the limit and image-only denial evidence
   depends on it. Do not trade safety recall for speed prematurely.
4. Perform a clean-machine image rebuild and image-size check before upload.

For development acceptance, use the high-resource Docker command in `README.md`
and set `MIB_WORKERS` to a value no larger than the allocated CPU count. This
is a development configuration, not the final submission configuration.
Reserve the slower official-limit single-worker run for release checkpoints
and final submission.
Parallel mode caps Tesseract at one OpenMP thread per worker; removing that cap
causes severe oversubscription and can make high-worker runs slower.
The measured 155-case regression run fell from about 185 seconds serial to
35 seconds with 8 workers in a 10-CPU/16-GiB development container. Predictions
were byte-identical, diagnostic ordering was unchanged, and there were no
errors or omissions.

## Files to read first

- `HANDOFF.md` — current state and decisions.
- `README.md` — setup and runtime commands.
- `MEMO.md` — final results, failure modes, and disclosures.
- `ATTRIBUTION.md` — ported code, borrowed ideas, and licences.
- `src/mib_pipeline/extraction/spatial.py` — geometry-based extraction.
- `src/mib_pipeline/extraction/baseline.py` — regex and candidate generation.
- `src/mib_pipeline/evidence/resolve.py` — evidence conflict resolution.
- `src/mib_pipeline/adjudication/engine.py` — decision rules.
- `src/mib_pipeline/adjudication/uncertainty.py` — packet-level safety checks.
- `src/mib_pipeline/extraction/imputation.py` — emission-only schema imputation.

Run-by-run evidence lives under `reports/`, which is deliberately excluded
from the published repository; the numbers it supports are reproduced in
`MEMO.md`.
- `reports/date_policy_train_v1/BASELINE_REPORT.md` — prior 108.35 report.
- `reports/purpose_train_v1/BASELINE_REPORT.md` — prior 107.50 report.
- `reports/home_world_train_v1/BASELINE_REPORT.md` — prior 106.98 report.
- `reports/fee_image_train/BASELINE_REPORT.md` — prior 105.41 report.
- `reports/risk_train_v2/BASELINE_REPORT.md` — prior 105.33 report.
- `reports/fee_train_v3/BASELINE_REPORT.md` — prior 104.72 report.
- `reports/final_train/BASELINE_REPORT.md` — prior 103.94 report.
- `reports/spatial_train/BASELINE_REPORT.md` — prior 96.11 report.
- `reports/baseline_train/BASELINE_REPORT.md` — original 75.02 report.

## Handoff rule for future models

Read this file, inspect the latest evaluation artifacts, and make one measured
change at a time. Use a small Docker regression sample first, then the full
1,000-case evaluator. Preserve zero catastrophic false approvals and the 75
currently correct approvals.
