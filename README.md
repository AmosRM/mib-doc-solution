# MIB Doc Challenge Solution

Offline, CPU-only document pipeline for the MIB Doc Challenge.

```bash
docker build -t mib-submission .
docker run --rm \
  --network none \
  --cpus 4 \
  --memory 8g \
  --pids-limit 512 \
  --read-only \
  --tmpfs /tmp:rw,nosuid,nodev,size=2g \
  --mount type=bind,src=/path/to/pdfs,dst=/input,readonly \
  --mount type=bind,src=/path/to/output,dst=/output \
  mib-submission /input /output/predictions.jsonl
```

Local development:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
python -m mib_pipeline.cli /path/to/pdfs /tmp/predictions.jsonl
```

For faster local experiments, allocate more Docker Desktop resources and run
multiple independent PDF workers:

```bash
docker run --rm \
  --network none \
  --cpus 10 \
  --memory 16g \
  --read-only \
  --tmpfs /tmp:rw,nosuid,nodev,size=2g \
  -e MIB_WORKERS=8 \
  --mount type=bind,src=/path/to/pdfs,dst=/input,readonly \
  --mount type=bind,src=/path/to/output,dst=/output \
  mib-submission /input /output/predictions.jsonl
```

`MIB_WORKERS` defaults to `1`, preserving the measured submission behavior.
Parallel mode automatically limits Tesseract to one OpenMP thread per worker
to avoid CPU oversubscription.
Use parallel workers for focused and full-corpus development acceptance runs.
Do not rerun every accepted change in the slower single-worker configuration.
Instead, revalidate with the official 4-CPU/8-GiB limits and without
`MIB_WORKERS` at release checkpoints and before final submission.

On the 155-case fee regression corpus, 8 workers with a 10-CPU/16-GiB
development container reduced wall time from about 185 seconds to 35 seconds
(roughly 5×) while producing byte-identical predictions.

## Architecture (vertical slice)

1. Deterministic PDF discovery
2. Spatial text extraction via a replaceable adapter (PyMuPDF by default; LiteParse optional)
3. Selective Tesseract OCR when native visible text is insufficient
4. Anchor/regex field candidates with provenance
5. Geometry-based form, biometric risk, fee-receipt, and active-applicant extraction
6. Rendered-pixel verification for decisive native applicant and manual-finding spans
7. Packet-level manual adjudication evidence with public precedence
8. Provenance-gated unpaid-fee denials and conservative approval guards
9. Corpus-visible revoked-sponsor policy discovery with strict application gates
10. Schema-valid atomic JSONL output

## Current measured result

The final release scored **117.361739 / 150** on all 1,000 labelled training
PDFs using the organiser's evaluator:

- Classification: 60.940000 / 80
- Extraction: 40.496667 / 50
- Calibration: 15.925072 / 20
- Valid rows: 1,000 / 1,000
- Catastrophic false approvals: 0
- True `NEEDS_REVIEW` recall: 280 / 280

This is an in-sample public-training result, not an estimate of private-test
performance.

The release passed the official offline 4-CPU/8-GiB, single-worker contract in
1,202.26 seconds: **1.202 seconds/PDF** against the 6-second budget. A
four-worker contract run completed in 357.07 seconds with byte-identical
predictions. The image was 115,731,362 bytes.

The same release produced the validation submission: 5,000 unique,
manifest-matching records with no missing, extra, duplicate, or invalid rows.
The submission prediction SHA-256 is
`b333b63c56f64eace1708f42b787954ef9a2df6135829e1ad1fdce38679dfd75`.
Detailed design, safety decisions, and measured negative results are recorded
in `HANDOFF.md` and `MEMO.md`.

## LiteParse packaging note

LiteParse (`pip install liteparse`) is preferred for spatial extraction, but Linux/Python
wheel availability can block Docker builds. This baseline therefore:

- exposes `mib_pipeline.pdf.liteparse_adapter` behind a stable `TextSpan` interface
- uses PyMuPDF as the default runtime extractor
- keeps LiteParse as an optional extra (`pip install -e ".[liteparse]"`)

Do not couple adjudication logic to LiteParse response objects.

## Dataset and training evaluation

The bulk PDF archives are intentionally excluded from Git. To prepare a fresh
checkout and score against the official evaluator:

```bash
# From _challenge/, download and verify:
# https://huggingface.co/datasets/arjun-krishna1/mib-doc-challenge-data
# File: mib-doc-challenge-public-data-v2026-07-07.zip
# SHA-256: a9bb8c1bbf51346ebf49c2e3e1acdb7a5d6cd0760162767b0d133c7b7200f3c4

unzip mib-doc-challenge-public-data-v2026-07-07.zip -d _challenge/
# Expect: _challenge/data/train/*.pdf and _challenge/data/validation/*.pdf

docker run --rm --network none \
  --cpus 4 --memory 8g --pids-limit 512 --read-only \
  --tmpfs /tmp:rw,nosuid,nodev,size=2g \
  --mount type=bind,src="$PWD/_challenge/data/train",dst=/input,readonly \
  --mount type=bind,src="/tmp/mib-output",dst=/output \
  mib-submission /input /output/predictions.jsonl

python _challenge/scripts/evaluate.py \
  --truth _challenge/data/train_labels.csv \
  --submission /tmp/mib-output/predictions.jsonl \
  --output-json /tmp/mib-output/evaluation.json \
  --case-scores-jsonl /tmp/mib-output/case_scores.jsonl
```
