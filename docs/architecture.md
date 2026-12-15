# Architecture

ReconLoop is a linear pipeline. Each stage settles what it can prove and passes
the rest on. Cheap, auditable rules run first; Claude sees only what they can't
explain. Ground truth is read only at the very end, to score the run.

```mermaid
flowchart LR
    A[settlement_report.csv<br/>bank_statement.csv] --> L[io.loader]
    L --> E[exact] --> T[tolerance] --> D[deduction] --> R[refund tracer] --> S[state classifier] --> G[Claude agent]
    E & T & D & R & S & G --> W[io.writer<br/>reconciliation_output.json]
    W --> V[evaluation.harness<br/>metrics.json]
    GT[ground_truth.json] --> V
    W & V --> UI[Streamlit dashboard]
```

## Data model

| Concept | Definition |
|---|---|
| Amounts | Integers in paise (100 paise = ₹1). `net = amount − fee − tax`; fee ≈ 2 % MDR, tax = 18 % GST on the fee. |
| Settlement batch | Rows sharing a `settlement_id`. The bank credits a batch as **one** row, keyed by its UTR. |
| Settled payment rows | `type = payment` and not `on_hold`. Only these count toward a batch's bank credit. |
| Refunds | Never netted into the batch credit. The bank deducts each refund with its own row whose `credit_amount` is negative, one or two periods later. |
| Settlement period | A calendar week starting on Monday. |
| `as_of` date | Reconciliation date for the pending rule; defaults to the bank statement's last `value_date`. |

## Stages

| Stage | Module | Closes | Output category |
|---|---|---|---|
| Exact | `matching/exact.py` | Batch UTR found and the credit equals the net. Duplicate bank UTRs are flagged, never matched. | `EXACT_MATCH` |
| Tolerance | `matching/tolerance.py` | Credit within 1–2 paise of the net | `ROUNDING` |
| Deduction | `matching/deduction.py` | Credit short by exactly one row's fee or GST, or the batch total; ambiguous shortfalls stay open | `FEE_DEDUCTION`, `TAX_DEDUCTION` |
| Refund tracer | `matching/refund_tracer.py` | Refund row matched to a negative bank row in period N+1, then N+2; no bank row is reused | `CROSS_PERIOD_REFUND` |
| State classifier | `matching/state_classifier.py` | First rule wins: not yet settled inside its window (weekends and `HOLIDAYS_JSON` extend it) → open dispute → no UTR or a truncated UTR | `PENDING_SETTLEMENT`, `DISPUTED`, `DATA_INSUFFICIENT` |
| Agent | `agent/runner.py` | Everything else | e.g. `REFERENCE_MISMATCH`, `PARTIAL_PAYMENT`, `UNEXPLAINED` |

Every record in `reconciliation_output.json` names the layer that decided it
(`resolved_by`) and gives a one-sentence `rationale` with the values that
triggered the decision. Rule-based layers report confidence 1.0.

## Agent layer

- **Model:** `claude-sonnet-5-5` by default (`RECONLOOP_MODEL`), effort
  `medium` (`RECONLOOP_EFFORT`). Server-side refusal fallback is on. Requests
  time out after 30 s.
- **Context per row:** the transaction, its batch totals over settled payment
  rows, and candidate bank rows (with narration) within ±3 days and ±2 % of
  the row net or the batch net.
- **Tools** (`agent/tools.py`): `lookup_order`, `lookup_dispute` and
  `compute_variance`, with at most 10 tool calls per case.
- **Guardrails:** `matched` is accepted only with a named bank row, confidence
  ≥ 0.7, and a category that explains the amount (`FEE_DEDUCTION`,
  `TAX_DEDUCTION`, `ROUNDING`, `CROSS_PERIOD_REFUND`, `REFERENCE_MISMATCH`).
  Anything else becomes an exception.
- **Failure handling:** API errors, timeouts, refusals or running out of tool
  calls give `UNEXPLAINED` with confidence 0.0. If no credentials are
  configured, the pipeline skips the agent cleanly.
- **Traces:** each case's full conversation is written to
  `output/agent_traces/<entity_id>.json`.

## Evaluation

`evaluation/harness.py` maps each record's (`resolution`, `category`) onto
the ground-truth labels. `exception` + `DISPUTED` becomes `disputed`,
`exception` + `DATA_INSUFFICIENT` becomes `data_insufficient`, and any other
exception becomes `unexplained`. A `matched` prediction counts as correct only
if its bank UTR is also right. `metrics.json` holds:

- match rate, plus precision and recall on `matched`
- accuracy per ground-truth outcome (`per_category`)
- accuracy per scenario (`per_case`)
- every disagreement (`confusion_cases`)

A 100 % match rate logs a warning, because perfect scores usually mean a
leak.

## Synthetic data

`synthetic/generator.py` produces 150–300 rows from a seed. The same seed
gives byte-identical files. Every ground-truth row carries a `case` tag:

| Case | Resolved by | Ground truth |
|---|---|---|
| `exact`, `rounding`, `duplicate_gst`, `cross_period_refund` | rules | `matched` |
| `pending` / `disputed` | rules | `pending` / `disputed` |
| `null_utr`, `truncated_utr` | rules | `data_insufficient` |
| `utr_typo`, `utr_in_narration` | agent | `matched` |
| `short_credit` (decoy) | agent | `unexplained` |
| `no_bank_match` | agent | `unexplained` |

Rules alone score 97–99 % with 100 % precision; the misses are the
agent-only matches.

## Module map

```
src/reconloop/
  cli.py               argument parsing, logging, exit codes
  pipeline.py          run_pipeline(): wires the stages, writes run_summary.json
  types.py             ResolutionStatus, CategoryCode, ResolvedBy
  io/                  loader.py (strict, atomic CSV/JSON parsing), writer.py
  synthetic/           generator.py
  matching/            exact, tolerance, deduction, refund_tracer, state_classifier
  agent/               runner.py (Claude loop), tools.py
  evaluation/          harness.py
  dashboard/           app.py (Streamlit)
```
