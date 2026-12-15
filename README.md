# ReconLoop

Settlement reconciliation agent for Razorpay-style payment data. ReconLoop matches every
transaction in a settlement report against a bank statement. Deterministic rules close
everything they can prove; a Claude agent looks only at what is left. Each transaction
ends with a resolution, a category, a one-sentence reason and the layer that decided it,
and the run is scored against a ground-truth answer key.

```
settlement_report.csv ─┐
bank_statement.csv ────┴─► exact ─► tolerance ─► deduction ─► refund tracer ─► state classifier ─► Claude agent
                                                                                        │
                           reconciliation_output.json ◄─────────────────────────────────┘
                           metrics.json  (vs ground_truth.json, evaluation only)
                           run_summary.json, agent_traces/
```

| Layer | Closes | Category |
|---|---|---|
| Exact | batch net = bank credit, same UTR | `EXACT_MATCH` |
| Tolerance | net within 1–2 paise of the credit | `ROUNDING` |
| Deduction | credit short by exactly one fee or GST amount (charged twice) | `FEE_DEDUCTION`, `TAX_DEDUCTION` |
| Refund tracer | refund deducted in period N+1 / N+2 (negative bank row) | `CROSS_PERIOD_REFUND` |
| State classifier | not yet settled inside its window / open dispute / no or truncated UTR | `PENDING_SETTLEMENT`, `DISPUTED`, `DATA_INSUFFICIENT` |
| Agent (Claude) | anything else, using `lookup_order`, `lookup_dispute`, `compute_variance` | e.g. `REFERENCE_MISMATCH`, or `UNEXPLAINED` / `PARTIAL_PAYMENT` |

## Quick start

Requires Python 3.11+.

```bash
pip install -r requirements.txt
```

```bash
cp .env.example .env    # then set ANTHROPIC_API_KEY (or run: ant auth login)
```

```bash
python -m reconloop --seed 42        # or: python main.py --seed 42
```

```bash
streamlit run reconloop/dashboard/app.py
```

Without credentials, or with `--no-agent`, the rows that would go to the agent are reported
as `UNEXPLAINED`. The rules alone score about 97–99 % on the synthetic data with 100 %
precision. The misses are the cases only the agent can resolve:

| Agent case | What happened | Correct answer |
|---|---|---|
| UTR typo | report UTR differs from the bank's by one character; amount exact | `matched` (`REFERENCE_MISMATCH`) |
| UTR in narration | bank's `utr` column holds its own reference; Razorpay UTR only in the narration | `matched` (`REFERENCE_MISMATCH`) |
| Short credit (decoy) | right UTR, but the bank paid 0.3–1.5 % less for no identifiable reason | `exception`: must not be force-matched |
| No bank match | UTR matches nothing | `exception` (`UNEXPLAINED`) |

`metrics.json` breaks accuracy down per scenario (`per_case`), and the dashboard's
**Accuracy by scenario** table shows it with a rules/agent label per scenario, so you can see
exactly how the agent did on each one.

### Options

| Flag | Meaning |
|---|---|
| `--seed N` | Synthetic data seed, 0 … 2³²−1 (default 42) |
| `--data-dir DIR` | Input CSVs and `ground_truth.json` (default `data/generated`) |
| `--output-dir DIR` | Where outputs go (default `output`) |
| `--skip-generate` | Use existing files in `--data-dir` |
| `--no-agent` | Don't call Claude |
| `--as-of YYYY-MM-DD` | Reconciliation date for the pending rule (default: last bank value date) |
| `--no-eval` / `--no-traces` | Skip evaluation / per-case agent traces |

### Environment

| Variable | Purpose |
|---|---|
| `ANTHROPIC_API_KEY` | Claude API key (or sign in with `ant auth login`) |
| `RECONLOOP_MODEL` | Agent model, default `claude-sonnet-5-5` |
| `RECONLOOP_EFFORT` | Agent effort, default `medium` |
| `HOLIDAYS_JSON` | JSON array of ISO holiday dates that extend settlement windows |
| `RECONLOOP_OUTPUT_DIR` | Directory the dashboard reads (default `output`) |

## Outputs

- `reconciliation_output.json`: one record per transaction with `entity_id`, `resolution`,
  `matched_bank_row`, `confidence`, `category`, `rationale` and `resolved_by`.
- `metrics.json`: match rate, precision and recall on `matched`, accuracy per ground-truth
  outcome and per scenario, and every confusion case. A `matched` prediction counts only if
  its bank UTR is also correct.
- `run_summary.json`: rows per layer, agent calls, tool calls and tokens, and elapsed time.
- `agent_traces/<entity_id>.json`: the full agent conversation for each case.

## Project layout

```
reconloop/              the package
  cli.py                command line (python -m reconloop)
  pipeline.py           run_pipeline(): wires the stages together
  types.py              shared literal types
  data/                 generator.py, loader.py
  matcher/              exact.py, tolerance.py, deduction.py, refund_tracer.py, state_classifier.py
  agent/                agent.py (Claude loop), tools.py
  eval/                 output_writer.py, harness.py
  dashboard/            app.py (Streamlit)
tests/                  mirrors reconloop/, plus integration/
docs/PRD.md             product requirements
.kiro/specs/reconloop/  requirements, design, tasks
data/generated/         generated inputs (gitignored)
output/                 pipeline outputs (gitignored)
```

`pip install -e .` also installs a `reconloop` command.

## Development

```bash
python -m pytest
```

```bash
mypy --strict reconloop
```

```bash
python -m pytest --cov=reconloop --cov-report=term-missing
```

Specs: `.kiro/specs/reconloop/` (requirements, design, tasks). Product requirements: `docs/PRD.md`.
