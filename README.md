# ReconLoop

Settlement reconciliation agent for Razorpay-style payment data. ReconLoop matches every
transaction in a settlement report against a bank statement. Deterministic rules close
everything they can prove; a Claude agent looks only at what is left. Each transaction
ends with a resolution, a category, a one-sentence reason and the layer that decided it,
and the run is scored against a ground-truth answer key.

```
settlement_report.csv ─┐
bank_statement.csv ────┴─► exact ─► tolerance ─► refund tracer ─► state classifier ─► Claude agent
                                                                                        │
                           reconciliation_output.json ◄─────────────────────────────────┘
                           metrics.json  (vs ground_truth.json, evaluation only)
                           run_summary.json, agent_traces/
```

| Layer | Closes | Category |
|---|---|---|
| Exact | batch net = bank credit, same UTR | `EXACT_MATCH` |
| Tolerance | net within 1–2 paise of the credit | `ROUNDING` |
| Refund tracer | refund deducted in period N+1 / N+2 (negative bank row) | `CROSS_PERIOD_REFUND` |
| State classifier | not yet settled inside its window / open dispute / no or truncated UTR | `PENDING_SETTLEMENT`, `DISPUTED`, `DATA_INSUFFICIENT` |
| Agent (Claude) | anything else, using `lookup_order`, `lookup_dispute`, `compute_variance` | e.g. `TAX_DEDUCTION`, or `UNEXPLAINED` |

## Quick start

Requires Python 3.11+.

```bash
pip install -r requirements.txt
```

```bash
cp .env.example .env    # then set ANTHROPIC_API_KEY (or run: ant auth login)
```

```bash
python main.py --seed 42
```

```bash
streamlit run dashboard/app.py
```

Without credentials, or with `--no-agent`, the pipeline still runs. The rows that would go
to the agent are reported as `UNEXPLAINED`, and the run scores about 99.4 %: the one row
only the agent can explain (a batch where GST was deducted twice) is the single miss.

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
- `metrics.json`: match rate, precision and recall on `matched`, per-category accuracy, and
  every confusion case. A `matched` prediction counts only if its bank UTR is also correct.
- `run_summary.json`: rows per layer, agent calls, tool calls and tokens, and elapsed time.
- `agent_traces/<entity_id>.json`: the full agent conversation for each case.

## Development

```bash
python -m pytest
```

```bash
mypy --strict matcher/ agent/ eval/
```

```bash
python -m pytest --cov=matcher --cov=agent --cov=eval --cov=data --cov=dashboard --cov-report=term-missing
```

Specs: `.kiro/specs/reconloop/` (requirements, design, tasks). Product requirements: `docs/PRD.md`.
