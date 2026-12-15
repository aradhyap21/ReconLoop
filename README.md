# ReconLoop

[![CI](https://github.com/aradhyap21/ReconLoop/actions/workflows/ci.yml/badge.svg)](https://github.com/aradhyap21/ReconLoop/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![Typed](https://img.shields.io/badge/mypy-strict-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Settlement reconciliation agent for Razorpay-style payment data.**
ReconLoop matches every transaction in a settlement report to the bank
statement. Deterministic rules settle everything they can prove; a Claude agent
investigates only what's left. Every transaction ends with a resolution, a
category, a one-sentence reason and the layer that decided it. Each run is
scored against a ground-truth answer key, so the match rate is measured, not
claimed.

## Demo

![ReconLoop demo: a run in the terminal, then a tour of the dashboard](docs/images/demo.gif)

*A 30-second tour: `reconloop --seed 42 --no-agent` runs and scores itself,
then the dashboard shows the results, and the exceptions table is filtered by
category and switched to agent-only rows. This run uses no API key, so the two
agent-only scenarios show as misses. [Full-quality MP4](docs/videos/demo.mp4)
· re-record with `make demo`.*

## How it works

```
settlement_report.csv ─┐
bank_statement.csv ────┴─► exact ─► tolerance ─► deduction ─► refund tracer ─► state classifier ─► Claude agent
                                                                                                        │
                          reconciliation_output.json ◄─────────────────────────────────────────────────┘
                          metrics.json · run_summary.json · agent_traces/
```

| Layer | Settles | Category |
|---|---|---|
| Exact | batch net equals the bank credit, same UTR | `EXACT_MATCH` |
| Tolerance | credit within 1–2 paise of the net | `ROUNDING` |
| Deduction | credit short by exactly one fee or GST amount (charged twice) | `FEE_DEDUCTION`, `TAX_DEDUCTION` |
| Refund tracer | refund deducted by the bank one or two weeks later | `CROSS_PERIOD_REFUND` |
| State classifier | not yet settled, open dispute, missing or truncated UTR | `PENDING_SETTLEMENT`, `DISPUTED`, `DATA_INSUFFICIENT` |
| Claude agent | everything else: mistyped UTRs, UTRs only in the narration, unexplained shortfalls | `REFERENCE_MISMATCH`, `PARTIAL_PAYMENT`, `UNEXPLAINED` |

The agent works under guardrails. It sees batch totals and candidate bank rows,
has three tools, and may make at most 10 tool calls per case. A match is accepted
only with confidence ≥ 0.7 and a category that explains the amount. Details are
in [docs/architecture.md](docs/architecture.md).

## Quick start

Requires Python 3.11+.

```bash
make install            # pip install -e ".[dev]"
```

```bash
make run-offline        # rules only, no API key needed
```

```bash
make dashboard          # opens the dashboard on ./output
```

To include the Claude agent, provide credentials and run the full pipeline:

```bash
cp .env.example .env    # set ANTHROPIC_API_KEY, or run: ant auth login
```

```bash
make run                # or: reconloop --seed 42
```

## Dashboard

`make dashboard` opens the Streamlit dashboard on the latest output.

![ReconLoop dashboard](docs/images/dashboard.png)

*Seed 42, run without the agent: headline metrics, how each transaction was
resolved, accuracy per outcome and per scenario, and the filterable exceptions
table. The rules settle 96 % of rows with 100 % precision; the only misses are
the two scenarios that need the agent.*

## Command line

```
reconloop [--seed N] [--data-dir DIR] [--output-dir DIR] [--skip-generate]
          [--no-agent] [--no-eval] [--no-traces] [--as-of YYYY-MM-DD]
          [--log-level LEVEL]
```

| Option | Default | Meaning |
|---|---|---|
| `--seed` | `42` | Seed for the synthetic data (0 … 2³²−1) |
| `--data-dir` | `data/generated` | Input CSVs and `ground_truth.json` |
| `--output-dir` | `output` | Where results are written |
| `--skip-generate` | off | Reconcile the files already in `--data-dir` |
| `--no-agent` | off | Don't call Claude; leftover rows are reported as `UNEXPLAINED` |
| `--as-of` | last bank value date | Reconciliation date for the pending rule |
| `--no-eval` / `--no-traces` | off | Skip scoring / per-case agent traces |

Environment variables (see `.env.example`): `ANTHROPIC_API_KEY`,
`RECONLOOP_MODEL` (default `claude-sonnet-5-5`), `RECONLOOP_EFFORT` (default
`medium`), `HOLIDAYS_JSON`, `RECONLOOP_OUTPUT_DIR`.

## Outputs

| File | Contents |
|---|---|
| `reconciliation_output.json` | One record per transaction: `entity_id`, `resolution`, `matched_bank_row`, `confidence`, `category`, `rationale`, `resolved_by` |
| `metrics.json` | Match rate, precision and recall on `matched`, accuracy per outcome and per scenario, every confusion case |
| `run_summary.json` | Rows settled per layer, agent calls, tool calls, tokens, elapsed time |
| `agent_traces/<entity_id>.json` | The agent's full conversation for each case |

## Synthetic data

`reconloop.synthetic` generates 150–300 transactions from a seed, with labelled
scenarios: exact matches, rounding drift, GST charged twice, cross-period
refunds, pending, disputed, missing and truncated UTRs. It also plants four
cases only the agent can resolve:

| Scenario | What happened | Correct answer |
|---|---|---|
| UTR typo | report UTR differs from the bank's by one character; amount exact | matched (`REFERENCE_MISMATCH`) |
| UTR in narration | the bank's `utr` column holds its own reference; the Razorpay UTR is only in the narration | matched (`REFERENCE_MISMATCH`) |
| Short credit (decoy) | right UTR, but the bank paid 0.3–1.5 % less for no identifiable reason | exception: must not be force-matched |
| No bank match | the UTR matches nothing | exception (`UNEXPLAINED`) |

Over 200 seeds the rules alone score 97–99 % with 100 % precision. The misses
are the agent-only matches.

## Project layout

```
src/reconloop/
  cli.py             command line (reconloop / python -m reconloop)
  pipeline.py        run_pipeline(): wires the stages together
  types.py           shared literal types
  io/                strict CSV/JSON loader, output writer
  synthetic/         seeded data generator
  matching/          exact, tolerance, deduction, refund tracer, state classifier
  agent/             Claude loop (runner.py) and tools
  evaluation/        scoring against ground truth
  dashboard/         Streamlit app
tests/
  unit/              mirrors src/reconloop/
  integration/       end-to-end pipeline runs
docs/
  architecture.md    how it works
  PRD.md             product requirements and results
  images/, videos/   screenshot and demo (re-record with make demo)
scripts/             record_demo.sh / .js: records the demo
```

## Development

```bash
make check              # lint + mypy --strict + tests (what CI runs)
```

```bash
make coverage           # tests with a coverage report
```

```bash
make format             # ruff format + autofix
```

The test suite has 266 tests, including Hypothesis property tests, with 95 %
coverage. CI runs on Python 3.11 and 3.13 for every push and pull request.

## License

[MIT](LICENSE)
