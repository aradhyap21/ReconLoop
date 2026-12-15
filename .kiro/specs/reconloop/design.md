# Design Document — ReconLoop

## Overview

ReconLoop is a settlement reconciliation agent for Razorpay-style payment data. Its job is to
ingest two primary sources — a `settlement_report.csv` (Razorpay settlement export) and a
`bank_statement.csv` (bank credit feed) — and assign every transaction a specific, auditable
resolution category. Decisions are made in a strict priority pipeline: cheap deterministic rules
run first, the AI reasoning layer handles only the residual cases that rules cannot explain, and a
ground-truth evaluation harness measures the system's accuracy without leaking the answer key into
the matching phases.

### Design Goals

- **Correctness over coverage** — the system must never silently swallow an unresolved case; every
  transaction exits the pipeline with an explicit category and a rationale.
- **Cost efficiency** — Claude API calls are made only for the irreducible residual set; the
  deterministic layer must close the majority of cases before the agent is invoked.
- **Auditability** — every resolution records *which layer* resolved it (`resolved_by`) and *why*
  (`rationale`), so a human auditor can trace any decision back to the rule or model response.
- **Reproducibility** — synthetic data is seeded so every run produces identical inputs and results.
- **Testability** — core logic (matching, triage, evaluation) is pure-ish Python with typed
  interfaces; the AI layer is isolated behind a thin gateway that can be mocked in tests.

### Technology Choices

| Concern | Choice | Rationale |
|---|---|---|
| Language | Python 3.11+ | Strong data-handling ecosystem; required by Anthropic SDK |
| AI model | `claude-sonnet-5-5` (set via `RECONLOOP_MODEL`) | High reasoning quality, function-calling support |
| Anthropic SDK | `anthropic` (PyPI) | Official client with tool-use and retry support |
| Data I/O | `pandas` + `csv` stdlib | Pandas for aggregations; stdlib csv for controlled field parsing |
| Dashboard | `streamlit` | Fast interactive prototype with minimal boilerplate |
| Testing | `pytest` + `hypothesis` | pytest-cov for coverage, Hypothesis for property-based tests |
| Type checking | `mypy --strict` | Catches serialization bugs early |
| Config | `python-dotenv` | Keeps secrets out of source |
| Date maths | `python-dateutil` | Reliable business-day / holiday arithmetic |

---

## Architecture

ReconLoop follows a **linear pipeline** where each stage consumes the output of the previous stage
and hands off a set of still-unresolved transactions to the next.

```mermaid
flowchart TD
    A[Data Generator\ndata/generator.py] -->|settlement_report.csv\nbank_statement.csv\nground_truth.json| B

    subgraph Pipeline [ReconLoop Pipeline — main.py]
        B[Loader\ndata/loader.py] -->|DataSet| C
        C[Deterministic Matcher\nmatcher/exact.py\nmatcher/tolerance.py] -->|resolved + residual| D
        D[Refund Tracer\nmatcher/refund_tracer.py] -->|resolved + residual| E
        E[State Classifier\nmatcher/state_classifier.py] -->|classified + unresolved| F
        F[Agent Layer\nagent/agent.py\nagent/tools.py] -->|final resolutions| G
        G[Output Writer\neval/output_writer.py] -->|reconciliation_output.json|H
    end

    H[Evaluation Harness\neval/harness.py] -->|metrics.json| I
    H --> I[Dashboard\ndashboard/app.py]
    G --> I
```

### Pipeline Stages (Summary)

| Stage | Module | Input | Output | Closes Cases |
|---|---|---|---|---|
| Exact Match | `matcher/exact.py` | DataSet | resolved batches | UTR-exact + amount-exact |
| Tolerance Match | `matcher/tolerance.py` | residual batches | resolved batches | ±1–2 paise rounding drift |
| Deduction | `matcher/deduction.py` | residual batches | resolved batches | shortfall = one duplicated fee or GST |
| Refund Tracer | `matcher/refund_tracer.py` | residual batches | resolved rows | cross-period refunds (N+1, N+2) |
| State Classifier | `matcher/state_classifier.py` | residual rows | classified rows | pending / disputed / data_insufficient |
| Agent Layer | `agent/agent.py` | unresolved rows | final resolutions | everything else |
| Output Writer | `eval/output_writer.py` | all resolutions | JSON file | — (writes, doesn't resolve) |
| Eval Harness | `eval/harness.py` | output + ground truth | metrics | — (measures only) |

---

## Components and Interfaces

### 2.1 `data/generator.py` — Data Generator

Produces all synthetic input files from a fixed seed. Invoked as a CLI script.

```python
def generate(seed: int, output_dir: Path) -> None:
    """Generate settlement_report.csv, bank_statement.csv, route_payouts.csv,
    and ground_truth.json into output_dir."""
```

**Key responsibilities:**
- Use `random.seed(seed)` and `numpy.random.seed(seed)` for full reproducibility.
- Embed the four messiness categories: rounding drift, settlement lag, cross-period refunds,
  disputed rows.
- Embed exactly one truncated-UTR collision row and exactly one genuinely unexplained variance row.
- Compute `bank_statement.csv` credit amounts as:
  `credit_amount = Σ(amount) − Σ(fee + tax) − Σ(refund amounts)` per `settlement_id` batch.
- Produce `ground_truth.json` by recording the intended resolution of every row at generation time.

---

### 2.2 `data/loader.py` — Loader / Parser

Reads and strictly parses CSV/JSON files into typed Python dataclasses. Raises `ValueError` on any
field that cannot be coerced to its expected type.

```python
@dataclass
class SettlementRow:
    entity_id: str
    type: str           # "payment" | "refund"
    order_id: str
    order_receipt: str
    method: str         # "upi" | "card" | "netbanking" | ...
    amount: int         # paise
    fee: int            # paise
    tax: int            # paise
    credit_type: str
    settlement_id: str
    settlement_utr: str | None
    on_hold: bool
    settled: bool
    dispute_id: str | None
    created_at: datetime
    settled_at: datetime | None
    description: str

@dataclass
class BankRow:
    value_date: date
    narration: str
    utr: str
    credit_amount: int   # paise

def load_settlement_report(path: Path) -> list[SettlementRow]: ...
def load_bank_statement(path: Path) -> list[BankRow]: ...
def load_ground_truth(path: Path) -> dict[str, GroundTruthEntry]: ...
```

**Parsing rules:**
- Timestamps: `datetime.fromisoformat()` — format `YYYY-MM-DDTHH:MM:SS+HH:MM`.
- Paise amounts: `int(Decimal(raw_string))` — rejects floats silently.
- Booleans: `"true"/"false"` strings → `bool`; anything else → `ValueError`.
- Null fields: empty string in CSV → `None`; `null` in JSON → `None`.

---

### 2.3 `matcher/exact.py` — Exact Match Pass

```python
@dataclass
class BatchResolution:
    settlement_id: str
    bank_utr: str
    pass_name: Literal["exact", "tolerance"]
    rows: list[str]   # entity_ids

def run_exact_pass(
    batches: dict[str, list[SettlementRow]],
    bank_index: dict[str, BankRow],
) -> tuple[list[BatchResolution], list[str]]:  # (resolved, residual_settlement_ids)
    """Exact UTR + exact amount match. Returns resolutions and list of unresolved settlement_ids."""
```

**Algorithm:**
1. Group `SettlementRow` list by `settlement_id` → `batches`.
2. For each batch: compute `net = Σ(amount − fee − tax)`.
3. Look up `bank_index[settlement_utr]` (None if absent or UTR is null).
4. If `bank_row.credit_amount == net` → `BatchResolution(pass_name="exact", ...)`.
5. Add to residual otherwise.

**Duplicate UTR guard:** before building `bank_index`, scan for duplicate `utr` values. Any UTR
that appears more than once flags all its rows as `DATA_INSUFFICIENT` in a pre-pass.

---

### 2.4 `matcher/tolerance.py` — Tolerance Match Pass

```python
def run_tolerance_pass(
    residual_ids: list[str],
    batches: dict[str, list[SettlementRow]],
    bank_index: dict[str, BankRow],
) -> tuple[list[BatchResolution], list[str]]:
    """±1–2 paise tolerance match. Only applied to residual batches."""
```

**Algorithm:** Same as exact pass but accepts `|net − credit_amount| ∈ {1, 2}`. Annotates
resolution with `category="ROUNDING"`.

---

### 2.5 `matcher/refund_tracer.py` — Cross-Period Refund Tracer

```python
@dataclass
class RefundTraceResolution:
    entity_id: str
    bank_utr: str
    period_offset: int   # 1 or 2

def run_refund_tracer(
    residual_ids: list[str],
    batches: dict[str, list[SettlementRow]],
    bank_rows_by_period: dict[int, list[BankRow]],
    consumed_utrs: set[str],
) -> tuple[list[RefundTraceResolution], list[str]]:
```

**Algorithm:**
1. For each residual batch, identify refund rows (`type == "refund"`).
2. For each refund row, compute expected deduction = `row.amount`.
3. Search `bank_rows_by_period[N+1]` then `bank_rows_by_period[N+2]` for `credit_amount == expected`
   and `utr not in consumed_utrs`.
4. Select earliest period then earliest `value_date` within period.
5. Mark selected UTR in `consumed_utrs` (no reuse within pass).
6. Unmatched refund rows stay in residual.

---

### 2.6 `matcher/state_classifier.py` — State Classifier

```python
@dataclass
class ClassifiedRow:
    entity_id: str
    resolution: Literal["pending", "exception"]
    category: Literal["PENDING_SETTLEMENT", "DISPUTED", "DATA_INSUFFICIENT"]
    rationale: str

def run_state_classifier(
    residual_entity_ids: list[str],
    rows_by_entity: dict[str, SettlementRow],
    batches: dict[str, list[SettlementRow]],
    holidays: set[date],
) -> tuple[list[ClassifiedRow], list[str]]:
    """Apply triage in order: pending → disputed → data_insufficient.
    Returns (classified, still_unresolved_entity_ids)."""
```

**Triage rules (applied in order, first match wins):**

| Priority | Condition | Resolution | Category |
|---|---|---|---|
| 1 | `settled_at` within settlement window (UPI T+1, card T+2, +1 biz-day per weekend/holiday) | `pending` | `PENDING_SETTLEMENT` |
| 2 | `dispute_id is not None` AND dispute status ≠ `CLOSED`/`RESOLVED` | `exception` | `DISPUTED` |
| 3 | No row in same `settlement_id` batch has non-null `settlement_utr` | `exception` | `DATA_INSUFFICIENT` |
| — | None matched | pass to Agent | — |

**Business-day logic:** uses `python-dateutil` with a configurable holiday list from
`HOLIDAYS_JSON` env var (ISO date strings array). Weekends (Sat/Sun) always extend the window.

---

### 2.7 `agent/agent.py` — Agent Reasoning Layer

```python
@dataclass
class AgentResolution:
    entity_id: str
    resolution: Literal["matched", "exception"]
    matched_bank_row: str | None
    confidence: float
    category: str
    rationale: str

def run_agent_layer(
    unresolved: list[SettlementRow],
    bank_rows: list[BankRow],
    anthropic_client: anthropic.Anthropic,
    tool_registry: ToolRegistry,
) -> list[AgentResolution]:
```

**Per-case flow:**
1. Build candidate bank rows: `value_date` within ±3 days of `created_at` AND
   `credit_amount` within ±2% of `row.amount − row.fee − row.tax`.
2. Compose system prompt and user message with full row data + candidates.
3. Call `anthropic_client.beta.messages.create(model=agent_model(), tools=[...], fallbacks="default")` in an agentic
   loop (max 10 tool calls).
4. Parse final text response into `AgentResolution`.
5. If `confidence < 0.7` → force `resolution = "exception"`.
6. On API error, timeout, or tool-budget exhaustion → return `UNEXPLAINED` with `confidence=0.0`.

---

### 2.8 `agent/tools.py` — Agent Tools

Three tools are exposed to the model as Anthropic tool definitions:

```python
def lookup_order(order_id: str) -> dict[str, Any]:
    """Return order metadata: amount, currency, status, created_at, customer_email."""

def lookup_dispute(dispute_id: str) -> dict[str, Any]:
    """Return dispute status, opened_at, closed_at, reason, amount."""

def compute_variance(candidate_pair: dict[str, Any]) -> dict[str, Any]:
    """Given a settlement row and a bank row, return numeric gap and likely composition
    (fee_deduction, tax_deduction, rounding) decomposition."""
```

These are registered as a `ToolRegistry` dict so the agent loop can dispatch tool calls by name
without reflection.

---

### 2.9 `eval/output_writer.py` — Output Writer

```python
@dataclass
class OutputRecord:
    entity_id: str
    resolution: str
    matched_bank_row: str | None
    confidence: float
    category: str
    rationale: str
    resolved_by: Literal["exact", "tolerance", "refund_tracer", "state_classifier", "agent"]

def write_output(records: list[OutputRecord], path: Path) -> None:
    """Write list of OutputRecord to reconciliation_output.json (UTF-8, indent=2)."""
```

Fallback: any transaction that exits all stages without a resolution is written with
`resolution="unresolved"`, `confidence=0.0`, `category="UNEXPLAINED"`, `matched_bank_row=null`.

---

### 2.10 `eval/harness.py` — Evaluation Harness

```python
def evaluate(
    ground_truth_path: Path,
    output_path: Path,
    metrics_path: Path,
) -> MetricsReport:
    """Compare reconciliation_output.json against ground_truth.json.
    Writes metrics.json; prints human-readable summary to stdout."""
```

**Metric calculations:**
- `TP` = predicted `matched` AND ground truth `matched` for same `entity_id`
- `FP` = predicted `matched` AND ground truth ≠ `matched`
- `FN` = ground truth `matched` AND predicted ≠ `matched`
- `precision = TP / (TP + FP)` if `(TP + FP) > 0` else `0.0`
- `recall = TP / (TP + FN)` if `(TP + FN) > 0` else `0.0`
- `match_rate = correct_count / total_count`

---

### 2.11 `dashboard/app.py` — Streamlit Dashboard

Single-file Streamlit app. Reads `reconciliation_output.json` and `metrics.json` at startup.
Components:
- **Header**: "ReconLoop — Settlement Reconciliation Dashboard"
- **Metrics row**: total transactions, match rate, precision, recall (st.metric tiles)
- **Per-category bar chart**: `st.bar_chart` of per-category counts
- **Exception table**: filterable by category; Agent-Only toggle; "No exceptions in this category"
  fallback
- **File-not-found guards**: inline `st.error` messages

---

## Data Models

### 3.1 Core Domain Types

```python
# Resolution categories (exhaustive)
ResolutionStatus = Literal["matched", "pending", "exception", "unresolved"]

CategoryCode = Literal[
    "FEE_DEDUCTION",
    "TAX_DEDUCTION",
    "ROUNDING",
    "PARTIAL_PAYMENT",
    "CROSS_PERIOD_REFUND",
    "PENDING_SETTLEMENT",
    "DISPUTED",
    "DATA_INSUFFICIENT",
    "UNEXPLAINED",
]

ResolvedBy = Literal["exact", "tolerance", "refund_tracer", "state_classifier", "agent"]
```

### 3.2 `reconciliation_output.json` — Schema

```json
[
  {
    "entity_id":        "pay_ABC123",
    "resolution":       "matched",
    "matched_bank_row": "UTR123456789",
    "confidence":       1.0,
    "category":         "ROUNDING",
    "rationale":        "Net 1234567 paise vs bank 1234568 paise; drift=1 paise (ROUNDING).",
    "resolved_by":      "tolerance"
  }
]
```

### 3.3 `ground_truth.json` — Schema

```json
{
  "pay_ABC123": {
    "resolution":  "matched",
    "bank_utr":    "UTR123456789"
  },
  "rfnd_XYZ": {
    "resolution":  "matched",
    "bank_utr":    "UTR987654321"
  }
}
```

### 3.4 `metrics.json` — Schema

```json
{
  "match_rate":   0.94,
  "precision":    0.97,
  "recall":       0.95,
  "per_category": {
    "ROUNDING":            {"correct": 3, "incorrect": 0},
    "CROSS_PERIOD_REFUND": {"correct": 2, "incorrect": 0},
    "DISPUTED":            {"correct": 4, "incorrect": 1},
    "UNEXPLAINED":         {"correct": 1, "incorrect": 0}
  },
  "confusion_cases": [
    {
      "entity_id": "pay_ZZZZZ",
      "predicted": "exception",
      "actual":    "matched"
    }
  ]
}
```

### 3.5 Key Invariants

- `entity_id` is the primary key across all files; it appears exactly once in
  `reconciliation_output.json`.
- `matched_bank_row` is non-null if and only if `resolution == "matched"`.
- `confidence == 1.0` for all deterministic layers; `confidence ∈ [0.0, 1.0]` for agent layer.
- `resolved_by == "agent"` implies `confidence` came directly from the Claude API response.
- A `BankRow.utr` may be consumed by at most one resolution across all pipeline stages.

### 3.6 Project Directory Layout

```
ReconLoop/
├── reconloop/                    # the single installable package
│   ├── __init__.py
│   ├── __main__.py               # python -m reconloop
│   ├── cli.py                    # argument parsing, logging, exit codes
│   ├── pipeline.py               # run_pipeline(): wires every stage together
│   ├── types.py                  # ResolutionStatus, CategoryCode, ResolvedBy
│   ├── data/
│   │   ├── generator.py          # Synthetic data generation
│   │   └── loader.py             # Typed CSV/JSON parsers
│   ├── matcher/
│   │   ├── exact.py              # Exact match pass
│   │   ├── tolerance.py          # Tolerance match pass
│   │   ├── deduction.py          # Duplicated fee / GST deduction pass
│   │   ├── refund_tracer.py      # Cross-period refund tracer
│   │   └── state_classifier.py   # Triage / state classifier
│   ├── agent/
│   │   ├── agent.py              # Agent reasoning loop
│   │   └── tools.py              # Callable tool definitions
│   ├── eval/
│   │   ├── output_writer.py      # reconciliation_output.json writer
│   │   └── harness.py            # Evaluation harness → metrics.json
│   └── dashboard/
│       └── app.py                # Streamlit dashboard
├── tests/                        # mirrors reconloop/
│   ├── data/  matcher/  agent/  eval/  dashboard/
│   └── integration/test_pipeline.py
├── docs/PRD.md
├── data/generated/               # generated inputs (gitignored)
├── output/                       # pipeline outputs (gitignored)
├── main.py                       # shim: same as python -m reconloop
├── .env.example
├── requirements.txt
└── pyproject.toml
```

Module paths elsewhere in this document (e.g. `matcher/exact.py`) are relative to `reconloop/`.

---

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a
system — essentially, a formal statement about what the system should do. Properties serve as the
bridge between human-readable specifications and machine-verifiable correctness guarantees.*

---

### Property 1: Seed Reproducibility

*For any* integer seed `N` in `[0, 2^32 − 1]`, invoking `Data_Generator(seed=N)` twice in
separate processes must produce `settlement_report.csv`, `bank_statement.csv`, and
`ground_truth.json` files with byte-identical content (identical field values, row count, and row
order).

**Validates: Requirements 1.1**

---

### Property 2: Generator Output Structural Invariants

*For any* seed `N`, the generated `settlement_report.csv` must have between 150 and 300 rows with
all required column names present; the generated data must contain at least 3 rounding-drift rows,
at least 2 cross-period refund rows, at least one row with a null `settlement_utr`, and exactly
one row classified as `unexplained` in `ground_truth.json`.

**Validates: Requirements 1.2, 1.5, 1.6**

---

### Property 3: Bank Statement Amount Invariant

*For any* seed and the resulting generated data, for every `settlement_id` batch in
`settlement_report.csv`, the corresponding `bank_statement.csv` row's `credit_amount` must equal
`Σ(amount) − Σ(fee + tax) − Σ(refund_amounts)` for that batch, in paise, with no rounding.

**Validates: Requirements 1.3**

---

### Property 4: Exact Match Correctness

*For any* collection of settlement batches and a bank index, for every batch whose
`settlement_utr` maps to a bank row where `credit_amount == net_total`, all entity_ids in that
batch must be classified as `matched` with `pass_name="exact"` and `confidence=1.0`.
Conversely, any batch whose `settlement_utr` is absent from the bank index must remain unresolved.

**Validates: Requirements 2.1, 2.2, 6.4**

---

### Property 5: Tolerance Match Correctness

*For any* residual batch (not resolved by exact pass) whose net total differs from the matched
bank row's `credit_amount` by exactly 1 or 2 paise, all entity_ids in that batch must be
classified as `matched` with `category="ROUNDING"`, `pass_name="tolerance"`, and `confidence=1.0`.
No batch already resolved by the exact pass may appear in tolerance pass output.

**Validates: Requirements 2.3, 2.4, 6.4**

---

### Property 6: Duplicate UTR Guard

*For any* bank statement containing two or more rows with the same `utr` value, none of those
rows may produce a `matched` resolution; all entity_ids in batches referencing a duplicate UTR
must be classified as `DATA_INSUFFICIENT`, and the duplicate UTR must not be placed in the
bank index used by the exact or tolerance passes.

**Validates: Requirements 2.6**

---

### Property 7: Refund Tracer Period Selection

*For any* unresolved refund row with at least one matching bank row in period N+1 and/or N+2,
the Refund_Tracer must select the match from the earliest available period (N+1 before N+2), and
within the same period the match with the earliest `value_date`; the selected row must be
classified as `matched` with `category="CROSS_PERIOD_REFUND"` and `confidence=1.0`.

**Validates: Requirements 3.1, 3.2, 6.4**

---

### Property 8: Refund Tracer Non-Interference and No-Reuse

*For any* pipeline execution, the Refund_Tracer must not alter the resolution of any row already
resolved by the exact or tolerance pass; additionally, across all refund-tracer matches in a
single pass, every `matched_bank_row` UTR value must appear at most once (no bank row reused).

**Validates: Requirements 3.4, 3.5**

---

### Property 9: State Classifier Triage Rules

*For any* unresolved transaction row:
- If `settled_at` is within the settlement window for its `method` (UPI T+1, card T+2, extended
  by business-day rules), the row must be classified `pending / PENDING_SETTLEMENT`.
- If `dispute_id` is non-null and dispute status is not `CLOSED`/`RESOLVED`, the row must be
  classified `exception / DISPUTED`.
- If no row in the same `settlement_id` batch has a non-null `settlement_utr`, the row must be
  classified `exception / DATA_INSUFFICIENT`.

**Validates: Requirements 4.1, 4.2, 4.3**

---

### Property 10: State Classifier Rule Ordering

*For any* transaction row that simultaneously satisfies the `PENDING_SETTLEMENT` condition and
the `DISPUTED` condition, the classifier must assign `PENDING_SETTLEMENT` (the earlier rule in
the fixed order), not `DISPUTED`. In general, the first matching rule in the sequence
(pending → disputed → data_insufficient) must always win.

**Validates: Requirements 4.4**

---

### Property 11: State Classifier Output Schema

*For any* row classified by the State_Classifier, the output record must contain the fields
`entity_id` (str), `resolution` (one of `"pending"`, `"exception"`), `category` (one of the
defined CategoryCode literals), and `rationale` (non-empty string containing the category name).
No classified row may have a null or missing `rationale`.

**Validates: Requirements 4.5, 4.7**

---

### Property 12: Agent Candidate Filtering

*For any* unresolved transaction row and a list of bank rows, the set of candidate bank rows
passed to the agent must contain only rows where `|value_date − created_at.date()| ≤ 3` calendar
days AND `|credit_amount − net_amount| / net_amount ≤ 0.02` (±2%).

**Validates: Requirements 5.3**

---

### Property 13: Agent Resolution Schema

*For any* valid Claude API response processed by the Agent_Layer, the resulting `AgentResolution`
record must contain all six required fields (`entity_id`, `resolution`, `matched_bank_row`,
`confidence`, `category`, `rationale`) with correct types, and `confidence` must be in `[0.0, 1.0]`.

**Validates: Requirements 5.5**

---

### Property 14: Agent Confidence Threshold

*For any* `AgentResolution` where the raw confidence value returned by the API is strictly less
than `0.7`, the `resolution` field in the final output record must be `"exception"`, regardless
of what the model proposed.

**Validates: Requirements 5.6**

---

### Property 15: Agent Error Handling

*For any* API call that fails due to a network error, a timeout (after 30 s), or a non-2xx HTTP
response, the resulting output record must have `resolution="exception"`,
`category="UNEXPLAINED"`, `confidence=0.0`, and `rationale="Agent API unavailable"`.

**Validates: Requirements 5.8**

---

### Property 16: Agent Tool Budget

*For any* unresolved case where the agent issues tool calls continuously without reaching a
resolution, once exactly 10 tool calls have been made the agent loop must terminate and return
`resolution="exception"`, `category="UNEXPLAINED"`, `confidence=0.0`.

**Validates: Requirements 5.9**

---

### Property 17: Output Completeness and Schema

*For any* pipeline run over a settlement dataset of size `N`, `reconciliation_output.json` must
contain exactly `N` records with unique `entity_id` values; every record must contain all seven
required fields (`entity_id`, `resolution`, `matched_bank_row`, `confidence`, `category`,
`rationale`, `resolved_by`) with no null fields except `matched_bank_row` (which is null iff
`resolution ≠ "matched"`); and `resolved_by` must be one of the five allowed values.

**Validates: Requirements 6.1, 6.2, 6.3**

---

### Property 18: Confidence Assignment by Layer

*For any* output record where `resolved_by` is `"exact"`, `"tolerance"`, `"refund_tracer"`, or
`"state_classifier"`, `confidence` must equal exactly `1.0`. For any record where
`resolved_by` is `"agent"`, `confidence` must equal the value returned by the Claude API
response (after the threshold check of Property 14).

**Validates: Requirements 6.4**

---

### Property 19: Evaluation Metric Formulas

*For any* pair of `(ground_truth, reconciliation_output)` datasets, the computed `precision`,
`recall`, and `match_rate` must satisfy:
- `TP = |{e : predicted[e]=="matched" AND truth[e]=="matched"}|`
- `FP = |{e : predicted[e]=="matched" AND truth[e]!="matched"}|`
- `FN = |{e : truth[e]=="matched" AND predicted[e]!="matched"}|`
- `precision = TP / (TP + FP)` when `(TP + FP) > 0`, else `0.0`
- `recall    = TP / (TP + FN)` when `(TP + FN) > 0`, else `0.0`
- `match_rate = correct_count / total_count`

**Validates: Requirements 7.1**

---

### Property 20: Confusion Case Completeness

*For any* evaluation run, every entity_id where `reconciliation_output` classification differs
from `ground_truth` classification must appear in `metrics.json`'s `confusion_cases` array with
fields `entity_id`, `predicted`, and `actual`; additionally, any entity_id present in
`ground_truth` but absent from `reconciliation_output` must appear with `predicted="missing"`.

**Validates: Requirements 7.5, 7.8**

---

### Property 21: Serialization Round-Trip

*For any* `SettlementRow` object, serializing it to CSV (UTF-8, datetime format
`YYYY-MM-DDTHH:MM:SS+HH:MM`, null fields as empty string) and then parsing it back via
`load_settlement_report()` must produce a `SettlementRow` with all fields equal to the original,
with correct Python types (`int` for paise, `bool` for flags, `datetime` for timestamps,
`None` for null fields). The same round-trip property must hold for JSON serialization of
`ground_truth.json` and `metrics.json`.

**Validates: Requirements 10.1, 10.2, 10.4**

---

### Property 22: Parse Error Propagation

*For any* CSV or JSON file where one or more fields contain values that cannot be coerced to their
declared Python type (e.g., a non-integer paise amount, a malformed datetime, a non-boolean flag),
calling any loader function on that file must raise a `ValueError` whose message contains the
file path and the offending field name, and must not partially load the file or return any rows.

**Validates: Requirements 10.3**

---

## Error Handling

### Pipeline-Level Error Strategy

The pipeline distinguishes three classes of errors:

| Class | Example | Strategy |
|---|---|---|
| **Fatal** | Missing input file, unreadable CSV | Raise immediately; log full traceback; exit with non-zero code |
| **Row-level parse error** | Malformed datetime in one row | Raise `ValueError` (per Req 10.3); abort entire file load |
| **Recoverable runtime error** | API timeout, tool budget exceeded | Log warning; produce `UNEXPLAINED` record; continue pipeline |

### Module-Specific Error Handling

**`data/loader.py`:**
- Strict field parsing; on any `ValueError`, re-raise with file path + field name context.
- No partial loads — all rows parsed atomically or the entire load fails.

**`matcher/*.py`:**
- Duplicate UTR detected in pre-pass → all affected batches flagged `DATA_INSUFFICIENT` before
  exact/tolerance passes begin.
- A batch with `settlement_utr=None` is immediately left unresolved — no lookup attempted.
- All matcher functions are pure (no I/O); exceptions propagate to `main.py`.

**`agent/agent.py`:**
- Wraps all `anthropic_client.beta.messages.create` calls in `try/except anthropic.APIError` (SDK 2.x raises `APITimeoutError` / `APIConnectionError`, both subclasses).
- 30-second timeout configured on the client via `anthropic.Anthropic(timeout=30.0)` (`agent.agent.make_client`).
- Tool-call counter incremented per agentic loop iteration; budget check before each call.
- On any caught exception or budget exhaustion: return `AgentResolution` with
  `resolution="exception"`, `category="UNEXPLAINED"`, `confidence=0.0`,
  `rationale="Agent API unavailable"`.

**`eval/harness.py`:**
- Extra entity_id in output → `logging.warning(f"entity_id {eid} not in ground_truth, skipped")` +
  excluded from metrics.
- Missing entity_id in output → counted as incorrect; added to `confusion_cases` with
  `predicted="missing"`.
- 100% match rate → `logging.warning("100% match rate detected — likely a bug")`.

**`dashboard/app.py`:**
- Files absent → `st.error(...)` with specific message per file; app does not crash.
- Malformed JSON → `st.error("Failed to parse file — check pipeline output")`.

### Logging

All modules use the standard `logging` library configured in `main.py`. Log levels:
- `DEBUG`: per-row decisions in deterministic passes
- `INFO`: stage start/end, row counts resolved per stage
- `WARNING`: duplicate UTRs, missing entity_ids, 100% match rate, API fallbacks
- `ERROR`: fatal errors before abort

---

## Testing Strategy

### Dual Testing Approach

ReconLoop uses both **example-based unit tests** and **property-based tests** (via
[Hypothesis](https://hypothesis.readthedocs.io/)):

- **Unit tests** cover specific concrete scenarios, integration points, and error conditions.
- **Property tests** verify universal invariants across hundreds of generated inputs, ensuring
  edge cases in paise arithmetic, date boundaries, and serialization are covered automatically.

### Property-Based Testing Library

**Library:** `hypothesis` (PyPI: `hypothesis[pandas]`)
**Configuration:** minimum **100 iterations** per property test (set via
`settings(max_examples=100)`).

Each property test is tagged with a comment in this format:
```python
# Feature: reconloop, Property N: <property_text>
```

### Property Test Mapping

| Design Property | Test Module | Hypothesis Strategy |
|---|---|---|
| P1 — Seed reproducibility | `test_generator.py` | `st.integers(min_value=0, max_value=2**32-1)` |
| P2 — Generator structural invariants | `test_generator.py` | Same seed strategy |
| P3 — Bank statement amount invariant | `test_generator.py` | Same seed strategy |
| P4 — Exact match correctness | `test_exact.py` | `st.lists(SettlementRowStrategy)` + bank index |
| P5 — Tolerance match correctness | `test_tolerance.py` | Same + drift `st.integers(1, 2)` |
| P6 — Duplicate UTR guard | `test_exact.py` | `st.lists(BankRowStrategy, min_size=2)` with shared UTR |
| P7 — Refund tracer period selection | `test_refund_tracer.py` | Refund row + bank rows across periods |
| P8 — Refund tracer non-interference / no-reuse | `test_refund_tracer.py` | Pre-resolved rows + refund candidates |
| P9 — State classifier triage rules | `test_state_classifier.py` | Row strategy with method/dispute/utr params |
| P10 — State classifier rule ordering | `test_state_classifier.py` | Rows satisfying multiple conditions |
| P11 — State classifier output schema | `test_state_classifier.py` | Any classified row |
| P12 — Agent candidate filtering | `test_agent.py` | Transaction + bank rows with varied dates/amounts |
| P13 — Agent resolution schema | `test_agent.py` | Mocked API responses |
| P14 — Agent confidence threshold | `test_agent.py` | `st.floats(min_value=0.0, max_value=0.699...)` |
| P15 — Agent error handling | `test_agent.py` | Parametrized API failure types |
| P16 — Agent tool budget | `test_agent.py` | Mock always-inconclusive tool loop |
| P17 — Output completeness and schema | `test_output_writer.py` | `st.lists(ResolutionStrategy)` |
| P18 — Confidence assignment by layer | `test_output_writer.py` | All `resolved_by` values |
| P19 — Evaluation metric formulas | `test_harness.py` | `st.lists(PredictionStrategy)` |
| P20 — Confusion case completeness | `test_harness.py` | Ground truth + output with varied overlap |
| P21 — Serialization round-trip | `test_loader.py` | `st.builds(SettlementRow, ...)` |
| P22 — Parse error propagation | `test_loader.py` | Bad-field injection strategy |

### Unit Test Coverage

Each test module must achieve **≥ 80% line coverage** on the module under test (enforced by
`pytest-cov`). Unit tests focus on:
- Specific known examples (e.g., exact-match with a known UTR and amount)
- Integration-point scenarios (e.g., full pipeline with a 5-row synthetic dataset)
- Error conditions (e.g., missing file, duplicate UTR, API timeout)
- Dashboard file-not-found guards (Streamlit `st.error` assertions)

### Running Tests

```bash
# Run all tests with coverage
pytest tests/ --cov=matcher --cov=agent --cov=eval --cov-report=term-missing

# Run property tests only
pytest tests/ -k "property"

# Type check
mypy --strict matcher/ agent/ eval/
```

### Test Data

- Unit tests use small hand-crafted `SettlementRow` and `BankRow` fixtures defined in
  `tests/conftest.py`.
- Property tests generate inputs via Hypothesis `@st.composite` strategies.
- Integration tests call `generate(seed=42)` to produce a reproducible 150–300 row dataset.
- The `agent/` module is tested with a mocked `anthropic.Anthropic` client injected via
  constructor parameter — no real API calls in CI.
