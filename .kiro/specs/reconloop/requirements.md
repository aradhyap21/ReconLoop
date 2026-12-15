# Requirements Document

## Introduction

ReconLoop is a settlement reconciliation agent built for the Razorpay AI Buildathon (Track 04: AI Finance Controller). It ingests a batch of Razorpay-style synthetic settlement data and a bank statement, automatically closes every match it can prove via deterministic rules, and routes remaining unresolved cases to an AI reasoning layer. Every transaction receives a specific, explainable resolution category — matched, pending, disputed, data_insufficient, or unexplained — and the system reports measured accuracy against a ground-truth file, making its match rate auditable and honest.

---

## Glossary

- **ReconLoop**: The settlement reconciliation agent described in this document.
- **Settlement_Report**: Source A — a CSV file (`settlement_report.csv`) containing Razorpay-style transaction records.
- **Bank_Statement**: Source B — a CSV file (`bank_statement.csv`) containing bank credit entries.
- **Route_Payouts**: Source C (stretch) — a CSV file (`route_payouts.csv`) containing linked-account payout records.
- **Ground_Truth**: A JSON file (`ground_truth.json`) containing the correct resolution for every transaction, used only by the evaluation harness.
- **Deterministic_Matcher**: The rule-based engine that resolves transactions through exact match, tolerance match, cross-period refund tracing, and state classification.
- **Agent_Layer**: The AI reasoning engine (Claude; default model `claude-sonnet-5-5`, configurable via `RECONLOOP_MODEL`) that processes residual unresolved cases after the Deterministic_Matcher.
- **Evaluation_Harness**: The component that compares ReconLoop's output against Ground_Truth and produces metrics.
- **Dashboard**: The Streamlit application that displays reconciliation results and metrics.
- **UTR**: Unique Transaction Reference — a string identifier linking a settlement batch to a bank credit row.
- **entity_id**: The unique identifier for a transaction row (format: `pay_...` for payments, `rfnd_...` for refunds).
- **settlement_id**: The identifier grouping multiple transactions into one settlement batch.
- **settlement_utr**: The UTR value on a Settlement_Report row that matches a corresponding Bank_Statement UTR.
- **paise**: The base monetary unit used throughout; 100 paise = ₹1.
- **MDR**: Merchant Discount Rate — the fee charged per transaction (~2%).
- **GST**: Goods and Services Tax — 18% applied to the MDR fee.
- **Rounding_Drift**: ±1–2 **paise** discrepancies between a batch's net settlement and its bank credit, present in synthetic data.
- **Cross_Period_Refund**: A refund initiated in period N whose bank deduction lands in period N+1 or N+2 as a separate bank adjustment row with a negative `credit_amount`.
- **Settlement period**: A calendar week starting on Monday.
- **Settled payment rows**: Rows with `type = payment` and `on_hold = false`; only these contribute to a batch's bank credit.
- **as_of date**: The reconciliation date used for the pending rule; defaults to the bank statement's last `value_date`.
- **Match_Rate**: The percentage of total transactions resolved with the correct classification.
- **Confidence**: A float in [0.0, 1.0] produced by the Agent_Layer representing certainty of the proposed resolution.

---

## Requirements

---

### Requirement 1: Synthetic Data Generation

**User Story:** As a developer running ReconLoop, I want reproducible synthetic test data generated from a fixed seed, so that every run produces identical input files and results can be compared reliably.

#### Acceptance Criteria

1. THE Data_Generator SHALL generate all synthetic data using a fixed, configurable random seed so that repeated executions produce output files with byte-identical content — identical field values, row count, and row order — across all platforms.
2. THE Data_Generator SHALL produce a `settlement_report.csv` containing between 150 and 300 transaction rows with fields: `entity_id`, `type`, `order_id`, `order_receipt`, `method`, `amount`, `fee`, `tax`, `credit_type`, `settlement_id`, `settlement_utr`, `on_hold`, `settled`, `dispute_id`, `created_at`, `settled_at`, `description`.
3. THE Data_Generator SHALL produce a `bank_statement.csv` containing credit rows with fields: `value_date`, `narration`, `utr`, `credit_amount`, where a batch's settlement credit equals Σ(`amount` − `fee` − `tax`) over the batch's settled payment rows (on-hold rows are not paid out). Each cross-period refund is deducted by its own bank row whose `credit_amount` is the negative refund amount, dated in period N+1 or N+2.
4. THE Data_Generator SHALL produce a `ground_truth.json` assigning each `entity_id` a scenario tag (`case`) and a correct resolution (`matched`, `pending`, `disputed`, `data_insufficient`, or `unexplained`) and, for `matched` rows, the corresponding bank `utr`. A batch SHALL be assigned `data_insufficient` when `settlement_utr` is null for every row in that batch. A batch SHALL be assigned `unexplained` when all other resolution rules — exact match, tolerance match, cross-period refund, pending settlement window, disputed status, and data_insufficient — have been evaluated and none applies.
5. THE Data_Generator SHALL embed all four required messiness categories in the synthetic data: Rounding_Drift (±1–2 paise on the bank credit of at least 3 batches), settlement lag by method (UPI T+1, card T+2), Cross_Period_Refunds (at least 2 rows), and disputed transactions (3–5% of rows with `dispute_id` set and `on_hold = true`).
6. THE Data_Generator SHALL include at least one row with `settlement_utr` absent or null, at least one row with a truncated UTR (a UTR string that is a proper prefix of an original UTR and is at least 8 characters shorter than that original UTR) that collides with another batch's UTR, at least one not-yet-settled row created on the statement's last value date (ground truth `pending`), exactly one single-row batch whose bank credit is short by exactly its GST amount (closed by the deduction pass, ground truth `matched`), three two-row batches that only the Agent_Layer can resolve — a UTR with one mistyped character (ground truth `matched`), a UTR that appears only in the bank narration while the bank `utr` holds the bank's own reference (ground truth `matched`), and a correct UTR with a shortfall of 0.3–1.5 % that no fee, GST or rounding explains (ground truth `unexplained`) — and exactly one genuinely unexplained variance row whose `settlement_utr` is non-null, which does not match any Bank_Statement row under any rule including cross-period search, is not within the settlement window for its method, and has no `dispute_id` set.
7. WHEN the Data_Generator is invoked with `--seed <N>`, THE Data_Generator SHALL accept the seed as a command-line argument overriding the default, where N must be an integer in the range 0 to 2³²−1 (unsigned 32-bit integer) inclusive.

---

### Requirement 2: Deterministic Matching — Exact and Tolerance Passes

**User Story:** As a reconciliation operator, I want the system to first apply rule-based matching before involving AI, so that obvious matches are resolved cheaply and deterministically.

#### Acceptance Criteria

1. WHEN the Deterministic_Matcher processes a settlement batch, THE Deterministic_Matcher SHALL group Settlement_Report rows by `settlement_id`, sum `amount − fee − tax` over each group's settled payment rows, and look up a Bank_Statement row where `utr` equals the batch's `settlement_utr`; WHEN no Bank_Statement row has a `utr` equal to the batch's `settlement_utr`, THE Deterministic_Matcher SHALL leave that batch unresolved without recording a match.
2. WHEN a settlement batch's net total equals a Bank_Statement `credit_amount` exactly, THE Deterministic_Matcher SHALL classify all rows in that batch as `matched` and record the matching bank `utr`.
3. WHEN a settlement batch's net total differs from the matched Bank_Statement `credit_amount` by an absolute value of 1 or 2 paise (Rounding_Drift), THE Deterministic_Matcher SHALL classify all rows in that batch as `matched` with category `ROUNDING` and record the matching bank `utr`.
4. THE Deterministic_Matcher SHALL execute the exact match pass before the tolerance match pass, and SHALL NOT apply tolerance matching to any batch already resolved by exact matching.
5. THE Deterministic_Matcher SHALL record, for each resolved batch, the pass name (`exact` or `tolerance`) that produced the resolution.
6. WHEN multiple Bank_Statement rows share the same `utr` value, THE Deterministic_Matcher SHALL flag all such rows as `DATA_INSUFFICIENT` and SHALL NOT attempt to match them against any settlement batch.
7. WHEN a batch remains unresolved after the tolerance pass, its UTR is found, and the bank credit is short of the net by an amount equal to exactly one of — one settled row's `fee`, one settled row's `tax`, the batch's total `fee`, or the batch's total `tax` — THE Deterministic_Matcher (deduction pass) SHALL classify the batch's settled payment rows as `matched` with category `FEE_DEDUCTION` or `TAX_DEDUCTION`, `resolved_by="deduction"`, and a rationale naming the duplicated deduction. IF the shortfall matches more than one distinct explanation, or the bank credit exceeds the net, THEN the batch SHALL stay unresolved.

---

### Requirement 3: Cross-Period Refund Tracer

**User Story:** As a reconciliation operator, I want refunds that land in a later settlement period to be traced and linked back to the originating transaction, so that cross-period refunds do not appear as unexplained variances.

#### Acceptance Criteria

1. WHEN a settlement batch remains unresolved after the exact and tolerance passes, THE Refund_Tracer SHALL search period N+1 first, then period N+2, for Bank_Statement rows whose `credit_amount` equals the negative of a refund row's `amount` (a deduction). Refund rows and on-hold rows of batches already matched by the exact or tolerance pass are also traced.
2. WHEN the Refund_Tracer finds one or more matching adjacent-period bank rows across N+1 and N+2, THE Refund_Tracer SHALL select the match from the earliest period (N+1 before N+2) and, within the same period, the first occurrence by `value_date`; THE Refund_Tracer SHALL then classify the originating refund row as `matched` with category `CROSS_PERIOD_REFUND` and record the selected bank `utr`.
3. IF the Refund_Tracer finds no matching adjacent-period bank row for a refund row, THEN THE Refund_Tracer SHALL leave the row unresolved for downstream classification.
4. THE Refund_Tracer SHALL NOT modify the resolution of any row already classified by the exact or tolerance pass.
5. WHEN a Bank_Statement row has already been consumed as a match for a previous refund row in the same Refund_Tracer pass, THE Refund_Tracer SHALL NOT reuse that bank row as a match for any subsequent refund row.

---

### Requirement 4: State Classifier (Triage)

**User Story:** As a reconciliation operator, I want unmatched transactions that have a known structural reason for being unresolved to be automatically triaged, so that they do not reach the AI agent unnecessarily.

#### Acceptance Criteria

1. WHEN a transaction row remains unresolved after the exact, tolerance, and cross-period refund passes, and `settled_at` is null and the as_of date is within the expected settlement window for its `method` — where T+0 is anchored to `created_at`, UPI window is T+1, card window is T+2, and the window deadline is extended by one business day for each weekend day or system-configured public holiday that falls within the expected window — THE State_Classifier SHALL classify the row as `pending` with category `PENDING_SETTLEMENT`.
2. WHEN a transaction row remains unresolved and `dispute_id` is non-null and the dispute status is not `CLOSED` or `RESOLVED`, THE State_Classifier SHALL classify the row as `exception` with category `DISPUTED`.
3. WHEN a transaction row remains unresolved and no row in `settlement_report.csv` sharing the same `settlement_id` has a non-null `settlement_utr` value, THE State_Classifier SHALL classify the row as `exception` with category `DATA_INSUFFICIENT`. The same applies when the row's `settlement_utr` is not a Bank_Statement UTR but is a proper prefix of one or more Bank_Statement UTRs (truncated UTR).
4. THE State_Classifier SHALL apply triage rules in the fixed order (pending → disputed → data_insufficient) and SHALL stop at the first matching rule, applying no further rules to that row.
5. THE `rationale` field for every classified row SHALL be a human-readable string identifying the rule name and the triggering field values (e.g., `"PENDING_SETTLEMENT: settled_at=null, method=upi, window_deadline=2024-01-03"`).
6. IF a transaction row passes all triage checks without matching any rule, THEN THE State_Classifier SHALL leave the row unresolved and pass it to the Agent_Layer without assigning any category.
7. THE State_Classifier SHALL produce a structured output record for every classified row containing: `entity_id`, `resolution`, `category`, and `rationale`.

---

### Requirement 5: Agent Reasoning Layer

**User Story:** As a reconciliation operator, I want unresolved transactions that the deterministic layer cannot explain to be reasoned about by an AI agent, so that edge cases receive a specific, explainable resolution.

#### Acceptance Criteria

1. THE Agent_Layer SHALL receive only transaction rows that remain unresolved after the Deterministic_Matcher and State_Classifier have completed all passes.
2. WHEN the Agent_Layer receives an unresolved case, THE Agent_Layer SHALL invoke the Anthropic Claude API (default `claude-sonnet-5-5`, overridable with `RECONLOOP_MODEL`; server-side refusal fallback enabled) to reason about that case.
3. THE Agent_Layer SHALL provide the agent, for each case, the full transaction row, the row's batch totals (amount, fee, tax and net over settled payment rows), candidate Bank_Statement rows (with narration) within ±3 calendar days of the transaction's `created_at` and with `credit_amount` within ±2% of the transaction's net amount or its batch's net, order metadata, and dispute status.
4. THE Agent_Layer SHALL expose three callable tools to the agent: `lookup_order(order_id)` returning order metadata, `lookup_dispute(dispute_id)` returning dispute status and timeline, and `compute_variance(candidate_pair)` returning the numeric gap and its likely composition.
5. WHEN the Agent_Layer receives a valid API response, THE Agent_Layer SHALL produce for each processed case a structured JSON record with fields: `entity_id`, `resolution` (`matched` or `exception`), `matched_bank_row` (UTR string or null), `confidence` (float 0.0–1.0), `category` (one of: `FEE_DEDUCTION`, `TAX_DEDUCTION`, `ROUNDING`, `PARTIAL_PAYMENT`, `CROSS_PERIOD_REFUND`, `REFERENCE_MISMATCH`, `PENDING_SETTLEMENT`, `DISPUTED`, `DATA_INSUFFICIENT`, `UNEXPLAINED`), `rationale` (one plain-language sentence).
6. IF the confidence value in the Agent_Layer's proposed resolution is below 0.7, THEN THE Agent_Layer SHALL set `resolution` to `exception` and SHALL NOT set `resolution` to `matched`. THE Agent_Layer SHALL also set `resolution` to `exception` when a proposed match names no bank row or uses a category that does not explain the amount (anything other than `FEE_DEDUCTION`, `TAX_DEDUCTION`, `ROUNDING`, `CROSS_PERIOD_REFUND` or `REFERENCE_MISMATCH`).
7. THE Agent_Layer SHALL load the Anthropic API key from the environment variable `ANTHROPIC_API_KEY` via python-dotenv (or another credential source the SDK supports) and SHALL NOT hardcode API credentials in any source file. WHEN no credentials are configured, the pipeline SHALL skip the agent call and record each leftover row as `exception` / `UNEXPLAINED` with confidence 0.0.
8. WHEN the Anthropic API call fails due to a network error, a timeout after 30 seconds, or a non-2xx HTTP response, THE Agent_Layer SHALL classify the transaction as `exception` with `category` `UNEXPLAINED`, `rationale` `"Agent API unavailable"`, and `confidence` 0.0.
9. THE Agent_Layer SHALL not invoke more than 10 tool calls per unresolved case; IF the tool-call budget is exhausted without a resolution, THEN THE Agent_Layer SHALL output `exception` with `category` `UNEXPLAINED` and `confidence` 0.0.

---

### Requirement 6: Unified Resolution Output

**User Story:** As a developer or auditor, I want a single consolidated output file containing the resolution for every transaction, so that the full reconciliation result can be reviewed and fed into the evaluation harness.

#### Acceptance Criteria

1. THE ReconLoop SHALL produce a single output file `reconciliation_output.json` containing one record per transaction from the Settlement_Report.
2. THE ReconLoop SHALL ensure that every record in `reconciliation_output.json` contains the fields: `entity_id`, `resolution`, `matched_bank_row`, `confidence`, `category`, `rationale`, and `resolved_by` (indicating which layer resolved it, with allowed values: `exact`, `tolerance`, `deduction`, `refund_tracer`, `state_classifier`, or `agent`).
3. THE ReconLoop SHALL NOT leave any transaction without a resolution; IF a transaction row reaches the end of the pipeline without any layer assigning a resolution, THEN THE ReconLoop SHALL write the record with `resolution="unresolved"`, `confidence=0.0`, `matched_bank_row=null`, and `category=UNEXPLAINED`.
4. WHEN a transaction is resolved by the Deterministic_Matcher (exact or tolerance pass), THE ReconLoop SHALL assign `confidence` a value of 1.0 for that record. WHEN a transaction is resolved by the Refund_Tracer, THE ReconLoop SHALL assign `confidence` a value of 1.0. WHEN a transaction is resolved by the State_Classifier, THE ReconLoop SHALL assign `confidence` a value of 1.0. WHEN a transaction is resolved by the Agent_Layer, THE ReconLoop SHALL assign `confidence` the value returned by the API.

---

### Requirement 7: Evaluation Harness

**User Story:** As a developer validating ReconLoop, I want an automated harness that compares output against ground truth and reports measured accuracy, so that the match rate and exception categories are auditable.

#### Acceptance Criteria

1. THE Evaluation_Harness SHALL map each output record's (`resolution`, `category`) onto the ground-truth vocabulary (`exception`+`DISPUTED` → `disputed`, `exception`+`DATA_INSUFFICIENT` → `data_insufficient`, other `exception` → `unexplained`), SHALL count a `matched` prediction as correct only when `matched_bank_row` equals the ground-truth `bank_utr`, and SHALL read `ground_truth.json` and `reconciliation_output.json` and compute: overall match rate (percentage of transactions with correct classification), precision and recall on `matched` transactions — where precision = TP / (TP + FP), TP = transactions classified `matched` by ReconLoop AND correct per ground truth, FP = transactions classified `matched` by ReconLoop BUT incorrect per ground truth, recall = TP / (TP + FN), and FN = transactions that should be `matched` per ground truth but classified otherwise by ReconLoop — and a per-category breakdown of correct vs. incorrect classifications.
2. THE Evaluation_Harness SHALL produce `metrics.json` with top-level keys: `match_rate` (float), `precision` (float), `recall` (float), `per_category` (object keyed by category name with keys `correct` and `incorrect` counts), `confusion_cases` (array of objects with `entity_id`, `predicted`, `actual`), and `per_case` (correct / incorrect counts per ground-truth `case` tag).
3. THE Evaluation_Harness SHALL produce a human-readable summary to standard output listing the headline metrics and all confusion cases.
4. WHEN the computed match rate equals 100%, THE Evaluation_Harness SHALL log a warning stating that a 100% match rate is unexpected and likely indicates a bug.
5. THE Evaluation_Harness SHALL log every disagreement between ReconLoop's output and ground truth as a confusion case, including `entity_id`, ReconLoop's classification, and the correct classification.
6. THE Evaluation_Harness SHALL NOT access `ground_truth.json` during the matching or agent phases; it SHALL only be accessed during the evaluation phase.
7. WHEN `reconciliation_output.json` contains an `entity_id` not present in `ground_truth.json`, THE Evaluation_Harness SHALL log a warning for that `entity_id` and exclude it from metric calculations.
8. WHEN `ground_truth.json` contains an `entity_id` not present in `reconciliation_output.json`, THE Evaluation_Harness SHALL count that transaction as incorrectly classified and include it as a confusion case with `predicted="missing"`.

---

### Requirement 8: Reporting Dashboard

**User Story:** As a stakeholder reviewing reconciliation results, I want a visual dashboard showing headline metrics and the exception table, so that I can quickly understand the reconciliation outcome and drill into unresolved cases.

#### Acceptance Criteria

1. THE Dashboard SHALL be implemented as a Streamlit application in `dashboard/app.py` and SHALL read data from `reconciliation_output.json` and `metrics.json`.
2. THE Dashboard SHALL display headline metrics including: total transaction count, match rate, precision, recall, and per-category counts.
3. THE Dashboard SHALL display an exception table with columns `entity_id`, `category`, `rationale`, and `confidence`, filterable by `category`; IF no rows match the selected category filter, THEN THE Dashboard SHALL display the message "No exceptions in this category" rather than an empty table.
4. WHEN the user activates the "Agent-Only Resolutions" toggle, THE Dashboard SHALL display only records from `reconciliation_output.json` where `resolved_by` equals `"agent"`; WHEN the toggle is deactivated, THE Dashboard SHALL display all records in the exception table without the `resolved_by` filter.
5. WHEN `reconciliation_output.json` is absent, THE Dashboard SHALL display the message "reconciliation_output.json not found. Run the pipeline first." WHEN `metrics.json` is absent, THE Dashboard SHALL display the message "metrics.json not found. Run the eval harness first."

---

### Requirement 9: Code Quality and Project Structure

**User Story:** As a developer maintaining ReconLoop, I want consistent code quality standards enforced across the project, so that the codebase is readable, testable, and free of hardcoded secrets.

#### Acceptance Criteria

1. THE ReconLoop codebase SHALL include type hints on every function signature and docstrings on every public function and class, and SHALL have zero bare-except clauses; all exception handlers SHALL name the exception type being caught.
2. THE ReconLoop codebase SHALL load all secrets and configuration (including `ANTHROPIC_API_KEY`) exclusively from environment variables via python-dotenv; the `.env.example` file SHALL list every environment variable consumed by any module with a one-line comment describing its purpose; the `.env` file SHALL never be committed to version control.
3. THE ReconLoop codebase SHALL include unit tests in `tests/` covering the Deterministic_Matcher, Refund_Tracer, State_Classifier, and Evaluation_Harness modules, and each test module SHALL achieve a minimum line coverage of 80% for the module under test, measurable by pytest-cov.
4. THE ReconLoop codebase SHALL be organized as a single package `reconloop/` with sub-packages `data/`, `matcher/`, `agent/`, `eval/` and `dashboard/`, plus `pipeline.py` (stage orchestration) and `cli.py` (command line); tests SHALL live in `tests/`, mirroring the package layout.
5. THE ReconLoop codebase SHALL include a `requirements.txt` listing all dependencies with pinned versions.
6. THE ReconLoop codebase SHALL produce no mypy errors when run with `strict=True` on the `reconloop` package.

---

### Requirement 10: Cross-Period Refund Round-Trip (Parser/Serializer Integrity)

**User Story:** As a developer verifying data integrity, I want cross-period refund records to survive serialization and deserialization without data loss, so that the refund tracer always operates on complete information.

#### Acceptance Criteria

1. THE Data_Generator SHALL serialize all generated data to CSV and JSON using consistent encoding (UTF-8) and the exact date-time sub-format `YYYY-MM-DDTHH:MM:SS+HH:MM` (timezone-aware, UTC offset notation).
2. WHEN a CSV or JSON file produced by the Data_Generator is read back by any ReconLoop module, THE module SHALL parse all fields to their correct Python types (`int` for paise amounts, `bool` for `on_hold`/`settled`, `datetime` for timestamps, `None` for null fields); in CSV files, null fields SHALL be represented as empty strings; in JSON files, null fields SHALL be represented as JSON `null`.
3. WHEN any field in a CSV or JSON file fails to parse to its expected Python type, THE module SHALL raise a `ValueError` identifying the file path and field name, and SHALL NOT partially load the file.
4. WHEN the Data_Generator serializes a settlement record and that record is subsequently read back by any ReconLoop module, THE module SHALL produce field values identical to those originally written, with no truncation, reordering, or type coercion.
