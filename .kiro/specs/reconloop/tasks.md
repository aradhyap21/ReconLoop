# Implementation Plan: ReconLoop

## Overview

Implement the ReconLoop settlement reconciliation pipeline in Python 3.11+. Tasks follow the
pipeline dependency order: project scaffold → data layer → deterministic matchers → state
classifier → agent layer → output writer → evaluation harness → dashboard → main entry point.
Property-based tests (Hypothesis) are placed immediately after the component they exercise so
bugs are caught as early as possible. Every task references the specific requirement sub-clauses
and/or design properties it satisfies.

---

## Tasks

- [x] 1. Project scaffold and shared types
  - Create the full directory layout from design §3.6: `data/`, `matcher/`, `agent/`, `eval/`,
    `dashboard/`, `tests/`, `data/generated/`.
  - Write `pyproject.toml` (tool.pytest.ini_options, tool.mypy with `strict=True` on
    `matcher/`, `agent/`, `eval/`) and `requirements.txt` with pinned versions for:
    `anthropic`, `pandas`, `streamlit`, `hypothesis`, `pytest`, `pytest-cov`, `mypy`,
    `python-dotenv`, `python-dateutil`, `httpx`.
  - Create `.env.example` with entries for `ANTHROPIC_API_KEY` and `HOLIDAYS_JSON`, each
    with a one-line comment describing the variable.
  - Add `.gitignore` entries for `.env`, `data/generated/`, `__pycache__/`, `.mypy_cache/`,
    `.coverage`, `htmlcov/`.
  - Create `matcher/__init__.py`, `agent/__init__.py`, `eval/__init__.py`,
    `data/__init__.py`, `dashboard/__init__.py`, `tests/__init__.py`.
  - Define the shared domain literal types (`ResolutionStatus`, `CategoryCode`, `ResolvedBy`)
    in a new `shared/types.py` module so all packages can import them without circular
    dependencies.
  - _Requirements: 9.2, 9.4, 9.5_

- [x] 2. Data layer — loader (`data/loader.py`)
  - [x] 2.1 Implement `data/loader.py` with `SettlementRow`, `BankRow`, `GroundTruthEntry`
    dataclasses and the three loader functions: `load_settlement_report()`,
    `load_bank_statement()`, `load_ground_truth()`.
    - Parse timestamps with `datetime.fromisoformat()`, paise amounts with
      `int(Decimal(raw))`, booleans from `"true"/"false"` strings, nulls from empty CSV
      strings and JSON `null`.
    - On any parse failure raise `ValueError` with file path + field name; never partially
      load a file.
    - Add type hints on every function signature and docstrings on every public class and
      function; zero bare-except clauses.
    - _Requirements: 10.1, 10.2, 10.3, 10.4, 9.1, 9.6_

  - [x] 2.2 Write property test for serialization round-trip (P21)
    - **Property 21: Serialization Round-Trip**
    - Use `@st.composite` to build arbitrary `SettlementRow` objects; serialize to CSV
      and parse back; assert all fields equal originals with correct Python types.
    - Apply the same round-trip test to `ground_truth.json` and `metrics.json` JSON
      serialization.
    - Tag: `# Feature: reconloop, Property 21: Serialization round-trip`
    - `settings(max_examples=100)`
    - **Validates: Requirements 10.1, 10.2, 10.4**

  - [x] 2.3 Write property test for parse error propagation (P22)
    - **Property 22: Parse Error Propagation**
    - Generate valid `SettlementRow` dicts via Hypothesis then inject a bad-field value
      into one field; assert `load_settlement_report()` raises `ValueError` containing
      the file path and field name, and returns no rows.
    - Tag: `# Feature: reconloop, Property 22: Parse error propagation`
    - `settings(max_examples=100)`
    - **Validates: Requirements 10.3**

  - [x] 2.4 Write unit tests for `data/loader.py` (`tests/test_loader.py`)
    - Test happy-path CSV load with known fixture rows.
    - Test null handling (empty CSV string → `None`, JSON `null` → `None`).
    - Test `ValueError` on malformed datetime, non-integer amount, non-boolean flag.
    - Achieve ≥ 80% line coverage on `data/loader.py`.
    - _Requirements: 9.3_

- [x] 3. Data layer — generator (`data/generator.py`)
  - [x] 3.1 Implement `data/generator.py` `generate(seed, output_dir)` function and CLI
    (`--seed <N>`) producing `settlement_report.csv`, `bank_statement.csv`,
    `route_payouts.csv`, and `ground_truth.json`.
    - Seed both `random` and `numpy.random` with the provided seed.
    - Generate 150–300 settlement rows with all 17 required fields; embed rounding drift on
      ≥ 3 rows, ≥ 2 cross-period refund rows, 3–5% disputed rows, ≥ 1 null `settlement_utr`
      row, exactly 1 truncated-UTR collision row, exactly 1 genuinely unexplained variance
      row.
    - Compute each `bank_statement.csv` `credit_amount` as
      `Σ(amount) − Σ(fee+tax) − Σ(refund amounts)` per `settlement_id` batch.
    - Record intended resolutions in `ground_truth.json` at generation time.
    - Validate CLI: `--seed` must accept integer `N` in `[0, 2³²−1]`.
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 9.1_

  - [x] 3.2 Write property test for seed reproducibility (P1)
    - **Property 1: Seed Reproducibility**
    - For arbitrary integer seed in `[0, 2^32-1]`, call `generate(seed, dir_a)` and
      `generate(seed, dir_b)` in separate temp dirs; assert all three output files are
      byte-identical.
    - Strategy: `st.integers(min_value=0, max_value=2**32-1)`
    - Tag: `# Feature: reconloop, Property 1: Seed reproducibility`
    - `settings(max_examples=100)`
    - **Validates: Requirements 1.1**

  - [x] 3.3 Write property test for generator structural invariants (P2)
    - **Property 2: Generator Output Structural Invariants**
    - For arbitrary seed, assert: row count in [150, 300]; all 17 column names present;
      ≥ 3 rounding-drift rows; ≥ 2 cross-period refund rows; ≥ 1 null `settlement_utr`;
      exactly 1 `unexplained` in `ground_truth.json`.
    - Strategy: `st.integers(min_value=0, max_value=2**32-1)`
    - Tag: `# Feature: reconloop, Property 2: Generator structural invariants`
    - `settings(max_examples=100)`
    - **Validates: Requirements 1.2, 1.5, 1.6**

  - [x] 3.4 Write property test for bank statement amount invariant (P3)
    - **Property 3: Bank Statement Amount Invariant**
    - For arbitrary seed, for every `settlement_id` batch assert:
      `bank_credit_amount == Σ(amount) − Σ(fee+tax) − Σ(refund_amounts)` in paise.
    - Tag: `# Feature: reconloop, Property 3: Bank statement amount invariant`
    - `settings(max_examples=100)`
    - **Validates: Requirements 1.3**

- [x] 4. Deterministic matcher — exact pass (`matcher/exact.py`)
  - [x] 4.1 Implement `matcher/exact.py`: `BatchResolution` dataclass, duplicate-UTR pre-pass
    that flags affected batches as `DATA_INSUFFICIENT`, and `run_exact_pass()`.
    - Build `bank_index` only from UTRs that appear exactly once.
    - `net = Σ(amount − fee − tax)` per batch; match if `bank_row.credit_amount == net`.
    - Return `(resolved: list[BatchResolution], residual_settlement_ids: list[str])`.
    - Record `pass_name="exact"` on all resolved batches.
    - Add full type hints and docstrings; no bare-except.
    - _Requirements: 2.1, 2.2, 2.4, 2.5, 2.6, 9.1, 9.6_

  - [x] 4.2 Write property test for exact match correctness (P4)
    - **Property 4: Exact Match Correctness**
    - Generate arbitrary batches and a bank index where some UTRs match amount exactly;
      assert every exactly-matched batch is in `resolved` with `pass_name="exact"` and
      every batch with missing UTR stays in `residual`.
    - Strategy: `st.lists(SettlementRowStrategy)` combined with constructed bank index.
    - Tag: `# Feature: reconloop, Property 4: Exact match correctness`
    - `settings(max_examples=100)`
    - **Validates: Requirements 2.1, 2.2, 6.4**

  - [x] 4.3 Write property test for duplicate UTR guard (P6)
    - **Property 6: Duplicate UTR Guard**
    - Generate bank statements with two or more rows sharing the same UTR; assert none
      produce a `matched` resolution and the duplicate UTR is absent from `bank_index`.
    - Strategy: `st.lists(BankRowStrategy, min_size=2)` with forced shared UTR.
    - Tag: `# Feature: reconloop, Property 6: Duplicate UTR guard`
    - `settings(max_examples=100)`
    - **Validates: Requirements 2.6**

  - [x] 4.4 Write unit tests for `matcher/exact.py` (`tests/test_exact.py`)
    - Test exact match with known UTR and amount.
    - Test residual when UTR absent from bank index.
    - Test duplicate UTR pre-pass flagging.
    - Test batch with `settlement_utr=None` stays unresolved.
    - Achieve ≥ 80% line coverage on `matcher/exact.py`.
    - _Requirements: 9.3_

- [x] 5. Deterministic matcher — tolerance pass (`matcher/tolerance.py`)
  - [x] 5.1 Implement `matcher/tolerance.py`: `run_tolerance_pass()` applied only to residual
    batches from exact pass; accept `|net − credit_amount| ∈ {1, 2}`; annotate with
    `category="ROUNDING"`, `pass_name="tolerance"`.
    - Must not touch any batch already resolved by exact pass.
    - Full type hints, docstrings, no bare-except.
    - _Requirements: 2.3, 2.4, 2.5, 9.1, 9.6_

  - [x] 5.2 Write property test for tolerance match correctness (P5)
    - **Property 5: Tolerance Match Correctness**
    - Generate arbitrary residual batches; for each batch inject drift of exactly 1 or 2
      paise; assert all resolve as `matched` with `category="ROUNDING"` and
      `pass_name="tolerance"`; assert no batch previously resolved by exact pass appears
      in tolerance output.
    - Strategy: same `SettlementRowStrategy` + `st.integers(min_value=1, max_value=2)`.
    - Tag: `# Feature: reconloop, Property 5: Tolerance match correctness`
    - `settings(max_examples=100)`
    - **Validates: Requirements 2.3, 2.4, 6.4**

  - [x] 5.3 Write unit tests for `matcher/tolerance.py` (`tests/test_tolerance.py`)
    - Test drift=1, drift=2 both resolve correctly.
    - Test drift=3 does NOT resolve.
    - Test exact-pass exclusion: pre-resolved batch not re-processed.
    - Achieve ≥ 80% line coverage on `matcher/tolerance.py`.
    - _Requirements: 9.3_

- [x] 6. Cross-period refund tracer (`matcher/refund_tracer.py`)
  - [x] 6.1 Implement `matcher/refund_tracer.py`: `RefundTraceResolution` dataclass and
    `run_refund_tracer()`.
    - For each residual batch, identify `type=="refund"` rows and expected deduction.
    - Search `bank_rows_by_period[N+1]` then `[N+2]`; select earliest period then earliest
      `value_date` within period; mark UTR in `consumed_utrs`.
    - Must not alter resolutions already set by exact or tolerance passes.
    - Must not reuse a bank row UTR within the same tracer pass.
    - Full type hints, docstrings, no bare-except.
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 9.1, 9.6_

  - [x] 6.2 Write property test for refund tracer period selection (P7)
    - **Property 7: Refund Tracer Period Selection**
    - Generate unresolved refund rows with matching bank rows in N+1 and/or N+2; assert
      the tracer always selects N+1 before N+2 and earliest `value_date` within a period;
      assert classification is `matched` with `category="CROSS_PERIOD_REFUND"` and
      `confidence=1.0`.
    - Tag: `# Feature: reconloop, Property 7: Refund tracer period selection`
    - `settings(max_examples=100)`
    - **Validates: Requirements 3.1, 3.2, 6.4**

  - [x] 6.3 Write property test for refund tracer non-interference and no-reuse (P8)
    - **Property 8: Refund Tracer Non-Interference and No-Reuse**
    - Pre-populate `consumed_utrs` with already-resolved UTRs; run tracer; assert none of
      those UTRs appear in tracer output. Assert every `matched_bank_row` UTR value across
      all tracer resolutions is unique.
    - Tag: `# Feature: reconloop, Property 8: Refund tracer non-interference and no-reuse`
    - `settings(max_examples=100)`
    - **Validates: Requirements 3.4, 3.5**

  - [x] 6.4 Write unit tests for `matcher/refund_tracer.py` (`tests/test_refund_tracer.py`)
    - Test N+1 preferred over N+2 when both have matching rows.
    - Test earliest `value_date` selected within same period.
    - Test consumed UTR not reused for second refund row.
    - Test row with no adjacent-period match stays in residual.
    - Achieve ≥ 80% line coverage on `matcher/refund_tracer.py`.
    - _Requirements: 9.3_

- [x] 7. Checkpoint — core matchers
  - Ensure all tests pass, ask the user if questions arise.

- [x] 8. State classifier (`matcher/state_classifier.py`)
  - [x] 8.1 Implement `matcher/state_classifier.py`: `ClassifiedRow` dataclass and
    `run_state_classifier()`.
    - Apply triage in fixed order: `PENDING_SETTLEMENT` → `DISPUTED` → `DATA_INSUFFICIENT`;
      first match wins.
    - Settlement window: UPI T+1, card T+2, extend by one business day per weekend/holiday
      using `python-dateutil`; load holiday list from `HOLIDAYS_JSON` env var.
    - `DISPUTED`: `dispute_id is not None` AND dispute status not in `{"CLOSED","RESOLVED"}`.
    - `DATA_INSUFFICIENT`: no row in same batch has a non-null `settlement_utr`.
    - Produce `rationale` as `"<CATEGORY>: <triggering_fields>"` for every classified row.
    - Rows that pass all triage checks without matching pass to Agent unchanged.
    - Full type hints, docstrings, no bare-except.
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 9.1, 9.6_

  - [x] 8.2 Write property test for state classifier triage rules (P9)
    - **Property 9: State Classifier Triage Rules**
    - Generate rows satisfying each triage condition independently; assert the classifier
      assigns the correct `resolution` and `category` for each.
    - Strategy: `@st.composite` generating `SettlementRow` with controlled
      `method`, `dispute_id`, `settlement_utr` parameters.
    - Tag: `# Feature: reconloop, Property 9: State classifier triage rules`
    - `settings(max_examples=100)`
    - **Validates: Requirements 4.1, 4.2, 4.3**

  - [x] 8.3 Write property test for state classifier rule ordering (P10)
    - **Property 10: State Classifier Rule Ordering**
    - Generate rows that simultaneously satisfy `PENDING_SETTLEMENT` and `DISPUTED`
      conditions; assert classifier always assigns `PENDING_SETTLEMENT` (first rule wins).
    - Tag: `# Feature: reconloop, Property 10: State classifier rule ordering`
    - `settings(max_examples=100)`
    - **Validates: Requirements 4.4**

  - [x] 8.4 Write property test for state classifier output schema (P11)
    - **Property 11: State Classifier Output Schema**
    - For any row classified by `run_state_classifier()`, assert output record contains
      `entity_id` (str), `resolution` (one of `"pending"`, `"exception"`), `category`
      (valid `CategoryCode`), and `rationale` (non-empty string containing category name).
    - Tag: `# Feature: reconloop, Property 11: State classifier output schema`
    - `settings(max_examples=100)`
    - **Validates: Requirements 4.5, 4.7**

  - [x] 8.5 Write unit tests for `matcher/state_classifier.py`
    (`tests/test_state_classifier.py`)
    - Test UPI T+1 pending classification.
    - Test card T+2 with weekend extension.
    - Test disputed row (open dispute).
    - Test data_insufficient (all UTRs null in batch).
    - Test row passing all checks → unresolved (passes to agent).
    - Achieve ≥ 80% line coverage on `matcher/state_classifier.py`.
    - _Requirements: 9.3_

- [x] 9. Agent tools (`agent/tools.py`)
  - [x] 9.1 Implement `agent/tools.py` with `lookup_order()`, `lookup_dispute()`,
    `compute_variance()` functions and a `ToolRegistry` dict mapping tool names to callables.
    - `lookup_order(order_id)` → order metadata dict (amount, currency, status, created_at,
      customer_email).
    - `lookup_dispute(dispute_id)` → dispute status dict (status, opened_at, closed_at,
      reason, amount).
    - `compute_variance(candidate_pair)` → numeric gap and composition dict
      (fee_deduction, tax_deduction, rounding).
    - Define Anthropic tool schema dicts for all three tools (name, description,
      input_schema).
    - Full type hints, docstrings.
    - _Requirements: 5.4, 9.1_

- [x] 10. Agent reasoning layer (`agent/agent.py`)
  - [x] 10.1 Implement `agent/agent.py`: `AgentResolution` dataclass and `run_agent_layer()`.
    - Load `ANTHROPIC_API_KEY` from environment via `python-dotenv`; never hardcode.
    - Build candidate bank rows per case: `|value_date − created_at.date()| ≤ 3` days AND
      `|credit_amount − net| / net ≤ 0.02`.
    - Agentic loop: call `anthropic_client.messages.create(model="claude-sonnet-4-5")` with
      tool definitions from `tools.py`; dispatch tool calls via `ToolRegistry`; max 10 tool
      calls per case.
    - Parse final text response into `AgentResolution`; enforce `confidence < 0.7` →
      `resolution="exception"`.
    - On `anthropic.APIError` or `httpx.TimeoutException` (30 s timeout): return
      `resolution="exception"`, `category="UNEXPLAINED"`, `confidence=0.0`,
      `rationale="Agent API unavailable"`.
    - On tool-budget exhaustion: same `UNEXPLAINED` fallback.
    - Full type hints, docstrings, no bare-except (catch named exception types only).
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 5.8, 5.9, 9.1, 9.6_

  - [x] 10.2 Write property test for agent candidate filtering (P12)
    - **Property 12: Agent Candidate Filtering**
    - Generate arbitrary transaction rows and lists of bank rows with varied dates and
      amounts; assert that `_build_candidates()` returns only rows where
      `|value_date − created_at.date()| ≤ 3` AND `|credit_amount − net| / net ≤ 0.02`.
    - Tag: `# Feature: reconloop, Property 12: Agent candidate filtering`
    - `settings(max_examples=100)`
    - **Validates: Requirements 5.3**

  - [x] 10.3 Write property test for agent resolution schema (P13)
    - **Property 13: Agent Resolution Schema**
    - Mock the Anthropic client to return varied valid responses; assert every produced
      `AgentResolution` contains all six required fields with correct types and
      `confidence ∈ [0.0, 1.0]`.
    - Strategy: mocked API responses via Hypothesis.
    - Tag: `# Feature: reconloop, Property 13: Agent resolution schema`
    - `settings(max_examples=100)`
    - **Validates: Requirements 5.5**

  - [x] 10.4 Write property test for agent confidence threshold (P14)
    - **Property 14: Agent Confidence Threshold**
    - Generate mocked API responses where raw confidence is in `[0.0, 0.699...]`; assert
      final `resolution` is always `"exception"` regardless of model's proposal.
    - Strategy: `st.floats(min_value=0.0, max_value=0.6999)`.
    - Tag: `# Feature: reconloop, Property 14: Agent confidence threshold`
    - `settings(max_examples=100)`
    - **Validates: Requirements 5.6**

  - [x] 10.5 Write property test for agent error handling (P15)
    - **Property 15: Agent Error Handling**
    - Parametrize over network error, timeout, and non-2xx HTTP error; assert output is
      `resolution="exception"`, `category="UNEXPLAINED"`, `confidence=0.0`,
      `rationale="Agent API unavailable"`.
    - Tag: `# Feature: reconloop, Property 15: Agent error handling`
    - `settings(max_examples=100)`
    - **Validates: Requirements 5.8**

  - [x] 10.6 Write property test for agent tool budget (P16)
    - **Property 16: Agent Tool Budget**
    - Mock the API to always return a tool call (never resolve); assert loop terminates
      after exactly 10 tool calls and returns `resolution="exception"`,
      `category="UNEXPLAINED"`, `confidence=0.0`.
    - Tag: `# Feature: reconloop, Property 16: Agent tool budget`
    - `settings(max_examples=100)`
    - **Validates: Requirements 5.9**

  - [x] 10.7 Write unit tests for `agent/agent.py` and `agent/tools.py` (`tests/test_agent.py`)
    - Test happy-path resolution with mocked Anthropic client returning high-confidence
      `matched` response.
    - Test confidence < 0.7 forces `exception`.
    - Test API timeout → `UNEXPLAINED` fallback.
    - Test tool-budget exhaustion at exactly 10 calls.
    - Test candidate filtering with known fixture rows.
    - Achieve ≥ 80% line coverage on `agent/agent.py` and `agent/tools.py`.
    - _Requirements: 9.3_

- [x] 11. Checkpoint — agent layer
  - Ensure all tests pass, ask the user if questions arise.

- [x] 12. Output writer (`eval/output_writer.py`)
  - [x] 12.1 Implement `eval/output_writer.py`: `OutputRecord` dataclass and `write_output()`.
    - Write `reconciliation_output.json` as a JSON array (UTF-8, indent=2) with one record
      per transaction containing all seven required fields.
    - Assign `confidence=1.0` for `resolved_by` in `{"exact","tolerance","refund_tracer",
      "state_classifier"}`; use API-returned confidence for `resolved_by="agent"`.
    - Fallback: any transaction without a resolution → `resolution="unresolved"`,
      `confidence=0.0`, `category="UNEXPLAINED"`, `matched_bank_row=null`.
    - Enforce invariant: `matched_bank_row` is non-null iff `resolution=="matched"`.
    - Full type hints, docstrings.
    - _Requirements: 6.1, 6.2, 6.3, 6.4, 9.1_

  - [x] 12.2 Write property test for output completeness and schema (P17)
    - **Property 17: Output Completeness and Schema**
    - Generate a dataset of N arbitrary `OutputRecord` objects; write and re-read; assert
      exactly N records with unique `entity_id` values, all seven fields present, no nulls
      except `matched_bank_row` where `resolution ≠ "matched"`, and `resolved_by` is a
      valid literal.
    - Strategy: `st.lists(ResolutionStrategy)`.
    - Tag: `# Feature: reconloop, Property 17: Output completeness and schema`
    - `settings(max_examples=100)`
    - **Validates: Requirements 6.1, 6.2, 6.3**

  - [x] 12.3 Write property test for confidence assignment by layer (P18)
    - **Property 18: Confidence Assignment by Layer**
    - For records with every `resolved_by` value, assert `confidence==1.0` for deterministic
      layers and the API-returned value for `"agent"`.
    - Strategy: all five `ResolvedBy` values with varied confidence inputs.
    - Tag: `# Feature: reconloop, Property 18: Confidence assignment by layer`
    - `settings(max_examples=100)`
    - **Validates: Requirements 6.4**

  - [x] 12.4 Write unit tests for `eval/output_writer.py` (`tests/test_output_writer.py`)
    - Test a 5-record write produces valid JSON with all fields.
    - Test fallback record for a transaction with no resolution.
    - Test `matched_bank_row` null/non-null invariant.
    - Achieve ≥ 80% line coverage on `eval/output_writer.py`.
    - _Requirements: 9.3_

- [x] 13. Evaluation harness (`eval/harness.py`)
  - [x] 13.1 Implement `eval/harness.py`: `MetricsReport` dataclass and `evaluate()`.
    - Compute `TP`, `FP`, `FN`, `precision`, `recall`, `match_rate` using the formulae
      from design §2.10.
    - Produce `metrics.json` with top-level keys: `match_rate`, `precision`, `recall`,
      `per_category`, `confusion_cases`.
    - Print human-readable summary to stdout listing headline metrics and all confusion
      cases.
    - `100%` match rate → `logging.warning("100% match rate detected — likely a bug")`.
    - Extra entity_id in output → log warning + exclude from metrics.
    - Missing entity_id in output → count as incorrect; add to `confusion_cases` with
      `predicted="missing"`.
    - Must NOT access `ground_truth.json` during matching or agent phases.
    - Full type hints, docstrings, no bare-except.
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7, 7.8, 9.1, 9.6_

  - [x] 13.2 Write property test for evaluation metric formulas (P19)
    - **Property 19: Evaluation Metric Formulas**
    - Generate arbitrary lists of `(predicted, actual)` classification pairs; compute
      expected `TP`, `FP`, `FN`, `precision`, `recall`, `match_rate` from first principles;
      assert harness produces identical values.
    - Strategy: `st.lists(PredictionStrategy)`.
    - Tag: `# Feature: reconloop, Property 19: Evaluation metric formulas`
    - `settings(max_examples=100)`
    - **Validates: Requirements 7.1**

  - [x] 13.3 Write property test for confusion case completeness (P20)
    - **Property 20: Confusion Case Completeness**
    - Generate ground truth and output with varied overlap; assert every mismatched
      `entity_id` appears in `confusion_cases`; assert entity_ids in ground truth but
      absent from output appear with `predicted="missing"`.
    - Tag: `# Feature: reconloop, Property 20: Confusion case completeness`
    - `settings(max_examples=100)`
    - **Validates: Requirements 7.5, 7.8**

  - [x] 13.4 Write unit tests for `eval/harness.py` (`tests/test_harness.py`)
    - Test known precision/recall values from a hand-crafted 10-row fixture.
    - Test `100%` match rate warning is logged.
    - Test extra entity_id in output is skipped with warning.
    - Test missing entity_id counted as `predicted="missing"` confusion case.
    - Achieve ≥ 80% line coverage on `eval/harness.py`.
    - _Requirements: 9.3_

- [x] 14. Checkpoint — eval layer
  - Ensure all tests pass, ask the user if questions arise.

- [x] 15. Streamlit dashboard (`dashboard/app.py`)
  - [x] 15.1 Implement `dashboard/app.py` as a single-file Streamlit application.
    - Header: "ReconLoop — Settlement Reconciliation Dashboard".
    - Metrics row: `st.metric` tiles for total transactions, match rate, precision, recall.
    - Per-category bar chart: `st.bar_chart` of per-category counts from `metrics.json`.
    - Exception table: columns `entity_id`, `category`, `rationale`, `confidence`;
      filterable by category via `st.selectbox`; show "No exceptions in this category"
      when no rows match filter.
    - Agent-Only toggle: `st.toggle`; when on, filter table to `resolved_by=="agent"` only.
    - File-not-found guards: `st.error` with specific message for each missing file
      (`reconciliation_output.json` and `metrics.json`); app must not crash.
    - Malformed JSON → `st.error("Failed to parse file — check pipeline output")`.
    - _Requirements: 8.1, 8.2, 8.3, 8.4, 8.5_

  - [x] 15.2 Write unit tests for `dashboard/app.py` (`tests/test_dashboard.py`)
    - Test `st.error` is called with the correct message when each output file is absent.
    - Test exception table shows "No exceptions in this category" when filter produces
      empty result.
    - Test Agent-Only toggle correctly filters `resolved_by=="agent"` rows.
    - Achieve ≥ 80% line coverage on `dashboard/app.py`.
    - _Requirements: 9.3_

- [x] 16. Pipeline entry point (`main.py`)
  - [x] 16.1 Implement `main.py` wiring all pipeline stages in order:
    1. Parse CLI args (`--seed`, `--data-dir`, `--output-dir`); load `.env` via
       `python-dotenv`.
    2. Call `generate(seed, data_dir)` to produce input files.
    3. Call `load_settlement_report()`, `load_bank_statement()` via `data/loader.py`.
    4. Run `run_exact_pass()` → `run_tolerance_pass()` → `run_refund_tracer()` →
       `run_state_classifier()` → `run_agent_layer()`.
    5. Collect all resolutions into `OutputRecord` objects and call `write_output()`.
    6. Call `evaluate()` to produce `metrics.json` and print summary.
    7. Configure `logging` at `INFO` level (root logger); `DEBUG` level for deterministic
       passes.
    8. Exit with code 0 on success, non-zero on any fatal error with full traceback logged.
    - _Requirements: 6.1, 6.2, 6.3, 7.6, 9.1, 9.2_

  - [x] 16.2 Write integration test for full pipeline (`tests/test_integration.py`)
    - Call `generate(seed=42)` to produce a reproducible dataset; run the full pipeline
      end-to-end with a mocked Anthropic client; assert `reconciliation_output.json`
      contains exactly the expected number of records; assert `metrics.json` is valid and
      `match_rate > 0`.
    - _Requirements: 9.3_

- [x] 17. Type checking and coverage gate
  - [x] 17.1 Run `mypy --strict matcher/ agent/ eval/` and fix all reported errors so the
    command exits with code 0.
    - Ensure all function signatures have type hints and all public classes/functions have
      docstrings in `matcher/`, `agent/`, and `eval/`.
    - _Requirements: 9.1, 9.6_

  - [x] 17.2 Run `pytest tests/ --cov=matcher --cov=agent --cov=eval --cov=data
    --cov-report=term-missing` and verify each module reaches ≥ 80% line coverage.
    - Fix any coverage gaps by adding targeted unit tests.
    - _Requirements: 9.3_

- [x] 18. Final checkpoint — Ensure all tests pass
  - Run `pytest tests/ --cov=matcher --cov=agent --cov=eval --cov=data --cov-report=term-missing`
    and `mypy --strict matcher/ agent/ eval/`.
  - Ensure all tests pass, ask the user if questions arise.

- [x] 19. Deduction pass (`reconloop/matcher/deduction.py`)
  - `run_deduction_pass()` after the tolerance pass: close a batch when the bank credit is
    short by exactly one row's fee/tax or the batch's total fee/tax; ambiguous or negative
    shortfalls stay residual; `resolved_by="deduction"`.
  - Unit + property tests in `tests/matcher/test_deduction.py`.
  - _Requirements: 2.7_

- [x] 20. Harder synthetic cases for the agent
  - Generator: UTR-typo, UTR-in-narration and short-credit (decoy) batches; `case` tag on every
    ground-truth entry.
  - Agent: batch totals and narration in the prompt, candidates by row or batch net,
    `REFERENCE_MISMATCH` category, matches only with an explaining category.
  - Harness: `per_case` breakdown in `metrics.json` and the printed summary.
  - _Requirements: 1.4, 1.6, 5.3, 5.5, 5.6, 7.2_

---

## Notes

- **Status (2026-12-15): all tasks complete.** 241 tests pass; `mypy --strict` is clean on
  `matcher/`, `agent/`, `eval/`; every module is above 90 % line coverage. The data model was
  corrected while finishing (see `docs/PRD.md` → Resolved decisions): settled-payment nets,
  bank-side rounding drift, negative refund adjustment rows, `as_of`-based pending rule,
  truncated-UTR detection and harness label normalisation.

- Tasks marked with `*` are optional and can be skipped for faster MVP delivery.
- Each task references specific requirements sub-clauses and design properties for full traceability.
- Property tests use `settings(max_examples=100)` and must be tagged with
  `# Feature: reconloop, Property N: <title>` per the testing strategy in the design doc.
- The Anthropic client is always injected via constructor / function parameter — never
  instantiated inside matcher or eval modules — so tests can mock it without patching imports.
- All secrets (`ANTHROPIC_API_KEY`, `HOLIDAYS_JSON`) are loaded exclusively from the environment
  via `python-dotenv`; the `.env` file must never be committed.
- `data/generated/` is gitignored; the pipeline regenerates it from seed on every run.
- Checkpoints at tasks 7, 11, 14, and 18 ensure incremental validation at each major layer boundary.

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1"] },
    { "id": 1, "tasks": ["2.1", "3.1"] },
    { "id": 2, "tasks": ["2.2", "2.3", "2.4", "3.2", "3.3", "3.4", "4.1"] },
    { "id": 3, "tasks": ["4.2", "4.3", "4.4", "5.1"] },
    { "id": 4, "tasks": ["5.2", "5.3", "6.1"] },
    { "id": 5, "tasks": ["6.2", "6.3", "6.4", "8.1"] },
    { "id": 6, "tasks": ["8.2", "8.3", "8.4", "8.5", "9.1"] },
    { "id": 7, "tasks": ["10.1"] },
    { "id": 8, "tasks": ["10.2", "10.3", "10.4", "10.5", "10.6", "10.7", "12.1"] },
    { "id": 9, "tasks": ["12.2", "12.3", "12.4", "13.1"] },
    { "id": 10, "tasks": ["13.2", "13.3", "13.4", "15.1"] },
    { "id": 11, "tasks": ["15.2", "16.1"] },
    { "id": 12, "tasks": ["16.2", "17.1"] },
    { "id": 13, "tasks": ["17.2"] }
  ]
}
```
