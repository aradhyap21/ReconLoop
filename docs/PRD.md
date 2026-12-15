# PRD — ReconLoop: Settlement Reconciliation Agent

| | |
|---|---|
| **Status** | v1 complete — all P0 and P1 requirements built and tested |
| **Context** | Razorpay AI Buildathon, Track 04: AI Finance Controller |
| **Last updated** | 2026-12-15 |
| **Source specs** | `.kiro/specs/reconloop/requirements.md`, `design.md`, `tasks.md` |

> This PRD covers the product: why it exists, who it's for, what counts as success, and what's in and out of scope. The Kiro specs remain the source for engineering detail (acceptance criteria per clause, correctness properties P1–P22). Where this document and the specs disagree, the conflict is listed under **Open Questions**.

---

## 1. Problem Statement

Merchants on Razorpay get one bank credit per settlement batch. Finance teams then have to tie each credit back to the dozens of payments, refunds, fees and taxes inside that batch. The figures rarely line up exactly: MDR + GST rounding drifts by a few paise, UPI and cards settle on different lags (T+1 vs T+2), refunds land in a later period, disputes put funds on hold, and UTRs arrive missing or truncated. Today this is a manual spreadsheet task. Small breaks either get written off or eat hours of analyst time, and most "auto-reconciliation" tools report match rates that nobody can audit.

**ReconLoop** closes every match it can prove with deterministic rules and sends only the leftover cases to an AI agent. Every transaction ends with a specific category, a written reason, and the name of the layer that decided it. The system is also scored against a ground-truth answer key, so the match rate it reports is measured, not claimed.

---

## 2. Goals

| # | Goal | Type | How we'll know |
|---|---|---|---|
| G1 | **No transaction is silently dropped.** Every row ends with a resolution, category, reason and `resolved_by`. | User | 100% of settlement rows appear in `reconciliation_output.json`; zero rows with an empty reason |
| G2 | **Matches can be trusted.** A false "matched" is the costliest error, because it hides real money gaps. | User | Precision on `matched` ≥ 0.99 on the reference dataset |
| G3 | **Rules first, AI only for the leftovers.** | Business (cost) | ≥ 85% of rows closed before the agent layer; agent called on ≤ 15% of rows |
| G4 | **Honest, auditable accuracy.** | Business (trust / judging) | Harness reports match rate, precision, recall, per-category breakdown and every confusion case; it never reads ground truth during matching |
| G5 | **Fast to demo and reproduce.** | Business (judging) | One command (`python -m reconloop --seed 42`) produces identical output on any machine in < 2 min (excluding API latency) |

---

## 3. Non-Goals (v1)

| Non-goal | Why it's out |
|---|---|
| **Live Razorpay / bank API integration** | v1 runs on seeded synthetic CSVs. Real credentials, PII and rate limits add risk without adding to what the demo proves. |
| **Auto-posting journal entries or writing back to an ERP/ledger** | ReconLoop recommends and explains; a human stays the controller. Writing to a ledger is a separate trust and compliance step. |
| **Route payouts (Source C) reconciliation** | Marked stretch in the requirements. The generator can emit `route_payouts.csv`, but no matcher uses it in v1. |
| **Multi-currency, FX, international settlements** | All amounts are INR in paise. FX brings different fee logic and rounding rules. |
| **Exception workflow (assign, comment, resolve, SLA)** | The dashboard is read-only. A case-management UI is its own product. |
| **Self-tuning rules or learning from operator feedback** | Needs real labelled history; premature for a synthetic-data MVP. |

---

## 4. Personas & User Stories

### Persona A — Reconciliation Operator (finance ops analyst)
Runs the daily recon and owns the exception queue.

1. As an operator, I want batches whose bank credit equals the net settlement to be closed automatically, so that I only look at real breaks.
2. As an operator, I want paise-level rounding drift accepted and labelled `ROUNDING`, so that it doesn't flood my queue.
3. As an operator, I want a refund whose bank deduction lands in the next period or the one after (N+1/N+2) linked back to the original transaction, so that it doesn't show up as an unexplained gap.
4. As an operator, I want transactions still inside their settlement window marked `pending` rather than as exceptions, so that I don't chase money that simply hasn't arrived yet.
5. As an operator, I want open disputes and batches with no UTR flagged with their own categories, so that I can send them to the right team.
6. As an operator, I want each AI-resolved case to show a confidence score and a one-sentence reason, so that I can decide quickly whether to accept it.
7. *(Edge)* As an operator, when the AI service is down or can't decide within its tool budget, I want the case marked `UNEXPLAINED` with confidence 0, so that a failure is never shown as a match.
8. *(Edge)* As an operator, when two bank rows share a UTR, I want both flagged `DATA_INSUFFICIENT` rather than matched to the wrong batch.

### Persona B — Finance Controller / Auditor
Signs off on the books and must be able to defend each decision.

9. As an auditor, I want every record to show which layer resolved it (`exact`, `tolerance`, `refund_tracer`, `state_classifier`, `agent`), so that I can trace any decision to a rule or a model response.
10. As an auditor, I want the reason to name the rule and the field values that triggered it, so that I can check it by hand.
11. As a controller, I want a measured match rate with precision and recall, so that I know how far to trust the automation.

### Persona C — Stakeholder / Buildathon Judge
Wants to understand the result in under a minute.

12. As a reviewer, I want a dashboard with headline metrics and a filterable exception table, so that I can see the outcome at a glance and open the hard cases.
13. As a reviewer, I want to see only the agent-resolved rows, so that I can judge what the AI added on top of the rules.
14. *(Edge)* As a reviewer, if the pipeline hasn't been run, I want the dashboard to say so clearly instead of crashing.

### Persona D — Developer
15. As a developer, I want seeded, byte-identical synthetic data, so that results compare across runs and machines.

---

## 5. Requirements

Status key: ✅ built and tested

### P0 — Must-have (cannot ship without)

| ID | Requirement | Status | Acceptance criteria (summary) | Spec ref |
|---|---|---|---|---|
| P0-1 | **Seeded synthetic data generator** with all the required messiness built in | ✅ | 150–300 rows; same `--seed` ⇒ byte-identical files; ≥3 rounding-drift rows, ≥2 cross-period refunds, 3–5% disputed, ≥1 null UTR, 1 truncated-UTR collision, exactly 1 genuinely unexplained row | Req 1, P1–P3 |
| P0-2 | **Strict loader**: typed parsing, no partial loads | ✅ | Bad field ⇒ `ValueError` naming the file and field; write-then-read returns identical values | Req 10, P21–P22 |
| P0-3 | **Exact + tolerance matching** per settlement batch | ✅ | Net = Σ(amount − fee − tax); exact match first, then \|diff\| ∈ {1,2} paise ⇒ `ROUNDING`; duplicate bank UTRs never matched | Req 2, P4–P6 |
| P0-4 | **Cross-period refund tracer** | ✅ | Searches N+1 then N+2, earliest `value_date` within a period; never reuses a bank row; never overrides an earlier pass | Req 3, P7–P8 |
| P0-5 | **State classifier (triage)** | ✅ | Fixed order pending → disputed → data_insufficient; settlement window extended for weekends/holidays; reason = `"<RULE>: <fields>"` | Req 4, P9–P11 |
| P0-6 | **Agent reasoning layer** for the leftover rows only | ✅ | Tools: `lookup_order`, `lookup_dispute`, `compute_variance`; ≤10 tool calls per case; confidence < 0.7 ⇒ forced `exception`; API failure ⇒ `UNEXPLAINED`/0.0; key read only from env | Req 5, P12–P16 |
| P0-7 | **Unified output file** | ✅ | One record per transaction with 7 fields; deterministic layers ⇒ confidence 1.0; any row still unassigned ⇒ `unresolved`/`UNEXPLAINED` | Req 6, P17–P18 |
| P0-8 | **Evaluation harness** | ✅ | `metrics.json` with match_rate, precision, recall, per_category, confusion_cases; warns on 100% match rate; missing rows count as `predicted="missing"` | Req 7, P19–P20 |
| P0-9 | **One-command pipeline entry point** (`python -m reconloop`) | ✅ | `--seed`, `--data-dir`, `--output-dir`; runs generate → load → 5 resolution passes → write → evaluate; exit 0 on success, non-zero with traceback on fatal error | Task 16.1 |
| P0-10 | **End-to-end integration test** | ✅ | Seed 42 + mocked Claude client ⇒ correct record count, valid `metrics.json`, match_rate > 0 | Task 16.2 |
| P0-11 | **Ground-truth isolation** | ✅ | `ground_truth.json` opened only in the eval phase; integration test asserts it isn't read during matching | Req 7.6 |

### P1 — Nice-to-have (strongly wanted for the demo)

| ID | Requirement | Status | Acceptance criteria (summary) | Spec ref |
|---|---|---|---|---|
| P1-1 | **Streamlit dashboard** | ✅ | Metric tiles (total, match rate, precision, recall); per-category chart; exception table filterable by category with "No exceptions in this category" when empty; Agent-Only toggle; clear messages when an input file is missing or malformed | Req 8, Task 15 |
| P1-2 | **Quality gates**: `mypy --strict` clean on the `reconloop` package; ≥80% line coverage per module | ✅ | Both commands exit 0 in CI | Req 9.3, 9.6, Task 17 |
| P1-3 | **Run cost & latency summary**: agent calls, tool calls, tokens and wall-clock time printed and saved to `run_summary.json` | ✅ | Pipeline prints `agent_cases`, `tool_calls`, `input/output tokens`, `elapsed_s` | Proposed — supports G3/G5 |
| P1-4 | **Agent transcript per case**: tool calls and model reasoning saved to `agent_traces/<entity_id>.json`, linked from the dashboard row | ✅ | Every `resolved_by=agent` row has a trace file | Proposed — supports Persona B |

### P2 — Future considerations (design for, don't build)

| ID | Consideration | Architectural implication now |
|---|---|---|
| P2-1 | Route payouts (Source C) as a third reconciliation leg | Keep the matcher interfaces source-agnostic (batch in → resolutions out) |
| P2-2 | Live ingestion from Razorpay Settlements API and bank feeds | Keep the loader behind a `DataSet` interface so CSV is just one adapter |
| P2-3 | Operator accept/reject feedback that tunes thresholds | Keep `confidence`, `category` and the reason as structured fields, not free text |
| P2-4 | Multi-currency settlements | Amounts stay integers in the smallest unit; don't hard-code INR/paise in the matchers |
| P2-5 | Scheduled daily runs with alerting on new unexplained variance | Pipeline must stay idempotent and runnable headless |

---

## 6. Success Metrics

Evaluated on the reference dataset (`--seed 42`) and a sweep of 20 random seeds.

### Leading indicators (per run, measured by `metrics.json` and run logs)

| Metric | Success | Stretch | Measurement |
|---|---|---|---|
| Overall match rate (correct classification, all categories) | ≥ 95% | ≥ 98% (100% triggers the "likely bug" warning by design) | `metrics.json.match_rate` |
| Precision on `matched` | ≥ 0.99 | 1.00 | `metrics.json.precision` |
| Recall on `matched` | ≥ 0.95 | ≥ 0.98 | `metrics.json.recall` |
| Rows closed by deterministic layers | ≥ 85% | ≥ 92% | count of `resolved_by ≠ agent` / total |
| Rows left `unresolved` at end of pipeline | 0 | 0 | `resolution == "unresolved"` count |
| Agent calls that fall back on error or budget | ≤ 5% of agent cases | 0% | count of reason `"Agent API unavailable"` or budget-exhausted |
| End-to-end runtime | < 2 min | < 60 s | wall clock, excluding the network wait on the agent |

### Lagging indicators (post-buildathon / pilot)

| Metric | Target | Notes |
|---|---|---|
| Analyst time per daily recon | −70% vs. manual baseline | Needs a pilot merchant |
| Operator acceptance rate of agent resolutions | ≥ 80% | Needs the feedback loop (P2-3) |
| Unexplained-variance write-offs | −50% | Finance KPI; requires real data |

---

## 7. Resolved Decisions

All open questions from the draft were settled while finishing v1.

| # | Question | Decision |
|---|---|---|
| Q1 | Rounding drift cancelled out; "₹1–2" vs paise | Drift is now applied to the **bank credit** of 3 batches, so the tolerance pass really fires (17 rows on seed 42). Units are paise everywhere. |
| Q1b | Refunds and the batch net | A batch's credit (and the matcher's net) covers **settled payment rows only**. Each refund is deducted by its own bank adjustment row with a **negative** `credit_amount` in period N+1 or N+2; the refund tracer matches `credit_amount == −refund.amount`. |
| Q1c | No pending rows | The generator adds a batch created on the statement's last day that hasn't settled. The pending rule now uses an **as_of date** (default: last bank value date, `--as-of` to override) instead of today, and only applies to unsettled rows. |
| — | Disputed rows were matched as part of their batch | On-hold rows are excluded from the batch credit and the matcher, so they fall through to the state classifier → `DISPUTED`. |
| — | Truncated-UTR batch matched exactly | The report now carries a 7-char prefix shared by two bank UTRs; the state classifier flags a non-bank UTR that prefixes bank UTRs as `DATA_INSUFFICIENT`. |
| Q2 | Output vs ground-truth vocabulary | The harness maps (`resolution`, `category`) to ground-truth labels via `canonical_label()`, and a `matched` prediction only counts when the bank UTR is also right. |
| Q3 | Model and SDK | `anthropic==2.21.0`; model defaults to `claude-sonnet-5-5` (`RECONLOOP_MODEL` overrides), effort `medium` (`RECONLOOP_EFFORT`), server-side refusal fallback on, 30 s timeout. |
| Q4 | Where refunds appear in the bank statement | As negative adjustment rows (see Q1b). |
| Q5 | Deadline | None — scope is "complete and working". |
| Q6 | Route payouts | Still out of scope (P2-1); the generator keeps emitting `route_payouts.csv`. |
| Q7 | Agent hints | The agent sees the raw row, ±3-day/±2 % candidates and its three tools — no ground-truth-derived hints. |
| Q8 | Test suite never run end-to-end | 241 tests pass; `mypy --strict` clean; every module ≥ 91 % coverage. |
| Q9 | Holiday calendar | `HOLIDAYS_JSON` (JSON array of ISO dates) — empty by default. |
| — | Harder agent cases | Added three scenarios the rules can't close: a one-character UTR typo and a UTR found only in the narration (both `matched`, category `REFERENCE_MISMATCH`), and a short-credit decoy with the right UTR but an unexplained gap (`unexplained`, tests that the agent won't force a match). Ground truth carries a `case` tag and `metrics.json` reports `per_case` accuracy. The agent now sees batch totals and narration, and a match is accepted only with a category that explains the amount. |
| — | Duplicated deductions | A deduction pass (after tolerance) closes batches whose credit is short by exactly one fee or GST amount, as `FEE_DEDUCTION` / `TAX_DEDUCTION`. Ambiguous shortfalls stay open. The synthetic GST-twice batch no longer needs the agent, so the pipeline scores 100 % without an API key. |

## 8. Results (v1)

Measured on seed 42 and a 200-seed sweep (`--no-agent`):

| Metric | Target | Result |
|---|---|---|
| Rows closed before the agent | ≥ 85 % | 97.6–98.8 % over 200 seeds (7 rows per seed reach the agent: 4 typo/narration, 2 decoy, 1 no-match) |
| Precision on `matched` | ≥ 0.99 | 1.00 on all 200 seeds |
| Overall match rate, no agent | — | 97.4–98.6 % over 200 seeds, precision 100 %. The only misses are the 4 agent-only matches per seed (UTR typo, UTR in narration) |
| Overall match rate, with agent | ≥ 95 % | 100 % on all 200 seeds with a scripted client that follows the agent's rules; a live Claude run is still to be measured |
| "100 % is likely a bug" warning | — | No longer fires on rule-only runs; it fires only when the agent also solves every case |
| Rows left `unresolved` | 0 | 0 |
| Runtime (no agent) | < 2 min | ~0.1 s |

Not yet measured: a live run against the Claude API. That needs an `ANTHROPIC_API_KEY` (or `ant auth login`).

## Appendix — Resolution Taxonomy

| Resolution | Categories | Decided by |
|---|---|---|
| `matched` | `EXACT_MATCH`, `ROUNDING`, `CROSS_PERIOD_REFUND`, `FEE_DEDUCTION`, `TAX_DEDUCTION`, `REFERENCE_MISMATCH` | exact, tolerance, refund_tracer, agent (confidence ≥ 0.7) |
| `pending` | `PENDING_SETTLEMENT` | state_classifier |
| `exception` | `DISPUTED`, `DATA_INSUFFICIENT`, `PARTIAL_PAYMENT`, `UNEXPLAINED` | state_classifier, agent |
| `unresolved` | `UNEXPLAINED` | output-writer fallback only (target: never happens) |
