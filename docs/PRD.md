# PRD — ReconLoop: Settlement Reconciliation Agent

| | |
|---|---|
| **Status** | Draft v1 — for review |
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
| G5 | **Fast to demo and reproduce.** | Business (judging) | One command (`python main.py --seed 42`) produces identical output on any machine in < 2 min (excluding API latency) |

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

Status key: ✅ built (tasks 1–13) · 🟡 not built yet · ⬜ not planned for v1

### P0 — Must-have (cannot ship without)

| ID | Requirement | Status | Acceptance criteria (summary) | Spec ref |
|---|---|---|---|---|
| P0-1 | **Seeded synthetic data generator** with all the required messiness built in | ✅ (but see Q1/Q1c: the rounding drift cancels out and there are no pending rows) | 150–300 rows; same `--seed` ⇒ byte-identical files; ≥3 rounding-drift rows, ≥2 cross-period refunds, 3–5% disputed, ≥1 null UTR, 1 truncated-UTR collision, exactly 1 genuinely unexplained row | Req 1, P1–P3 |
| P0-2 | **Strict loader**: typed parsing, no partial loads | ✅ | Bad field ⇒ `ValueError` naming the file and field; write-then-read returns identical values | Req 10, P21–P22 |
| P0-3 | **Exact + tolerance matching** per settlement batch | ✅ | Net = Σ(amount − fee − tax); exact match first, then \|diff\| ∈ {1,2} paise ⇒ `ROUNDING`; duplicate bank UTRs never matched | Req 2, P4–P6 |
| P0-4 | **Cross-period refund tracer** | ✅ | Searches N+1 then N+2, earliest `value_date` within a period; never reuses a bank row; never overrides an earlier pass | Req 3, P7–P8 |
| P0-5 | **State classifier (triage)** | ✅ | Fixed order pending → disputed → data_insufficient; settlement window extended for weekends/holidays; reason = `"<RULE>: <fields>"` | Req 4, P9–P11 |
| P0-6 | **Agent reasoning layer** for the leftover rows only | ✅ | Tools: `lookup_order`, `lookup_dispute`, `compute_variance`; ≤10 tool calls per case; confidence < 0.7 ⇒ forced `exception`; API failure ⇒ `UNEXPLAINED`/0.0; key read only from env | Req 5, P12–P16 |
| P0-7 | **Unified output file** | ✅ | One record per transaction with 7 fields; deterministic layers ⇒ confidence 1.0; any row still unassigned ⇒ `unresolved`/`UNEXPLAINED` | Req 6, P17–P18 |
| P0-8 | **Evaluation harness** | ✅ | `metrics.json` with match_rate, precision, recall, per_category, confusion_cases; warns on 100% match rate; missing rows count as `predicted="missing"` | Req 7, P19–P20 |
| P0-9 | **One-command pipeline entry point** (`main.py`) | 🟡 | `--seed`, `--data-dir`, `--output-dir`; runs generate → load → 5 resolution passes → write → evaluate; exit 0 on success, non-zero with traceback on fatal error | Task 16.1 |
| P0-10 | **End-to-end integration test** | 🟡 | Seed 42 + mocked Claude client ⇒ correct record count, valid `metrics.json`, match_rate > 0 | Task 16.2 |
| P0-11 | **Ground-truth isolation** | 🟡 (enforced in harness, not yet checked end-to-end) | `ground_truth.json` opened only in the eval phase; integration test asserts it isn't read during matching | Req 7.6 |

### P1 — Nice-to-have (strongly wanted for the demo)

| ID | Requirement | Status | Acceptance criteria (summary) | Spec ref |
|---|---|---|---|---|
| P1-1 | **Streamlit dashboard** | 🟡 | Metric tiles (total, match rate, precision, recall); per-category chart; exception table filterable by category with "No exceptions in this category" when empty; Agent-Only toggle; clear messages when an input file is missing or malformed | Req 8, Task 15 |
| P1-2 | **Quality gates**: `mypy --strict` clean on `matcher/ agent/ eval/`; ≥80% line coverage per module | 🟡 | Both commands exit 0 in CI | Req 9.3, 9.6, Task 17 |
| P1-3 | **Run cost & latency summary**: agent calls, tool calls, tokens and wall-clock time printed with the metrics | ⬜ (new) | Pipeline prints `agent_cases`, `tool_calls`, `input/output tokens`, `elapsed_s` | Proposed — supports G3/G5 |
| P1-4 | **Agent transcript per case**: tool calls and model reasoning saved to `agent_traces/<entity_id>.json`, linked from the dashboard row | ⬜ (new) | Every `resolved_by=agent` row has a trace file | Proposed — supports Persona B |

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

## 7. Open Questions

| # | Question | Owner | Blocking? |
|---|---|---|---|
| Q1 | **The generated data never triggers the tolerance pass.** `generator.py` adds the ±1–2 paise drift to `fee`/`tax` *before* the bank `credit_amount` is computed from those same drifted values, so the drift cancels out. On seed 42, all 29 non-refund batches match **exactly** and 0 reach the tolerance pass. The drift needs to go on the bank side (or on the settlement side after the credit is computed). Separately, the glossary and Req 1.5 say "±₹1–2" while the code uses paise; fix the spec text to say paise. | Engineering | **Yes** — the ROUNDING path is untested on real pipeline data |
| Q1b | **The matcher and generator compute "net" differently for refund batches.** The generator's bank credit subtracts refund amounts; `exact.py` and `tolerance.py` use Σ(amount − fee − tax) without that subtraction. On seed 42 both refund batches miss the exact and tolerance passes by a wide margin and rely on the refund tracer. Is that the intended route? Either way, write it down as an explicit rule. | Engineering | **Yes** |
| Q1c | **Ground truth has no `pending` rows** (seed 42: 168 matched, 7 disputed, 2 data_insufficient, 1 unexplained). The `PENDING_SETTLEMENT` rule and the weekend/holiday window logic are never tested end-to-end. Should the generator include in-window unsettled rows? | Engineering / Data | No, but it weakens the demo |
| Q2 | **Resolution words differ between output and ground truth.** Ground truth uses `disputed` / `data_insufficient` / `unexplained`; the classifier and agent emit `resolution="exception"` with a `category`. Confirm that the harness compares on a normalised label (resolution + category) and test it. | Engineering | **Yes** — could hide errors or create false ones |
| Q3 | **Model and SDK versions are out of date.** Specs pin `claude-sonnet-4-5` and `anthropic==0.34.2`. Should we move to the current Sonnet model and a recent SDK, or keep the pin for reproducibility? Make the model an env var either way. | Engineering | No |
| Q4 | **Where do refund deductions show up in the bank statement?** `bank_statement.csv` has only `credit_amount`. Does the refund tracer match netted-down credits, negative credits, or separate debit rows? This needs to be written into the generator contract. | Engineering | No (works today, but it's an implicit rule) |
| Q5 | What is the **buildathon submission deadline**, and what format is required (repo, video, live demo)? | Stakeholder | **Yes** for phasing |
| Q6 | Is **Route payouts (Source C)** worth extra judging credit, enough to pull P2-1 into scope? | Stakeholder | No |
| Q7 | Should the agent see **ground-truth-free hints** (e.g. "this batch failed tolerance by X paise"), or only raw rows plus tools? It's a trade-off between accuracy and how much reasoning we can claim the agent did. | Engineering / Design | No |
| Q8 | `tasks.md` checkboxes for tasks 10, 12 and 13 are still `[ ]`, although the commits say they're done, and checkpoints 7/11/14 were never formally run. Confirm the full test suite passes with dependencies installed. | Engineering | No |
| Q9 | Holiday calendar source for `HOLIDAYS_JSON`: RBI/NPCI list for 2024, or a fixed synthetic list? | Data | No |

---

## 8. Timeline & Phasing

No hard date is recorded yet (see Q5). Suggested phasing, in dependency order:

| Phase | Scope | Exit criteria |
|---|---|---|
| **Phase 0 — Done** | Tasks 1–13: generator, loader, exact / tolerance / refund tracer / state classifier, agent + tools, output writer, harness, with property and unit tests | All committed |
| **Phase 1 — Make it run end-to-end** (≈1 day) | Fix the generator per Q1/Q1b/Q1c; settle Q2; build `main.py` (P0-9); integration test (P0-10, P0-11) | `python main.py --seed 42` produces both JSON files; integration test green |
| **Phase 2 — Make it demoable** (≈1 day) | Dashboard (P1-1); cost and latency summary (P1-3) | Dashboard loads seed-42 results; Agent-Only toggle works; missing-file states handled |
| **Phase 3 — Make it defensible** (≈0.5–1 day) | mypy strict + coverage gates (P1-2); seed sweep for success metrics; agent traces (P1-4) if time allows | All gates exit 0; metrics table above filled with real numbers |
| **Phase 4 — Stretch** | Route payouts (P2-1), only if Q6 says yes | — |

**Dependencies:** Anthropic API key and quota for live agent runs (tests use a mocked client); a pinned dependency install that works on the judging machine.

---

## Appendix — Resolution Taxonomy

| Resolution | Categories | Decided by |
|---|---|---|
| `matched` | *(exact)*, `ROUNDING`, `CROSS_PERIOD_REFUND`, `FEE_DEDUCTION`, `TAX_DEDUCTION`, `PARTIAL_PAYMENT` | exact, tolerance, refund_tracer, agent (confidence ≥ 0.7) |
| `pending` | `PENDING_SETTLEMENT` | state_classifier |
| `exception` | `DISPUTED`, `DATA_INSUFFICIENT`, `UNEXPLAINED` | state_classifier, agent |
| `unresolved` | `UNEXPLAINED` | output-writer fallback only (target: never happens) |
