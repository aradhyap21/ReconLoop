"""Shared domain literal types for ReconLoop.

All packages (matcher, agent, eval, data, dashboard) import from here
to guarantee a single source of truth and to avoid circular dependencies.
"""

from typing import Literal

# ---------------------------------------------------------------------------
# Resolution status
# ---------------------------------------------------------------------------

ResolutionStatus = Literal["matched", "pending", "exception", "unresolved"]
"""The top-level resolution assigned to every transaction row.

- ``matched``    — deterministic or agent layer found a corresponding bank row.
- ``pending``    — transaction is within the expected settlement window.
- ``exception``  — transaction requires manual review (disputed, data issue, etc.).
- ``unresolved`` — transaction exited the entire pipeline without any resolution;
                   written as a fallback by the output writer.
"""

# ---------------------------------------------------------------------------
# Category codes
# ---------------------------------------------------------------------------

CategoryCode = Literal[
    "EXACT_MATCH",
    "FEE_DEDUCTION",
    "TAX_DEDUCTION",
    "ROUNDING",
    "PARTIAL_PAYMENT",
    "CROSS_PERIOD_REFUND",
    "REFERENCE_MISMATCH",
    "PENDING_SETTLEMENT",
    "DISPUTED",
    "DATA_INSUFFICIENT",
    "UNEXPLAINED",
]
"""Granular reason code attached to every resolution record.

| Code                  | Meaning                                                        |
|-----------------------|----------------------------------------------------------------|
| EXACT_MATCH           | Batch net equals the bank credit exactly (exact pass only)     |
| FEE_DEDUCTION         | Variance explained by MDR fee deduction                        |
| TAX_DEDUCTION         | Variance explained by GST on MDR                               |
| ROUNDING              | ±1–2 paise rounding drift in fee/tax calculation               |
| PARTIAL_PAYMENT       | Bank credit covers only part of the expected settlement amount |
| CROSS_PERIOD_REFUND   | Refund deduction landed in settlement period N+1 or N+2        |
| REFERENCE_MISMATCH    | Amount exact; UTR mistyped or only present in the narration    |
| PENDING_SETTLEMENT    | Transaction is within the method-specific settlement window    |
| DISPUTED              | Active dispute; resolution deferred pending dispute outcome    |
| DATA_INSUFFICIENT     | No valid UTR available for the settlement batch                |
| UNEXPLAINED           | No rule or agent reasoning could explain the variance          |
"""

# ---------------------------------------------------------------------------
# Resolved-by layer identifier
# ---------------------------------------------------------------------------

ResolvedBy = Literal[
    "exact",
    "tolerance",
    "deduction",
    "refund_tracer",
    "state_classifier",
    "agent",
]
"""Identifies which pipeline layer produced the final resolution.

- ``exact``            — UTR lookup + exact net-amount match.
- ``tolerance``        — UTR lookup + ±1–2 paise tolerance match.
- ``deduction``        — UTR lookup + shortfall equal to one duplicated fee or GST.
- ``refund_tracer``    — Cross-period refund search (N+1 / N+2).
- ``state_classifier`` — Triage rules (pending / disputed / data_insufficient).
- ``agent``            — Claude API reasoning layer.
"""
