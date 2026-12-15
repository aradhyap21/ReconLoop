"""ReconLoop Streamlit dashboard.

Shows headline metrics, how each transaction was resolved, and a filterable
exception table.  Reads ``reconciliation_output.json``, ``metrics.json`` and
(optionally) ``run_summary.json`` from ``RECONLOOP_OUTPUT_DIR`` (default
``output``).

Run with::

    streamlit run src/reconloop/dashboard/app.py      # or: make dashboard
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

ALL_CATEGORIES = "All categories"
CATEGORY_CODES = [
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
EXCEPTION_COLUMNS = ["entity_id", "category", "rationale", "confidence"]
BAR_COLOR = "#257de0"  # categorical slot 1 (validated default palette)

MISSING_OUTPUT = "reconciliation_output.json not found. Run the pipeline first."
MISSING_METRICS = "metrics.json not found. Run the eval harness first."
PARSE_ERROR = "Failed to parse file — check pipeline output"


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested without Streamlit)
# ---------------------------------------------------------------------------


def output_dir() -> Path:
    """Directory the dashboard reads from (``RECONLOOP_OUTPUT_DIR`` or ``output``)."""
    return Path(os.environ.get("RECONLOOP_OUTPUT_DIR", "output"))


def load_json(path: Path, missing_message: str) -> tuple[Any | None, str | None]:
    """Load a JSON file, returning ``(data, None)`` or ``(None, error_message)``."""
    if not path.exists():
        return None, missing_message
    try:
        with path.open(encoding="utf-8") as fh:
            return json.load(fh), None
    except (json.JSONDecodeError, UnicodeDecodeError, OSError):
        return None, f"{PARSE_ERROR} ({path.name})"


def exception_rows(
    records: list[dict[str, Any]], category: str, agent_only: bool
) -> list[dict[str, Any]]:
    """Rows for the exception table.

    Without the agent-only toggle the table lists every record that is not
    ``matched``.  With the toggle on it lists every record resolved by the
    agent.  *category* filters further unless it is
    :data:`ALL_CATEGORIES`.
    """
    if agent_only:
        rows = [r for r in records if r.get("resolved_by") == "agent"]
    else:
        rows = [r for r in records if r.get("resolution") != "matched"]
    if category != ALL_CATEGORIES:
        rows = [r for r in rows if r.get("category") == category]
    return [{col: r.get(col) for col in EXCEPTION_COLUMNS} for r in rows]


def category_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    """Number of output records per category, in the canonical category order."""
    counts = {c: 0 for c in CATEGORY_CODES}
    for r in records:
        cat = str(r.get("category"))
        counts[cat] = counts.get(cat, 0) + 1
    return {c: n for c, n in counts.items() if n}


# Ground-truth ``case`` tag -> (display name, layer meant to resolve it), in display order.
# (A comment, not a docstring: Streamlit "magic" would render a bare string literal.)
SCENARIOS: dict[str, tuple[str, str]] = {
    "exact": ("Exact match", "Rules"),
    "rounding": ("Rounding drift (1–2 paise)", "Rules"),
    "duplicate_gst": ("GST deducted twice", "Rules"),
    "cross_period_refund": ("Cross-period refund", "Rules"),
    "pending": ("Not yet settled", "Rules"),
    "disputed": ("Open dispute", "Rules"),
    "null_utr": ("Missing UTR", "Rules"),
    "truncated_utr": ("Truncated UTR", "Rules"),
    "utr_typo": ("UTR typo", "Agent"),
    "utr_in_narration": ("UTR only in narration", "Agent"),
    "short_credit": ("Short credit (decoy)", "Agent"),
    "no_bank_match": ("No bank match", "Agent"),
}

SCENARIO_COLUMNS = ["scenario", "handled_by", "correct", "incorrect", "accuracy"]


def scenario_table(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    """Per-scenario results from ``metrics["per_case"]``.

    Known scenarios come first, in :data:`SCENARIOS` order; unknown tags follow
    alphabetically with ``handled_by="—"``.  ``accuracy`` is a percentage
    (0–100) or ``None`` when the scenario has no rows.
    """
    per_case: dict[str, dict[str, int]] = metrics.get("per_case") or {}
    order = [c for c in SCENARIOS if c in per_case] + sorted(set(per_case) - set(SCENARIOS))
    rows = []
    for case in order:
        counts = per_case[case]
        correct, incorrect = counts.get("correct", 0), counts.get("incorrect", 0)
        total = correct + incorrect
        name, layer = SCENARIOS.get(case, (case, "—"))
        rows.append(
            {
                "scenario": name,
                "handled_by": layer,
                "correct": correct,
                "incorrect": incorrect,
                "accuracy": round(100 * correct / total, 1) if total else None,
            }
        )
    return rows


def agent_scenario_summary(rows: list[dict[str, Any]]) -> str | None:
    """One-line summary of the agent-only scenarios, or ``None`` if there are none."""
    agent_rows = [r for r in rows if r["handled_by"] == "Agent"]
    if not agent_rows:
        return None
    correct = sum(r["correct"] for r in agent_rows)
    total = correct + sum(r["incorrect"] for r in agent_rows)
    return f"Agent-only scenarios: {correct} of {total} rows correct"


def accuracy_table(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    """Per ground-truth category: correct, incorrect, accuracy."""
    rows = []
    for cat, c in sorted(metrics.get("per_category", {}).items()):
        total = c.get("correct", 0) + c.get("incorrect", 0)
        rows.append(
            {
                "category": cat,
                "correct": c.get("correct", 0),
                "incorrect": c.get("incorrect", 0),
                "accuracy": f"{c.get('correct', 0) / total:.1%}" if total else "—",
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _category_chart(counts: dict[str, int]) -> alt.Chart:
    data = pd.DataFrame({"category": list(counts), "rows": list(counts.values())})
    chart: alt.Chart = (
        alt.Chart(data)
        .mark_bar(color=BAR_COLOR, cornerRadiusEnd=4, size=18)
        .encode(
            y=alt.Y(
                "category:N",
                sort=list(counts),
                title=None,
                axis=alt.Axis(labelOverlap=False, labelLimit=220, ticks=False, domain=False),
            ),
            x=alt.X(
                "rows:Q",
                title="Transactions",
                axis=alt.Axis(grid=True, tickCount=5, tickMinStep=1, gridOpacity=0.4),
            ),
            tooltip=[
                alt.Tooltip("category:N", title="Category"),
                alt.Tooltip("rows:Q", title="Transactions"),
            ],
        )
        .properties(height=max(140, 34 * len(counts)))
    )
    return chart


def render() -> None:
    """Draw the dashboard."""
    st.set_page_config(page_title="ReconLoop", layout="wide")
    st.title("ReconLoop — Settlement Reconciliation Dashboard")

    base = output_dir()
    records, records_error = load_json(base / "reconciliation_output.json", MISSING_OUTPUT)
    metrics, metrics_error = load_json(base / "metrics.json", MISSING_METRICS)
    summary, _ = load_json(base / "run_summary.json", "")

    if records_error:
        st.error(records_error)
    if metrics_error:
        st.error(metrics_error)
    if records_error and metrics_error:
        return

    # ---- headline metrics ----------------------------------------------
    cols = st.columns(4)
    cols[0].metric("Total transactions", len(records) if records else "—")
    if metrics:
        cols[1].metric("Match rate", f"{metrics['match_rate']:.2%}")
        cols[2].metric("Precision", f"{metrics['precision']:.2%}")
        cols[3].metric("Recall", f"{metrics['recall']:.2%}")
    if isinstance(summary, dict):
        agent = summary.get("agent", {})
        st.caption(
            f"Agent: {summary.get('agent_status')} · model {summary.get('agent_model')} · "
            f"{agent.get('cases', 0)} cases · {agent.get('tool_calls', 0)} tool calls · "
            f"tokens {agent.get('input_tokens', 0)}/{agent.get('output_tokens', 0)} · "
            f"{summary.get('deterministic_share', 0):.1%} closed before the agent · "
            f"as of {summary.get('as_of')}"
        )

    left, right = st.columns(2)
    if records:
        with left:
            st.subheader("How transactions were resolved")
            counts = category_counts(records)
            st.altair_chart(_category_chart(counts), use_container_width=True)
            with st.expander("Table view"):
                st.dataframe(
                    pd.DataFrame({"category": list(counts), "transactions": list(counts.values())}),
                    hide_index=True,
                )
    if metrics:
        with right:
            st.subheader("Accuracy by ground-truth outcome")
            st.dataframe(
                pd.DataFrame(accuracy_table(metrics)), hide_index=True, use_container_width=True
            )
            confusion = metrics.get("confusion_cases", [])
            st.markdown(f"**Confusion cases:** {len(confusion)}")
            if confusion:
                st.dataframe(pd.DataFrame(confusion), hide_index=True, use_container_width=True)

    # ---- per-scenario results ------------------------------------------
    if metrics:
        st.subheader("Accuracy by scenario")
        scenarios = scenario_table(metrics)
        if scenarios:
            summary_line = agent_scenario_summary(scenarios)
            if summary_line:
                st.caption(summary_line)
            st.dataframe(
                pd.DataFrame(scenarios, columns=SCENARIO_COLUMNS),
                hide_index=True,
                use_container_width=True,
                height=35 * (len(scenarios) + 1) + 3,  # show every scenario, no inner scroll
                column_config={
                    "scenario": st.column_config.TextColumn("Scenario"),
                    "handled_by": st.column_config.TextColumn("Handled by"),
                    "correct": st.column_config.NumberColumn("Correct"),
                    "incorrect": st.column_config.NumberColumn("Incorrect"),
                    "accuracy": st.column_config.ProgressColumn(
                        "Accuracy", format="%.1f%%", min_value=0, max_value=100
                    ),
                },
            )
        else:
            st.caption(
                "Ground truth has no scenario tags. Regenerate the data to see "
                "per-scenario results."
            )

    # ---- exception table -------------------------------------------------
    if not records:
        return
    st.subheader("Exceptions")
    f1, f2 = st.columns([3, 2])
    category = f1.selectbox("Category", [ALL_CATEGORIES, *CATEGORY_CODES])
    agent_only = f2.toggle("Agent-Only Resolutions", value=False)
    rows = exception_rows(records, category, agent_only)
    if rows:
        st.dataframe(
            pd.DataFrame(rows, columns=EXCEPTION_COLUMNS), hide_index=True, use_container_width=True
        )
    else:
        st.info("No exceptions in this category")


if __name__ == "__main__":
    render()
