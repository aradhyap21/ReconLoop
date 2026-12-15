"""ReconLoop — settlement reconciliation agent.

Sub-packages:

- :mod:`reconloop.io`          strict CSV/JSON loaders and the output writer
- :mod:`reconloop.synthetic`   seeded synthetic data with labelled scenarios
- :mod:`reconloop.matching`    deterministic passes (exact, tolerance, deduction,
                               refund tracer, state classifier)
- :mod:`reconloop.agent`       Claude reasoning layer and its tools
- :mod:`reconloop.evaluation`  scoring against ground truth
- :mod:`reconloop.dashboard`   Streamlit dashboard

:mod:`reconloop.pipeline` wires the stages together; :mod:`reconloop.cli` is the
command-line entry point (``reconloop`` / ``python -m reconloop``).
"""

__version__ = "1.0.0"
