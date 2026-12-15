"""ReconLoop — settlement reconciliation agent.

Sub-packages, in pipeline order:

- :mod:`reconloop.data`       synthetic data generator and strict CSV/JSON loader
- :mod:`reconloop.matcher`    deterministic passes (exact, tolerance, refund tracer, state classifier)
- :mod:`reconloop.agent`      Claude reasoning layer and its tools
- :mod:`reconloop.eval`       output writer and evaluation harness
- :mod:`reconloop.dashboard`  Streamlit dashboard

:mod:`reconloop.pipeline` wires the stages together; :mod:`reconloop.cli` is the
command-line entry point (``python -m reconloop``).
"""

__version__ = "1.0.0"
