"""
experiments package - Experiment runners
"""

from typing import Any


def build_aipl_prior_bank(*args: Any, **kwargs: Any):
    """Lazy-imported AIPL prior bank builder."""
    from src.experiments.build_aipl_prior_bank import build_aipl_prior_bank as _impl

    return _impl(*args, **kwargs)


def run_dsdg_experiment(*args: Any, **kwargs: Any):
    """Lazy-imported standalone DSDG runner."""
    from src.experiments.run_experiment_dsdg import run_dsdg_experiment as _impl

    return _impl(*args, **kwargs)


def run_dsdg_portfolio_forecast(*args: Any, **kwargs: Any):
    """Lazy-imported DSDG portfolio forecasting runner."""
    from src.experiments.run_dsdg_portfolio_forecast import main as _impl

    return _impl(*args, **kwargs)


__all__ = ["build_aipl_prior_bank", "run_dsdg_experiment", "run_dsdg_portfolio_forecast"]
