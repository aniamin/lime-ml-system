"""
Feature distribution drift detection.

This module defines functions to compare distributions of features
between two periods and compute simple drift statistics such as
population stability index (PSI).  It is intended for offline use
during monitoring; use a real drift detection library in
production.
"""

import numpy as np
import pandas as pd


def calculate_psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """
    Compute the population stability index between two distributions.

    Args:
        expected: baseline distribution (training)
        actual: current distribution (serving)
        bins: number of quantile bins

    Returns:
        PSI value (higher values indicate drift)
    """
    def _psi(expected_array, actual_array, breakpoints):
        expected_counts, _ = np.histogram(expected_array, bins=breakpoints)
        actual_counts, _ = np.histogram(actual_array, bins=breakpoints)
        expected_perc = expected_counts / len(expected_array)
        actual_perc = actual_counts / len(actual_array)
        # Avoid division by zero
        expected_perc = np.where(expected_perc == 0, 1e-5, expected_perc)
        actual_perc = np.where(actual_perc == 0, 1e-5, actual_perc)
        psi = np.sum((actual_perc - expected_perc) * np.log(actual_perc / expected_perc))
        return psi

    breakpoints = np.quantile(expected.dropna(), np.linspace(0, 1, bins + 1))
    return float(_psi(expected.dropna(), actual.dropna(), breakpoints))