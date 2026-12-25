import pandas as pd

from app.psi import calculate_psi


def test_psi_is_zero_for_identical_numeric_distributions():
    values = pd.Series([1, 2, 3, 4, 5] * 10)
    assert calculate_psi(values, values) == 0.0


def test_psi_detects_categorical_distribution_change():
    reference = pd.Series(["A"] * 9 + ["B"])
    current = pd.Series(["B"] * 9 + ["A"])
    assert calculate_psi(reference, current) > 0.2
