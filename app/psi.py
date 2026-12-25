"""Population stability index calculation independent of database access."""

import math

import pandas as pd


def calculate_psi(reference, current, bins=10):
    """Calculate PSI for numeric or categorical reference/current series."""
    reference = pd.Series(reference).dropna()
    current = pd.Series(current).dropna()
    if reference.empty or current.empty:
        return None
    if pd.api.types.is_numeric_dtype(reference):
        edges = sorted(set(reference.quantile([i / bins for i in range(bins + 1)])))
        if len(edges) < 2:
            return 0.0
        reference_counts = pd.cut(reference, bins=edges, include_lowest=True).value_counts(normalize=True)
        current_counts = pd.cut(current, bins=edges, include_lowest=True).value_counts(normalize=True)
    else:
        categories = sorted(set(reference.astype(str)) | set(current.astype(str)))
        reference_counts = reference.astype(str).value_counts(normalize=True).reindex(categories, fill_value=0)
        current_counts = current.astype(str).value_counts(normalize=True).reindex(categories, fill_value=0)
    expected = pd.Series(reference_counts.to_numpy(dtype=float) + 1e-6)
    actual = pd.Series(current_counts.to_numpy(dtype=float) + 1e-6)
    return round(float(((actual - expected) * (actual / expected).map(math.log)).sum()), 6)
