"""Size-curve metrics (a measurement module; it does not enter decisions).

    distance    per-store L1 distance of an estimated curve from the truth (the referee),
                Σ_b |p̂_b − p_b| (0..2); every store of the estimate must have a truth
    stability   the L1 distance of two curve tables (e.g. the curves read at two seasons'
                decision moments) on their common stores (no referee)
    ari         the ARI of a profile assignment against the hidden size shift (on common stores)
"""

import pandas as pd
from sklearn.metrics import adjusted_rand_score

COLUMNS = ["s1", "s2", "s3", "s4", "s5"]


def _l1(a: pd.DataFrame, b: pd.DataFrame, ids) -> pd.Series:
    A = a.loc[ids, COLUMNS].to_numpy(dtype="float64")
    B = b.loc[ids, COLUMNS].to_numpy(dtype="float64")
    return pd.Series(abs(A - B).sum(axis=1), index=pd.Index(list(ids), name="store_id"), name="l1")


def distance(estimate: pd.DataFrame, truth: pd.DataFrame) -> pd.Series:
    """Store → L1 (in the estimate's row order)."""
    missing = [m for m in estimate.index if m not in truth.index]
    if missing:
        raise KeyError(f"a store without a truth: {missing}")
    return _l1(estimate, truth, list(estimate.index))


def stability(curve_a: pd.DataFrame, curve_b: pd.DataFrame) -> pd.Series:
    """The L1 distance of two curves on their common stores (in curve_a's order)."""
    common = [m for m in curve_a.index if m in curve_b.index]
    return _l1(curve_a, curve_b, common)


def ari(profile: pd.Series, shift: pd.Series) -> float:
    """The ARI of the profile labels against the hidden shift (on common stores). The ARI does not
    depend on the label names or their order."""
    common = [m for m in profile.index if m in shift.index]
    return float(adjusted_rand_score(shift.loc[common].to_numpy(), profile.loc[common].astype(str).to_numpy()))
