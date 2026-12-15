"""Shared data loading: same cleaning and 80/20 split as the original notebook."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA = Path(__file__).resolve().parents[1] / "data"
TARGET = "cohesive_energy_per_atom"


def load_dedup(fix_nan_formula=True):
    """Keep the lowest cohesive energy per formula (same rule as the original notebook).

    fix_nan_formula: pandas reads the formula "NaN" (sodium nitride) as a missing value by default,
    which silently drops those rows. keep_default_na=False keeps them.
    """
    kw = {"keep_default_na": False} if fix_nan_formula else {}
    train = pd.read_csv(DATA / "nanox81_train_data.csv", **kw)
    dedup = train.loc[train.groupby("formula_pretty")[TARGET].idxmin()].reset_index(drop=True)
    test = pd.read_csv(DATA / "nanox81_test_data.csv", **kw)
    return train, dedup, test


def split(X, y, seed=42):
    return train_test_split(X, y, test_size=0.2, random_state=seed)


def val_formulas():
    """The exact validation compounds of the original notebook (80/20 split, random_state=42).

    Fixing the "NaN" formula adds one compound, which would reshuffle a plain random split, so every
    model here is scored on this fixed set of formulas instead. Sodium nitride goes to training.
    """
    _, orig, _ = load_dedup(fix_nan_formula=False)
    _, va = train_test_split(orig["formula_pretty"], test_size=0.2, random_state=42)
    return set(va)


def load_features(tag):
    """Return Xtr, Xva, ytr, yva, Xtest, test_ids, val_formula_names for a cached feature set."""
    tr = pd.read_parquet(f"cache_{tag}_train.parquet")
    te = pd.read_parquet(f"cache_{tag}_test.parquet")
    is_va = tr["formula"].isin(val_formulas()).to_numpy()
    feats = [c for c in tr.columns if c not in ("formula", "y")]
    return (tr.loc[~is_va, feats].reset_index(drop=True), tr.loc[is_va, feats].reset_index(drop=True),
            tr.loc[~is_va, "y"].to_numpy(), tr.loc[is_va, "y"].to_numpy(),
            te[feats], te["matpes_id"].to_numpy(), tr.loc[is_va, "formula"].to_numpy())
