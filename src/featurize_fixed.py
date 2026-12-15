"""Fixed composition featurizer.

Fixes compared with the original notebook:
1. Each property value is paired with its own element's atomic fraction (the original trimmed the
   weight list by position, so a missing value could shift weights onto the wrong element).
2. Covalent radius comes from element_properties.csv. In current pymatgen, Element has no
   `covalent_radius` / `average_covalent_radius`, so the original covalent features were all 0.
3. A missing elemental value is filled with that property's median over all elements, instead of
   turning the compound's statistics into 0.
4. Optional extended set adds 4 properties from element_properties.csv that the original loaded
   but never used.

Implemented as a lookup table + NumPy, so 60k compounds featurize in seconds.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core.composition import Composition
from pymatgen.core.periodic_table import Element

warnings.filterwarnings("ignore")
DATA = Path(__file__).resolve().parents[1] / "data"

PMG_PROPS = {  # feature name -> pymatgen attribute
    "Z": "Z", "atomic_m": "atomic_mass", "atomic_R": "atomic_radius", "ionztn_E": "ionization_energy",
    "e_aff": "electron_affinity", "e_nega": "X", "vdw_R": "van_der_waals_radius",
    "mp": "melting_point", "bp": "boiling_point",
}
CSV_EXTRA = {"atomic_vol": "AtomicVolume", "density": "Density", "heat_cap": "HeatCapacityMass",
             "ionztn_E2": "SecondIonizationEnergy"}
BASE_ORDER = ["Z", "atomic_m", "atomic_R", "ionztn_E", "e_aff", "e_nega", "covalent_R", "vdw_R", "mp", "bp"]
STATS = ["min", "max", "mean", "std", "wtd_avg"]


def _to_float(v):
    try:
        v = float(v)
        return v if np.isfinite(v) else np.nan
    except Exception:
        return np.nan


def element_table(symbols, extended=False):
    csv = pd.read_csv(DATA / "element_properties.csv", index_col=0)
    rows = {}
    for s in symbols:
        el = Element(s)
        r = {}
        for name, attr in PMG_PROPS.items():
            try:
                r[name] = _to_float(getattr(el, attr))
            except Exception:
                r[name] = np.nan
        r["covalent_R"] = _to_float(csv.loc[s, "CovalentRadius"]) if s in csv.index else np.nan
        if extended:
            for name, col in CSV_EXTRA.items():
                r[name] = _to_float(csv.loc[s, col]) if s in csv.index else np.nan
        rows[s] = r
    tab = pd.DataFrame(rows).T
    order = BASE_ORDER + (list(CSV_EXTRA) if extended else [])
    tab = tab[order]
    n_missing = int(tab.isna().sum().sum())
    tab = tab.fillna(tab.median())  # fix 3: element-level median fill
    return tab, n_missing


def featurize(formulas, extended=False):
    comps = [Composition(f) for f in formulas]
    symbols = sorted({str(e) for c in comps for e in c.elements})
    tab, n_missing = element_table(symbols, extended)
    idx = {s: i for i, s in enumerate(tab.index)}
    P = tab.to_numpy(float)
    nmax = max(len(c.elements) for c in comps)
    n = len(comps)
    E = np.zeros((n, nmax), int)
    F = np.zeros((n, nmax))
    M = np.zeros((n, nmax), bool)
    for i, c in enumerate(comps):
        for j, e in enumerate(c.elements):
            E[i, j], F[i, j], M[i, j] = idx[str(e)], c.get_atomic_fraction(e), True
    V = P[E]  # (n, nmax, nprop): values aligned with their own element (fix 1)
    Mk = M[..., None]
    cnt = M.sum(1)[:, None]
    mean = np.where(Mk, V, 0).sum(1) / cnt
    out = {"num_el_in_compound": M.sum(1).astype(float)}
    stats = {
        "min": np.where(Mk, V, np.inf).min(1),
        "max": np.where(Mk, V, -np.inf).max(1),
        "mean": mean,
        "std": np.sqrt((np.where(Mk, (V - mean[:, None, :]) ** 2, 0)).sum(1) / cnt),
        "wtd_avg": (V * F[..., None]).sum(1) / F.sum(1)[:, None],
    }
    for k, name in enumerate(tab.columns):
        for s in STATS:
            out[f"{name}_{s}"] = stats[s][:, k]
    return pd.DataFrame(out), n_missing
