"""Original featurization, copied as-is from the NANOx81 lab 3 notebook (bugs included).

Used only to reproduce the original scores so they can be compared against the fixed version.
"""
import warnings

import numpy as np
import pandas as pd
from pymatgen.core.composition import Composition

warnings.filterwarnings("ignore")


def el_prop(formula):
    comp = Composition(formula)
    element_list = comp.elements
    Z = [el.Z for el in element_list]
    atomic_m = [el.atomic_mass for el in element_list]
    atomic_R, ionztn_E, e_aff, e_nega, covalent_R, vdw_R, mp, bp = ([] for _ in range(8))
    for el in element_list:
        try:
            if hasattr(el, "atomic_radius") and el.atomic_radius is not None:
                atomic_R.append(el.atomic_radius)
        except Exception:
            pass
        try:
            if hasattr(el, "ionization_energy") and el.ionization_energy is not None:
                ionztn_E.append(el.ionization_energy)
        except Exception:
            pass
        try:
            if hasattr(el, "electron_affinity") and el.electron_affinity is not None:
                e_aff.append(el.electron_affinity)
        except Exception:
            pass
        try:
            if hasattr(el, "X") and el.X is not None:
                e_nega.append(el.X)
        except Exception:
            pass
        try:
            if hasattr(el, "covalent_radius") and el.covalent_radius is not None:
                covalent_R.append(el.covalent_radius)
            elif hasattr(el, "average_covalent_radius") and el.average_covalent_radius is not None:
                covalent_R.append(el.average_covalent_radius)
        except Exception:
            pass
        try:
            if hasattr(el, "van_der_waals_radius") and el.van_der_waals_radius is not None:
                vdw_R.append(el.van_der_waals_radius)
        except Exception:
            pass
        try:
            if hasattr(el, "melting_point") and el.melting_point is not None:
                mp.append(el.melting_point)
        except Exception:
            pass
        try:
            if hasattr(el, "boiling_point") and el.boiling_point is not None:
                bp.append(el.boiling_point)
        except Exception:
            pass
    atomic_fracs = [comp.get_atomic_fraction(el) for el in element_list]
    return {"element_list": element_list, "Z": Z, "atomic_m": atomic_m, "atomic_R": atomic_R,
            "ionztn_E": ionztn_E, "e_aff": e_aff, "e_nega": e_nega, "covalent_R": covalent_R,
            "vdw_R": vdw_R, "mp": mp, "bp": bp, "atomic_fracs": atomic_fracs}


def data_processing(prop_val, wts=None):
    if not prop_val:
        return {"min": 0, "max": 0, "mean": 0, "std": 0, "wtd_avg": 0}
    prop_val = np.array(prop_val, dtype=float)
    if wts is not None:
        wts = np.array(wts[: len(prop_val)], dtype=float)
    wtd_avg = np.average(prop_val, weights=wts) if wts is not None else np.mean(prop_val)
    return {"min": prop_val.min(), "max": prop_val.max(), "mean": prop_val.mean(),
            "std": prop_val.std(), "wtd_avg": wtd_avg}


def compositional_features(d):
    out = {"num_el_in_compound": len(d["element_list"])}
    atomic_fracs = d["atomic_fracs"]
    for name in ["Z", "atomic_m", "atomic_R", "ionztn_E", "e_aff", "e_nega", "covalent_R", "vdw_R", "mp", "bp"]:
        vals = d[name]
        if len(vals) < len(atomic_fracs):
            weights = []
            for i, el in enumerate(d["element_list"]):
                if name == "atomic_R" and hasattr(el, "average_covalent_radius") and el.atomic_radius:
                    weights.append(atomic_fracs[i])
                elif name == "ionztn_E" and hasattr(el, "ionization_energy") and el.ionization_energy:
                    weights.append(atomic_fracs[i])
                elif name == "e_aff" and hasattr(el, "electron_affinity") and el.electron_affinity:
                    weights.append(atomic_fracs[i])
                elif name == "e_nega" and hasattr(el, "X") and el.X:
                    weights.append(atomic_fracs[i])
                elif name == "covalent_R" and (hasattr(el, "covalent_radius") and el.covalent_radius):
                    weights.append(atomic_fracs[i])
                elif name == "vdw_R" and hasattr(el, "van_der_waals_radius") and el.van_der_waals_radius:
                    weights.append(atomic_fracs[i])
                elif name == "mp" and hasattr(el, "melting_point") and el.melting_point:
                    weights.append(atomic_fracs[i])
                elif name == "bp" and hasattr(el, "boiling_point") and el.boiling_point:
                    weights.append(atomic_fracs[i])
                elif name in ["Z", "atomic_m"]:
                    weights.append(atomic_fracs[i])
        else:
            weights = atomic_fracs
        s = data_processing(vals, weights)
        for k in ["min", "max", "mean", "std", "wtd_avg"]:
            out[f"{name}_{k}"] = s[k]
    return out


def featurize(formulas):
    rows = []
    for f in formulas:
        try:
            rows.append(compositional_features(el_prop(f)))
        except Exception as e:  # report rather than hide
            print("FAILED", f, e)
            rows.append({})
    return pd.DataFrame(rows).astype(float)
