import json
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

RES = Path("results")
RES.mkdir(exist_ok=True)


def scores(y, p):
    return {"val_r2": float(r2_score(y, p)), "val_mae": float(mean_absolute_error(y, p)),
            "val_mse": float(mean_squared_error(y, p)), "val_rmse": float(np.sqrt(mean_squared_error(y, p)))}


def save(name, y, p, extra=None, ptest=None):
    r = scores(y, p)
    r.update(extra or {})
    np.save(RES / f"pred_val_{name}.npy", p)
    if ptest is not None:
        np.save(RES / f"pred_test_{name}.npy", ptest)
    allres = json.load(open(RES / "metrics.json")) if (RES / "metrics.json").exists() else {}
    allres[name] = r
    json.dump(allres, open(RES / "metrics.json", "w"), indent=2)
    print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
    return r
