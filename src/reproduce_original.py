"""Rerun the original notebook's models on the original (buggy) features to get reference numbers."""
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import uniform
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_parquet("cache_orig_train.parquet")
feats = [c for c in df.columns if c not in ("formula", "y")]
X, y = df[feats], df["y"]
Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, random_state=42)
sc = StandardScaler().fit(Xtr)  # original scaled once outside the pipelines too
Xtr_s, Xva_s = sc.transform(Xtr), sc.transform(Xva)

res = {}


def report(name, model, extra=None):
    ptr, pva = model.predict(Xtr_s), model.predict(Xva_s)
    r = {"train_mse": mean_squared_error(ytr, ptr), "train_r2": r2_score(ytr, ptr),
         "val_mse": mean_squared_error(yva, pva), "val_r2": r2_score(yva, pva),
         "val_mae": float(np.mean(np.abs(yva - pva)))}
    r.update(extra or {})
    res[name] = r
    print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}, flush=True)


lr = Pipeline([("scaler", StandardScaler()), ("lr", LinearRegression())])
cv = -cross_val_score(lr, X, y, cv=5, scoring="neg_mean_squared_error")
lr.fit(Xtr_s, ytr)
report("linear", lr, {"cv_mse": cv.mean()})

ridge = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(random_state=42))])
g = GridSearchCV(ridge, {"ridge__alpha": np.linspace(0.1, 100, 50)}, cv=5, scoring="neg_mean_squared_error")
g.fit(Xtr_s, ytr)
report("ridge", g.best_estimator_, {"alpha": float(g.best_params_["ridge__alpha"])})

t = time.time()
mlp = Pipeline([("scaler", StandardScaler()), ("mlp", MLPRegressor(max_iter=1000, early_stopping=True, random_state=42))])
dist = {"mlp__hidden_layer_sizes": [(64,), (128,), (128, 64), (256, 128)],
        "mlp__alpha": uniform(1e-5, 1e-3), "mlp__learning_rate_init": uniform(1e-4, 1e-2)}
rs = RandomizedSearchCV(mlp, dist, n_iter=10, cv=5, scoring="neg_mean_squared_error", n_jobs=2, random_state=42)
rs.fit(Xtr_s, ytr)
report("mlp_sklearn", rs.best_estimator_, {"params": {k: str(v) for k, v in rs.best_params_.items()},
                                           "search_seconds": time.time() - t})

json.dump(res, open("results/original_reproduced.json", "w"), indent=2, default=float)
