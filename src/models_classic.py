"""Baseline, linear models, Random Forest, XGBoost, and LightGBM tuned by Bayesian optimization (Optuna TPE)."""
import json
import sys
import time

import lightgbm as lgb
import numpy as np
import optuna
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "src")
from common import RES, save  # noqa: E402
from data import load_features  # noqa: E402

TAG = sys.argv[1] if len(sys.argv) > 1 else "extended"
N_TRIALS = int(sys.argv[2]) if len(sys.argv) > 2 else 40
Xtr, Xva, ytr, yva, Xte, _, _ = load_features(TAG)
print(TAG, "train", Xtr.shape, "val", Xva.shape, flush=True)
sfx = "" if TAG == "extended" else f"_{TAG}"

save("mean_baseline" + sfx, yva, np.full(len(yva), ytr.mean()))
lin = make_pipeline(StandardScaler(), LinearRegression()).fit(Xtr, ytr)
save("linear" + sfx, yva, lin.predict(Xva))
g = GridSearchCV(make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": np.logspace(-3, 3, 25)}, cv=5,
                 scoring="neg_mean_squared_error").fit(Xtr, ytr)
save("ridge" + sfx, yva, g.predict(Xva), {"alpha": float(g.best_params_["ridge__alpha"])})

t = time.time()
rf = RandomForestRegressor(n_estimators=300, max_features=0.33, min_samples_leaf=2, n_jobs=2, random_state=42).fit(Xtr, ytr)
save("random_forest" + sfx, yva, rf.predict(Xva), {"fit_s": time.time() - t}, rf.predict(Xte))

t = time.time()
xg = xgb.XGBRegressor(n_estimators=1500, learning_rate=0.05, max_depth=8, subsample=0.8, colsample_bytree=0.7,
                      tree_method="hist", n_jobs=2, random_state=42).fit(Xtr, ytr)
save("xgboost" + sfx, yva, xg.predict(Xva), {"fit_s": time.time() - t}, xg.predict(Xte))

lg0 = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, verbose=-1, n_jobs=2, random_state=42).fit(Xtr, ytr)
save("lightgbm_default" + sfx, yva, lg0.predict(Xva))

# ---- Bayesian optimization of LightGBM hyperparameters (TPE), scored by 3-fold CV on TRAINING data only
kf = KFold(3, shuffle=True, random_state=42)


def objective(trial):
    p = dict(
        n_estimators=trial.suggest_int("n_estimators", 300, 3000, log=True),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        num_leaves=trial.suggest_int("num_leaves", 15, 255, log=True),
        min_child_samples=trial.suggest_int("min_child_samples", 5, 100, log=True),
        subsample=trial.suggest_float("subsample", 0.5, 1.0), subsample_freq=1,
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
        verbose=-1, n_jobs=2, random_state=42)
    return -cross_val_score(lgb.LGBMRegressor(**p), Xtr, ytr, cv=kf, scoring="neg_mean_absolute_error").mean()


if N_TRIALS > 0:
    t = time.time()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=N_TRIALS, callbacks=[lambda s, tr: print(
        f"  trial {tr.number:2d} cv_mae={tr.value:.4f} best={s.best_value:.4f}", flush=True)])
    best = dict(study.best_params, subsample_freq=1, verbose=-1, n_jobs=2, random_state=42)
    lg = lgb.LGBMRegressor(**best).fit(Xtr, ytr)
    save("lightgbm_bayesopt" + sfx, yva, lg.predict(Xva),
         {"cv_mae": study.best_value, "n_trials": N_TRIALS, "search_s": time.time() - t, "params": study.best_params},
         lg.predict(Xte))
    json.dump([{"trial": t.number, "cv_mae": t.value, **t.params} for t in study.trials],
              open(RES / f"optuna_lgbm{sfx}.json", "w"), indent=1)
    imp = dict(zip(Xtr.columns, lg.booster_.feature_importance("gain").tolist()))
    json.dump(imp, open(RES / f"lgbm_gain_importance{sfx}.json", "w"), indent=1)
    lg.booster_.save_model(str(RES / f"lgbm_bayesopt{sfx}.txt"))
