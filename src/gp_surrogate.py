"""Gaussian-process surrogate with uncertainty estimates.

An exact GP scales as O(n^3), so it is trained on a random subset of the training compounds and on the
top features by LightGBM gain. ARD Matern kernel (one length scale per feature) + white noise.
Reports accuracy AND whether the predicted uncertainty is trustworthy (interval coverage, and whether
the compounds the GP is least sure about really do have larger errors).
"""
import json
import sys
import time

import numpy as np
from scipy.stats import spearmanr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "src")
from common import RES, save  # noqa: E402
from data import load_features  # noqa: E402

N_SUB = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
N_FEAT = int(sys.argv[2]) if len(sys.argv) > 2 else 20
Xtr, Xva, ytr, yva, _, _, _ = load_features("extended")
gain = json.load(open(RES / "lgbm_gain_importance.json"))
top = sorted(gain, key=gain.get, reverse=True)[:N_FEAT]

rng = np.random.default_rng(42)
idx = rng.choice(len(Xtr), N_SUB, replace=False)
sc = StandardScaler().fit(Xtr[top])
A, B = sc.transform(Xtr[top].iloc[idx]), sc.transform(Xva[top])
ymu = ytr[idx].mean()

kernel = ConstantKernel(1.0) * Matern(length_scale=np.ones(N_FEAT), nu=2.5, length_scale_bounds=(1e-2, 1e3)) \
    + WhiteKernel(0.05, (1e-4, 1.0))
t = time.time()
gp = GaussianProcessRegressor(kernel, normalize_y=False, n_restarts_optimizer=0, random_state=42)
gp.fit(A, ytr[idx] - ymu)
mu, sd = gp.predict(B, return_std=True)
mu += ymu
err = np.abs(yva - mu)
cover95 = float(np.mean(err <= 1.96 * sd))
cover68 = float(np.mean(err <= sd))
rho = float(spearmanr(sd, err).correlation)
q = np.quantile(sd, [0.2, 0.8])
mae_conf, mae_unsure = float(err[sd <= q[0]].mean()), float(err[sd >= q[1]].mean())
np.save(RES / "gp_val_std.npy", sd)
save("gp_surrogate", yva, mu, {
    "n_train_subset": N_SUB, "n_features": N_FEAT, "fit_s": time.time() - t,
    "coverage_68": cover68, "coverage_95": cover95, "spearman_std_vs_abs_err": rho,
    "mae_most_confident_20pct": mae_conf, "mae_least_confident_20pct": mae_unsure,
    "kernel": str(gp.kernel_)[:300], "features": top})
