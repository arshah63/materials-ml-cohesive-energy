"""Residual / anomaly analysis on the best model, plus figures and the test-set prediction file."""
import json
import sys
from collections import defaultdict

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from pymatgen.core.composition import Composition  # noqa: E402

sys.path.insert(0, "src")
from common import RES  # noqa: E402
from data import load_features  # noqa: E402

BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#b5b5b5", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRAY, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "savefig.dpi": 160, "savefig.bbox": "tight"})
FIG = "figures"

M = json.load(open(RES / "metrics.json"))
orig = json.load(open(RES / "original_reproduced.json"))
_, Xva, _, yva, Xte, test_ids, val_names = load_features("extended")

# ---------------- best model by validation MAE (excluding baseline)
cands = {k: v for k, v in M.items() if k in
         ("random_forest", "xgboost", "lightgbm_bayesopt", "pytorch_mlp", "ensemble_top")}
best = min(cands, key=lambda k: cands[k]["val_mae"])
p = np.load(RES / f"pred_val_{best}.npy")
r = yva - p
sigma = 1.4826 * np.median(np.abs(r - np.median(r)))  # robust std (MAD)
flag = np.abs(r) > 4 * sigma
out = pd.DataFrame({"formula": val_names, "dft_cohesive_energy": yva, "predicted": p, "residual": r,
                    "z_robust": r / sigma, "flagged": flag}).sort_values("residual", key=np.abs, ascending=False)
out.to_csv(RES / "validation_residuals.csv", index=False)

# per-element error: which chemistries does the model struggle with?
el_err = defaultdict(list)
for f, e in zip(val_names, np.abs(r)):
    for el in Composition(f).elements:
        el_err[str(el)].append(e)
el_df = pd.DataFrame([(k, np.mean(v), len(v)) for k, v in el_err.items() if len(v) >= 50],
                     columns=["element", "mae", "n"]).sort_values("mae", ascending=False)
el_df.to_csv(RES / "mae_by_element.csv", index=False)

pos = yva > 0
summary = {
    "best_model": best, "robust_sigma": float(sigma), "n_val": int(len(r)), "n_flagged_4sigma": int(flag.sum()),
    "pct_flagged": float(flag.mean() * 100), "share_of_abs_error_from_flagged": float(np.abs(r[flag]).sum() / np.abs(r).sum()),
    "val_mae_without_flagged": float(np.abs(r[~flag]).mean()),
    "n_val_positive_energy": int(pos.sum()), "pct_positive_energy_flagged": float(flag[pos].mean() * 100) if pos.any() else None,
    "pct_negative_energy_flagged": float(flag[~pos].mean() * 100),
    "worst_elements": el_df.head(8).round(3).to_dict("records"), "best_elements": el_df.tail(5).round(3).to_dict("records"),
}
json.dump(summary, open(RES / "residual_summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2))

# ---------------- test-set predictions from the best model (same format as the class submission)
pd.DataFrame({"matpes_id": test_ids, "cohesive_energy_per_atom": np.load(RES / f"pred_test_{best}.npy")}) \
    .to_csv(RES / f"submission_{best}.csv", index=False)

# ---------------- Figure 1: model comparison (validation MAE, lower is better)
NAMES = {"mean_baseline": "Mean baseline", "orig_linear": "Linear (original)", "orig_mlp": "MLP (original)",
         "ridge": "Ridge (fixed)", "random_forest": "Random Forest", "lightgbm_bayesopt": "LightGBM + BayesOpt",
         "xgboost": "XGBoost", "pytorch_mlp": "PyTorch MLP + BayesOpt", "gp_surrogate": "GP surrogate (2k subset)",
         "ensemble_top": "Ensemble (avg of top 3)"}
rows = [("orig_linear", orig["linear"]["val_mae"]), ("orig_mlp", orig["mlp_sklearn"]["val_mae"])]
rows += [(k, M[k]["val_mae"]) for k in NAMES if k in M]
rows = sorted(rows, key=lambda t: -t[1])
fig, ax = plt.subplots(figsize=(7, 0.42 * len(rows) + 0.8))
ys = np.arange(len(rows))
cols = [GRAY if k.startswith("orig") or k == "mean_baseline" else BLUE for k, _ in rows]
ax.barh(ys, [v for _, v in rows], color=cols, height=0.62, edgecolor="white", linewidth=2)
for y_, (_, v) in zip(ys, rows):
    ax.text(v + 0.01, y_, f"{v:.3f}", va="center", color=INK, fontsize=9)
ax.set_yticks(ys, [NAMES[k] for k, _ in rows])
ax.set_xlabel("Validation MAE (eV/atom), lower is better")
ax.grid(axis="y", visible=False)
ax.set_title("Same 12,080 held-out compounds for every model\ngray = original notebook / baseline", loc="left",
             fontsize=10, color=INK2)
fig.savefig(f"{FIG}/model_comparison.png")

# ---------------- Figure 2: parity plot with flagged anomalies
fig, ax = plt.subplots(figsize=(5.6, 5.4))
ax.scatter(yva[~flag], p[~flag], s=8, color=BLUE, alpha=0.25, linewidths=0, label="validation compound")
ax.scatter(yva[flag], p[flag], s=18, facecolors="none", edgecolors=ORANGE, linewidths=1.2,
           label=f"flagged anomaly, |residual| > 4σ (n={flag.sum()})")
lim = [min(yva.min(), p.min()) - 0.3, max(yva.max(), p.max()) + 0.3]
ax.plot(lim, lim, color=INK2, lw=1, ls="--")
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
ax.set_xlabel("DFT cohesive energy (eV/atom)"); ax.set_ylabel("Predicted (eV/atom)")
s = M[best]
ax.set_title(f"{NAMES[best]}: R² = {s['val_r2']:.3f}, MAE = {s['val_mae']:.3f} eV/atom", loc="left", fontsize=10)
ax.legend(loc="upper left", frameon=False, fontsize=8.5)
fig.savefig(f"{FIG}/parity_best_model.png")

# ---------------- Figure 3: error by element
top = el_df.head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(6, 5))
ax.barh(top["element"], top["mae"], color=BLUE, height=0.62, edgecolor="white", linewidth=2)
for y_, (v, n) in enumerate(zip(top["mae"], top["n"])):
    ax.text(v + 0.005, y_, f"{v:.2f}  (n={n})", va="center", fontsize=8.5, color=INK)
ax.axvline(s["val_mae"], color=INK2, ls="--", lw=1)
ax.text(s["val_mae"], len(top) - 0.3, " overall MAE", color=INK2, fontsize=8.5)
ax.set_xlabel("Validation MAE of compounds containing the element (eV/atom)")
ax.grid(axis="y", visible=False)
ax.set_title("Where the model struggles: 15 hardest elements (≥50 compounds)", loc="left", fontsize=10)
fig.savefig(f"{FIG}/error_by_element.png")

# ---------------- Figure 4: GP uncertainty calibration
if "gp_surrogate" in M:
    sd = np.load(RES / "gp_val_std.npy")
    pg = np.load(RES / "pred_val_gp_surrogate.npy")
    e = np.abs(yva - pg)
    bins = np.quantile(sd, np.linspace(0, 1, 11))
    b = np.clip(np.digitize(sd, bins[1:-1]), 0, 9)
    xs = [sd[b == i].mean() for i in range(10)]
    obs = [np.sqrt(np.mean((yva - pg)[b == i] ** 2)) for i in range(10)]
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    m = max(max(xs), max(obs)) * 1.1
    ax.plot([0, m], [0, m], color=INK2, ls="--", lw=1)
    ax.text(m * 0.62, m * 0.56, "perfectly calibrated", color=INK2, fontsize=8.5, rotation=38)
    ax.plot(xs, obs, color=BLUE, lw=2, marker="o", ms=7)
    ax.set_xlim(0, m); ax.set_ylim(0, m)
    ax.set_xlabel("GP predicted uncertainty σ (eV/atom), binned by decile")
    ax.set_ylabel("Observed RMSE in that bin (eV/atom)")
    g = M["gp_surrogate"]
    ax.set_title(f"GP surrogate: 95% interval covers {g['coverage_95']*100:.0f}% of compounds", loc="left", fontsize=10)
    fig.savefig(f"{FIG}/gp_uncertainty_calibration.png")

# ---------------- Figure 5: Bayesian optimization history
if (RES / "optuna_lgbm.json").exists():
    tr = pd.DataFrame(json.load(open(RES / "optuna_lgbm.json")))
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.scatter(tr["trial"], tr["cv_mae"], s=22, color=GRAY, label="trial", zorder=2)
    ax.step(tr["trial"], tr["cv_mae"].cummin(), where="post", color=BLUE, lw=2, label="best so far", zorder=3)
    ax.set_xlabel("Optuna trial (TPE sampler)"); ax.set_ylabel("3-fold CV MAE (eV/atom)")
    ax.set_title("LightGBM hyperparameter search (training data only)", loc="left", fontsize=10)
    ax.legend(frameon=False)
    fig.savefig(f"{FIG}/bayesopt_history.png")
print("best:", best)
