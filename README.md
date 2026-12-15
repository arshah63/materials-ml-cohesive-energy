# Predicting Cohesive Energy from Composition (extended NANOx81 lab 3)

Ansh Shah. Original class project Mar–Jun 2025; extended Dec 2026.

Predicts DFT cohesive energy per atom (eV/atom) from chemical formula alone. 60,397 unique compounds
(lowest-energy polymorph per formula). Every model is scored on the **same 12,080 held-out compounds**
used in the original notebook (80/20 split, random_state=42). Hyperparameters are tuned on training data only.

## Results (validation set)
| Model | R² | MAE (eV/atom) |
|---|---|---|
| Mean baseline | 0.00 | 1.059 |
| Linear (original notebook) | 0.781 | 0.456 |
| MLP, scikit-learn (original notebook) | 0.922 | 0.248 |
| Ridge (fixed features) | 0.814 | 0.421 |
| GP surrogate (2,000-compound subset, 12 features) | 0.863 | 0.341 |
| Random Forest | 0.936 | 0.204 |
| XGBoost | 0.948 | 0.172 |
| LightGBM + Bayesian optimization (Optuna TPE, 30 trials) | 0.950 | 0.168 |
| **PyTorch MLP + Bayesian optimization (10 trials)** | **0.949** | **0.161** |

Best model cuts MAE by 35% vs. the original MLP (0.248 → 0.161).

## Bugs fixed in the original featurization
1. All 5 covalent-radius features were 0 (pymatgen has no `covalent_radius`); now taken from `element_properties.csv`.
2. pandas read the formula "NaN" (sodium nitride) as missing, dropping 37 rows; fixed with `keep_default_na=False`.
3. Weights could pair with the wrong element when a property was missing (affected 241 Pa compounds).
4. Missing elemental values zeroed a compound's statistics; now median-filled per property.
Extended set adds 4 properties from `element_properties.csv` (loaded but unused originally): 71 features.

## Residual / anomaly analysis
404 compounds (3.3%) have |residual| > 4 robust σ; they cause 23% of total error. Excluding them, MAE is 0.127.
Most anomalies are over-predicted (model says more strongly bound than DFT). Hardest elements: Tb, Tc, Re, Pa, Be.
See `results/validation_residuals.csv`, `results/mae_by_element.csv`, `figures/`.

## GP surrogate: honest note
The 95% interval covers 94.9% of compounds (well calibrated overall), but its per-compound σ barely ranks which
compounds are wrong (Spearman 0.03). Exact GPs are O(n³), so it was limited to 2,000 training points.

## Run
pip install pymatgen pandas scikit-learn lightgbm xgboost optuna torch pyarrow matplotlib
Data is included in data/. Then:
python src/build_features.py; python src/reproduce_original.py; python src/models_classic.py extended 30
python src/torch_mlp.py 10; python src/gp_surrogate.py 2000 12; python src/analysis.py
