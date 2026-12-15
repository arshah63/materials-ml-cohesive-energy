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

## Data sources and license
- **Training/test compounds and cohesive energies** were provided as course files for NANOx81 (Data Science in
  Materials Science, UC San Diego). The IDs show where the entries come from:
  - `matpes-20240214_…` IDs: the **MatPES** dataset (Materials Virtual Lab, UC San Diego, and the Materials Project),
    released under the BSD-3-Clause license (https://github.com/materialyzeai/matpes).
  - `mp-…` IDs: the **Materials Project** database (https://materialsproject.org).
  - The cohesive-energy labels and the train/test split were prepared by the course, not by me.
- **`element_properties.csv`** was also provided by the course; its original source is not identified here.
- **Elemental properties used as features** (atomic number, mass, radii, ionization energy, electron affinity,
  electronegativity, melting/boiling points) come from **pymatgen**'s periodic-table data.
- The data is redistributed here for reproducibility. All credit for the underlying DFT calculations belongs to
  the MatPES and Materials Project teams. Please cite them (below) if you use it.

## Authorship and AI-assistance disclosure
- **Original notebook (Mar–Jun 2025):** written by Ansh Shah for NANOx81 lab 3. `src/featurize_original.py` and
  `src/reproduce_original.py` reproduce it as written, bugs included, for comparison.
- **Extension (Dec 2026):** the bug fixes, new models, Bayesian optimization, GP surrogate, residual analysis,
  figures, and this README were written with substantial help from **Claude (Anthropic)**, an AI assistant,
  working under Ansh Shah's direction. Ansh chose the goals and reviewed the results.
- All numbers in this README come from the logs and JSON files in `results/`.

## References
**Data**
- A. D. Kaplan, R. Liu, J. Qi, T. W. Ko, B. Deng, J. Riebesell, G. Ceder, K. A. Persson, S. P. Ong,
  "A Foundational Potential Energy Surface Dataset for Materials," arXiv:2503.04070 (2025).
  https://doi.org/10.48550/arXiv.2503.04070
- A. Jain, S. P. Ong, G. Hautier, W. Chen, W. D. Richards, S. Dacek, S. Cholia, D. Gunter, D. Skinner, G. Ceder,
  K. A. Persson, "Commentary: The Materials Project," APL Materials 1, 011002 (2013). https://doi.org/10.1063/1.4812323

**Software**
- pymatgen: S. P. Ong et al., Computational Materials Science 68, 314–319 (2013). https://doi.org/10.1016/j.commatsci.2012.10.028
- scikit-learn: F. Pedregosa et al., Journal of Machine Learning Research 12, 2825–2830 (2011).
- PyTorch: A. Paszke et al., Advances in Neural Information Processing Systems 32 (2019).
- LightGBM: G. Ke et al., Advances in Neural Information Processing Systems 30 (2017).
- XGBoost: T. Chen, C. Guestrin, Proc. 22nd ACM SIGKDD, 785–794 (2016).
- Optuna: T. Akiba, S. Sano, T. Yanase, T. Ohta, M. Koyama, Proc. 25th ACM SIGKDD, 2623–2631 (2019).
- TPE sampler: J. Bergstra, R. Bardenet, Y. Bengio, B. Kégl, Advances in Neural Information Processing Systems 24 (2011).
- NumPy: C. R. Harris et al., Nature 585, 357–362 (2020).
- SciPy: P. Virtanen et al., Nature Methods 17, 261–272 (2020).
- pandas: W. McKinney, Proc. 9th Python in Science Conference, 56–61 (2010).
- Matplotlib: J. D. Hunter, Computing in Science & Engineering 9, 90–95 (2007).
- seaborn: M. L. Waskom, Journal of Open Source Software 6, 3021 (2021).
