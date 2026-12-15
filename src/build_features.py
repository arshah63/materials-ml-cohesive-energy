"""Build and cache the fixed (51) and extended (71) feature sets."""
import sys, time
sys.path.insert(0, "src")
from data import load_dedup
from featurize_fixed import featurize

_, d, test = load_dedup(fix_nan_formula=True)
print("unique formulas:", len(d), "test:", len(test))
for ext, tag in [(False, "fixed"), (True, "extended")]:
    t = time.time()
    X, miss = featurize(list(d.formula_pretty) + list(test.formula_pretty), extended=ext)
    tr, te = X.iloc[: len(d)].reset_index(drop=True), X.iloc[len(d):].reset_index(drop=True)
    tr["formula"], tr["y"] = d.formula_pretty.values, d.cohesive_energy_per_atom.values
    te["formula"], te["matpes_id"] = test.formula_pretty.values, test.matpes_id.values
    tr.to_parquet(f"cache_{tag}_train.parquet"); te.to_parquet(f"cache_{tag}_test.parquet")
    print(tag, tr.shape[1] - 2, "features; elemental values median-filled:", miss, f"{time.time()-t:.1f}s")
