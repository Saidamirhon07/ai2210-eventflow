"""Validation Log Loss by prefix length for the best model of each family.

Uses only saved validation predictions; no model is retrained and the test set is not used.
"""
import numpy as np
import pandas as pd

tcn = np.load("results/deep/tcn_h64_validation.npz")
gru = np.load("results/deep/gru_h64_validation.npz")
hgb_path = "results/classical/hgb_80_15_validation.npz"
hgb = np.load(hgb_path, allow_pickle=True)

y = tcn["targets"]
assert (gru["targets"] == y).all(), "not aligned"
assert (hgb["y"] == y).all(), "not aligned"
rows = np.arange(len(y))
losses = {
    "TCN width 64": -np.log(tcn["probabilities"][rows, y]),
    "GRU width 64": -np.log(gru["probabilities"][rows, y]),
    "HGB 80/15": -np.log(hgb["probabilities"][rows, y]),
}

bins = [90, 130, 170, 210, 231]
labels = ["90-129", "130-169", "170-209", "210-230"]
bucket = pd.cut(tcn["cutoffs"], bins=bins, labels=labels, right=False)

table = pd.DataFrame({"prefix_length": bucket, **losses})
grp = table.groupby("prefix_length", observed=True)
summary = grp.mean().round(4)
summary.insert(0, "n", grp.size())
summary.to_csv("results/analysis/validation_by_length.csv")
print(summary.to_string())
