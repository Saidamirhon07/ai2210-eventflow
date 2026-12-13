"""Two post-hoc checks on saved validation predictions of the deep models.

1. Equal-weight average of the TCN and GRU (width 64) probabilities.
2. Temperature scaling of the TCN, cross-fitted over two halves of the
   validation systems so the reported score is not tuned on itself.

No model is retrained, the selected final model is unchanged, and the test
set is not used.
"""
import json

import numpy as np

tcn = np.load("results/deep/tcn_h64_validation.npz")
gru = np.load("results/deep/gru_h64_validation.npz")
y = tcn["targets"]
assert (gru["targets"] == y).all(), "prediction files are not aligned"


def log_loss(p, idx=slice(None)):
    return float(-np.log(np.clip(p[idx][np.arange(len(y[idx])), y[idx]], 1e-12, 1)).mean())


def scale(p, t):
    z = np.log(np.clip(p, 1e-12, 1)) / t
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


p_tcn = tcn["probabilities"].astype(float)
p_gru = gru["probabilities"].astype(float)
ensemble = (p_tcn + p_gru) / 2

rng = np.random.default_rng(2210)
half = rng.permutation(len(y)) < len(y) // 2
grid = np.round(np.arange(0.70, 1.51, 0.01), 2)
cross_fitted = np.empty_like(p_tcn)
chosen = {}
for fit_mask, name in [(half, "A"), (~half, "B")]:
    best_t = min(grid, key=lambda t: log_loss(scale(p_tcn, t), fit_mask))
    chosen[f"fitted_on_half_{name}"] = float(best_t)
    cross_fitted[~fit_mask] = scale(p_tcn[~fit_mask], best_t)

result = {
    "tcn_h64": round(log_loss(p_tcn), 4),
    "gru_h64": round(log_loss(p_gru), 4),
    "equal_weight_ensemble": round(log_loss(ensemble), 4),
    "tcn_temperature_cross_fitted": round(log_loss(cross_fitted), 4),
    "temperatures": chosen,
    "note": "Validation only; exploratory; the final submitted model is unchanged.",
}
json.dump(result, open("results/analysis/ensemble_temperature.json", "w"), indent=2)
print(json.dumps(result, indent=2))
