"""Recompute the final test Log Loss and accuracy from saved predictions."""
import numpy as np
import pandas as pd

pred = pd.read_csv("results/final/test_predictions.csv")
pred = pred.set_index("sequence_id")
lab = pd.read_csv("data/eventflow_test_labels.csv")
labels = lab.set_index("sequence_id")["next_event"]
pred = pred.loc[labels.index]
idx = pred.columns.get_indexer(labels)
true_prob = pred.values[np.arange(len(labels)), idx]
print(f"Systems:       {len(labels)}")
print(f"Test Log Loss: {-np.log(true_prob).mean():.4f}")
acc = (pred.idxmax(axis=1) == labels).mean()
print(f"Accuracy:      {acc:.4f}")
