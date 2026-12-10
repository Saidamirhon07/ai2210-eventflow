"""Recompute the final test Log Loss and accuracy from saved predictions."""
import numpy as np
import pandas as pd
pred = pd.read_csv("results/final/test_predictions.csv").set_index("sequence_id")
labels = pd.read_csv("data/eventflow_test_labels.csv").set_index("sequence_id")
["next_event"]
pred = pred.loc[labels.index]
true_prob = pred.values[np.arange(len(labels)), pred.columns.get_indexer(labels)]
print(f"Systems: {len(labels)}")
print(f"Test Log Loss: {-np.log(true_prob).mean():.4f}")
print(f"Accuracy: {(pred.idxmax(axis=1) == labels).mean():.4f}")
