# Extra analyses after the report

These analyses were added after the report was written. They use only saved results and validation predictions: no model is retrained, the selected final model and all reported numbers are unchanged, and the test labels are not used.

## Results summary table (Saidamirkhon Yusupov)

`scripts/results_table.py` turns the experiment log into a ranked table in `docs/results_summary.md`. It confirms the selection: the width-64 TCN has the lowest validation Log Loss (1.4496) of 14 candidates, followed by the width-64 GRU (1.4679).
