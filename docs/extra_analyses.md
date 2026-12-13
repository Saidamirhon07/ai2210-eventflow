# Extra analyses after the report

These analyses were added after the report was written. They use only saved results and validation predictions: no model is retrained, the selected final model and all reported numbers are unchanged, and the test labels are not used.

## Results summary table (Saidamirkhon Yusupov)

`scripts/results_table.py` turns the experiment log into a ranked table in `docs/results_summary.md`. It confirms the selection: the width-64 TCN has the lowest validation Log Loss (1.4496) of 14 candidates, followed by the width-64 GRU (1.4679).

## Validation Log Loss by prefix length (Aro Dana)

scripts/validation_by_length.py splits the 1,300 validation cutoffs into four prefix-length groups and compares the best model of three families (results/analysis/validation_by_length.csv). The TCN has the lowest loss in three of the four groups; in the 130-169 group the GRU is slightly lower (1.4807 vs 1.4870). Only 27 cutoffs fall in 210-230 events, so that group is noisy, and validation has no cutoffs above 230.

## Ensemble and temperature scaling (Sheikh Zayed AlNahyan)

scripts/ensemble_temperature.py runs two checks on saved validation predictions (`results/analysis/ensemble_temperature.json`). An equal-weight average of the width-64 TCN and GRU gives validation Log Loss 1.4459, slightly below the TCN alone (1.4496): a possible next step, though the gain is small and comes from one seed. Temperature scaling of the TCN, fitted on one half of the validation systems and scored on the other, picks temperatures of 1.00 and 1.01 and does not improve the loss (1.4497), so the TCN's probabilities are already well calibrated on validation.
