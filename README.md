# AI2210 EventFlow

A reproducible next-event prediction study using the supplied EventFlow histories. The project compares a transition table, current-row logistic regression, histogram gradient boosting, a GRU, and a causal temporal convolutional network. It includes controlled feature removals, probability/error analysis, and sampled multi-step event continuations.

## Team

**Team Business** — AI2210 Deep Learning & Neural Networks group project.

- Sheikh Zayed AlNahyan
- Aro Dana
- Saidamirkhon Yusupov

Repository: https://github.com/Saidamirhon07/ai2210-eventflow

Individual contributions are listed in [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md). AI tools assisted with code development, experiment execution, analysis and report drafting; see the disclosure in the report. The submitted report is `output/AI2210_EventFlow_Report.pdf`, and `docs/oral_preparation.md` holds practice questions on the full pipeline.

## Recorded result

The validation-selected model is the width-64 causal TCN, refitted for 10 epochs on all training systems with the frozen fitting-only feature transform.

| Evaluation | Systems | Log Loss | Accuracy |
| --- | ---: | ---: | ---: |
| Fixed local validation | 1,300 | 1.4496 | 53.3% |
| Common final test | 900 | 1.4540 | 55.7% |

The 95% bootstrap interval for final test Log Loss is [1.3701, 1.5415]. It conditions on the fitted model and does not include training or model-selection uncertainty. These values describe the supplied recorded run; a fresh reproduction writes its own metrics in its separate run directory.

## Environment and data

The recorded run uses Python 3.12.14 on CPU. Install the pinned dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Place the original course files in `data/` with these exact names:

```text
data/eventflow_train.csv
data/eventflow_test.csv
data/eventflow_test_labels.csv
```

The paths are relative to the project root. The source data are supplied by the course and should be obtained from its authorized distribution. They are not duplicated into the project archive. If an uploaded filename includes `(1)`, rename the local copy to the exact name above.

The training file has 1,203,963 rows, 6,500 systems and 14 classes. The preparation step validates chronological order and event-index uniqueness, records the data hash, and produces `data/prepared.joblib`. That cache is reproducible and need not be committed.

## Full reproduction

From the project root, run:

```bash
python reproduce.py --data-dir data --run-dir reproduced_run
```

Use a new directory for every independent rerun. The command preserves the original results, runs the entire pipeline in order, and records subprocess status and runtime in `reproduced_run/run_log.json`. It stops on any failure. It creates the new report under `reproduced_run/output/`.

The full run performs multiple neural and tree fits and may take several minutes or longer, depending on the CPU. Per-trial timings and neural epoch times appear in the supplied logs. The recorded model runs overlapped other project work, so these wall times are descriptive rather than a controlled speed comparison. Do not use test outcomes to change hyperparameters and then present the same test score as an untouched final evaluation.

## Pipeline stages

The following commands document the individual stages. Run them in a clean output directory or use the full reproduction command above. Existing final scores are protected against accidental reevaluation.

```bash
python src/prepare.py --data-dir data
python src/classical.py
python src/deep.py
python src/context_analysis.py
python -m src.generation
python src/finalize.py --data-dir data
python src/analyze.py
python src/report.py
```

`src/generation.py` uses a package-relative import, so run it with `python -m src.generation`, not `python src/generation.py`.

The notebook `EventFlow.ipynb` is an entry point for inspecting results and launching the scripts. The scripts are the authoritative reproducible implementation.

## Method and information boundaries

- Seed 2210 defines a split of 5,200 whole systems for fitting and 1,300 for validation. Systems never cross the split.
- Each validation system contributes one fixed prediction. The prefix length is sampled uniformly from 90 through `min(250, length - 20)`. Saved cutoffs and IDs remain identical for every candidate.
- The reserved 20-event suffix supports generation. The maximum validation prefix is therefore 230, shorter than the longest official 250-event test prefixes. This is a stated validation limitation.
- The 136 inputs comprise event identity, contextual categories, numeric values and missingness, four time/position values, and trailing numeric/event summaries. Every operation is causal.
- Vocabulary, imputation and scaling use only fitting systems. The final refit intentionally retains this fitted feature transform and refits predictive parameters on all training systems.
- Every classical fit uses the same 160,000 sampled fitting transitions. Neural fits use all fitting transitions. This is a practical comparison under documented budgets, not an equal-data/equal-compute architecture experiment.
- Width and regularization choices use validation Log Loss. The HGB ablations hold sampled rows, validation targets, seed and chosen HGB settings fixed.
- `finalize.py` saves `selection_lock.json`, refits the chosen configuration, writes/hashes test probabilities, and only then reads official test labels. The labels never enter training or tuning.
- The fixed-checkpoint TCN context diagnostic truncates explicit input rows while retaining their precomputed causal features. It neither retrains the model nor removes historical summaries from each remaining row. It does not change model selection.
- The event-only GRU samples five 20-event continuations from each of 100 held-out prefixes. It never receives real future events, sensors or time gaps. Marginal, bigram, trigram, diversity and limited nearest-training-window diagnostics are all recorded.

## Recorded outputs

| Path | Contents |
| --- | --- |
| `results/experiment_log.csv` | Consolidated candidate Log Loss, accuracy, training epochs and runtime |
| `results/classical/experiments.json` | Exact classical configurations, feature columns, warnings and scores |
| `results/classical/training_sample.npz` | Sampled system indices and target positions |
| `results/deep/*_epochs.json` | Neural training and validation losses by epoch |
| `results/deep/*_result.json` | Neural configurations, selected epoch, parameter count and score |
| `results/split.json` | Fixed fitting and validation system IDs |
| `results/validation_cutoffs.csv` | One cutoff per validation system |
| `results/generation/metrics.json` | Full generation procedure and diagnostics |
| `results/generation/examples.json` | Real suffixes and five sampled continuations per example |
| `results/generation/rollouts.npz` | All real/generated sequences and sampled training-window bank |
| `results/final/selection_lock.json` | Model selection frozen before official test scoring |
| `results/final/test_predictions.csv` | One system ID plus 14 class-probability columns |
| `results/final/test_metrics.json` | Official test score, bootstrap interval, timing and hashes |
| `results/analysis/` | Per-class results, individual errors, calibration, paired differences and frozen-TCN context sensitivity |
| `results/figures/` | Reproducible plots used in the PDF |
| `output/AI2210_EventFlow_Report.pdf` | Seven content pages plus cover and references |

Final model files and the fitted preprocessing object live in `results/final/`. Intermediate classical and neural model artifacts are also retained.

## Prediction without test labels

The saved final model supports inference from observed event histories without a label file:

```bash
python src/predict.py \
  --input data/eventflow_test.csv \
  --model-dir results/final \
  --output new_predictions.csv
```

The output preserves sorted system order, names each probability column with its class, and checks finite normalized probabilities. Match external labels by `sequence_id`, never by an assumed row order.

## Verification

```bash
python -m unittest discover -s tests -v
python -m src.deep --check
python -m src.generation --check
```

Tests check causal feature construction, system isolation, fitting-only preprocessing, next-event target alignment, padding, and neural future-perturbation invariance. Generation checks verify Jensen-Shannon conventions, n-gram boundaries, ordering sensitivity and duplicate counting. Small floating-point differences can occur across library builds and hardware, even with fixed seeds.

## Limits

The study uses one split and one main training seed. Runs are compute-bounded at 10 epochs rather than guaranteed to converge. Candidate selection can overfit this validation set. Reported bootstrap intervals condition on fitted predictions and do not capture retraining or hyperparameter-search uncertainty. Short event-only generation does not demonstrate realistic timing, sensor values or long-range system behavior. Generation prefixes come from validation systems that also inform generator epoch selection, so this is not a fully independent model-selection audit. A limited nearest-neighbour search over 5,000 sampled training windows does not prove the absence of memorization. Performance on simulated histories does not establish performance in real operational systems.

## References

- Supplied AI2210 project brief and baseline notebook.
- Bai, Kolter and Koltun (2018), [An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling](https://arxiv.org/abs/1803.01271).
- [PyTorch GRU documentation](https://docs.pytorch.org/docs/2.15/generated/torch.nn.GRU.html).
- [Scikit-learn Log Loss documentation](https://scikit-learn.org/1.8/modules/generated/sklearn.metrics.log_loss.html).
