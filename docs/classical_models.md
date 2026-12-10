# Classical experiments

`python src/classical.py` loads `data/prepared.joblib` and writes an experiment log after each completed fit. The module does not read the official test files.

## Training and validation

The shared preprocessing bundle defines 5,200 fitting systems and 1,300 validation systems. Each fitting example maps the current event record and its causal historical features to the following event. A fixed sample of at most 160,000 fitting examples is drawn uniformly without replacement, with seed 2210. The same sampled examples are used for every classical comparison. The provenance file `results/classical/training_sample.npz` records each sampled system index and current event position. The sampling summary includes a SHA-256 digest of this array.

Every validation system contributes one prediction at the shared, prespecified prefix cutoff. Thus long validation histories receive the same weight as short ones. Log Loss determines model selection. Accuracy supplies a secondary descriptive measure. Probability columns follow the sorted event-class list in the bundle.

The deep-model training budget differs from the fixed target-row sample used here. This comparison addresses practical model performance under the stated budgets, rather than isolating architecture independently of training budget.

## Models and tuning

The uniform model assigns 1/14 to every event. Its Log Loss equals log(14).

The transition baseline counts sampled current-event/next-event pairs and adds one pseudo-count to each table cell. This smoothing prevents zero probabilities. It uses the same 160,000 fitting examples as the learned classical models.

Logistic regression uses the current event indicators, contextual category indicators, numeric measurements, and measurement-missingness flags. It omits historical summaries, time-gap features, event position, and elapsed time. The main tuning choice is inverse regularization strength, C in {0.1, 1.0}. Both runs use the LBFGS solver and a 200-iteration cap. Logged solver warnings must be retained when interpreting results.

Histogram gradient boosting (HGB) uses all 136 engineered features. The two candidate configurations use (80 boosting iterations, 15 leaves) and (140 boosting iterations, 31 leaves). Both use learning rate 0.1, L2 regularization 5, at most 63 histogram bins, and random seed 2210. Internal early stopping is disabled, since a random row split would mix records from the same systems. The shared system-disjoint validation set selects the candidate.

## Controlled ablations

All ablations use the same fitting rows, validation cutoffs, random seed, and selected HGB hyperparameters. They change only the input feature set.

1. No history summaries: remove numeric first differences, trailing numeric means, and trailing event-frequency summaries. Current measurements and time variables remain.
2. No numeric measurements: remove all columns in the sensor group, including severity and missingness flags, plus the corresponding numeric differences and trailing means. Event identity, contextual categories, time variables, and historical event frequencies remain. This is broader than removing physical sensor readings alone.
3. No time features: remove log gap, trailing mean gap, elapsed time, and event index. Numeric and event-frequency historical summaries remain.

The best classical pipeline is the lowest-loss candidate across fitted logistic, HGB, and ablation models. The selected feature set is therefore eligible for final refitting, rather than assuming every added feature helps.

## Outputs and refitting

`results/classical/experiments.json` and `.csv` contain measured loss, accuracy, fitted configuration, feature columns, solver iteration information, warnings, and runtime. Learned-model runtime covers fit and validation probability inference, but excludes model serialization. The zero runtime fields for the uniform and transition reference baselines mean their runtimes were not benchmarked. The common sample-count field records the available classical fitting sample; the uniform predictor itself has no fitted parameters. Individual validation NPZ files contain `probabilities`, `y`, `ids`, and `classes`.

Each model artifact contains the estimator, input-column indices, class order, training seed, and sampled-example count. `src.classical.refit` accepts a locked family/configuration/feature set and refits on a fixed sample drawn from all 6,500 project-training systems. The final pipeline retains the schema and scaler learned from the local fitting systems as a fixed representation, then refits only the predictive model. This keeps the final transformation identical to the validated representation. Official test labels are neither an input nor a tuning resource.
