# EventFlow: implemented evaluation and requirements map

This document describes the implemented pipeline. It is not an alternative experiment plan. Use the README for commands and saved result files for scores, selected settings, and completed run counts.

## Run method

1. Run `python reproduce.py --data-dir data --run-dir reproduced_run` from the project root to reproduce the full pipeline in a new output directory. The source CSV files remain outside the code package.
2. Prepare causal features and the fixed system-level train/validation split.
3. Run classical and neural model comparisons, recording settings and validation predictions.
4. Run the fixed-checkpoint TCN context-sensitivity diagnostic, without fitting or adding model candidates.
5. Generate sampled continuations from the held-out validation systems using the event-only GRU.
6. Freeze the predictive model selected by local validation, refit it, save official test predictions, and then open the official test labels for final evaluation.
7. Generate error-analysis tables, figures, and the PDF report from saved evidence.

Use a fresh run directory for an independent reproduction. The finalization guards prevent silently replacing a selection or repeating model selection after the official evaluation starts.

## Data, targets, and validation

The supplied training data contain 1,203,963 rows from 6,500 systems and 14 event classes. The code sorts each system by event index and rejects duplicate indices or timestamps that go backwards. The target at input row t is that same system's event at t+1. Terminal rows have no observed next-event target.

The local split holds out 20% of complete systems with seed 2210: 5,200 training systems and 1,300 validation systems. Every validation system receives one stored prefix length sampled uniformly from the integers 90 through min(250, history length minus 20), inclusive. If the prefix contains c observations, the final input index is c-1 and the target index is c. The same saved examples and class order apply to every candidate.

The 20-event reserve supplies real continuations for generation analysis. Because training histories have at most 250 rows, local validation prefixes reach at most 230 events. This leaves a mismatch with the longest official 250-event prefixes. The report should state this limitation rather than claim identical cutoff distributions.

Classical models use one fixed, uniform sample without replacement of 160,000 local training target rows. Neural models use all 956,622 local training target rows. The comparison shares validation examples but does not equalize training-data or compute budgets. It is a practical comparison of complete pipelines, not an isolated test of architecture quality.

## Features and preprocessing

The full representation has 136 channels:

| Group | Channels | Contents |
| --- | ---: | --- |
| Event | 14 | One-hot current event |
| Context | 22 | One-hot subsystem, shift, operator group, device family, firmware channel |
| Numerical | 34 | Seventeen sensor/severity values and seventeen missingness indicators |
| Time | 4 | log(1+x) of current gap, trailing mean gap, elapsed time, and event index |
| History | 62 | Numerical first differences and trailing means, plus recent event frequencies |

Trailing numerical means use 8 events, inclusive of the current event. Event-frequency windows use 8 and 32 events. The first observed time gap is measured from time zero. All rolling operations stay within a system. The code never supplies the next timestamp, next sensor reading, or future event to a prediction.

The category vocabulary and median/mean/standard-deviation transform use local training systems only. Scaling statistics exclude each terminal row because it has no supervised next-event target. Event and context indicators remain unscaled. The final refit intentionally reuses this frozen local-training transformation. It refits predictive parameters on the full training-system pool without relearning preprocessing from the former validation systems.

## Models and actual search

| Family | Implemented comparison |
| --- | --- |
| Uniform | Equal probability across all 14 classes |
| Transition table | Previous-event conditional counts, additive smoothing alpha=1 |
| Logistic regression | Current event, context, and numerical group; C=0.1 and C=1.0; L-BFGS; maximum 200 iterations |
| Histogram gradient boosting | All engineered features; joint settings of 80 iterations/15 leaves and 140 iterations/31 leaves |
| GRU | Learned input projection, one recurrent layer; hidden width 32 and 64 |
| Causal TCN | Learned input projection, four residual blocks with dilations 1, 2, 4, 8; hidden width 32 and 64 |
| Event-only GRU | Hidden width 32, one-hot event inputs only; used for autonomous generation |

The boosting learning rate is 0.1, L2 regularization is 5, maximum bins is 63, and internal early stopping is disabled. These are fixed settings. The two boosting candidates change iteration count and leaf count together, so their difference does not isolate either parameter.

Neural runs use AdamW, learning rate 0.003, weight decay 0.0001, dropout 0.1, batch size 32, gradient clipping at norm 1, and at most 10 epochs. Early stopping has patience 2 and retains the lowest fixed-prefix validation loss. The search changes hidden width. Learning rate and training seed are not swept. Ten epochs are a compute limit, not evidence of convergence.

Each TCN block has two kernel-3 convolutions. Its learned receptive field spans 61 input rows. Trailing feature construction extends access to earlier raw observations; the 32-event frequency channel reaches up to 92 raw event positions. GRUs process the full observed prefix. No pretrained parameters or external learned features enter any model.

## Controlled feature comparisons

The code takes the better full-feature boosting setting and holds that setting, sampled targets, split, seed, and validation cutoffs fixed for the following retrained variants:

| Variant | Removed information | Remaining scope |
| --- | --- | --- |
| No history | Numerical differences/means and event-frequency summaries | Current event, context, numerical values/missingness, explicit time |
| No numerical sensors/severity | Raw numerical values, missingness flags, numerical differences and means | Events, context, explicit time, event-frequency summaries |
| No time | All four explicit time channels | Current and historical event/numerical information |

The no-history variant still receives the mean-gap time feature. The no-time variant still receives order-dependent history summaries. Neither removes every possible form of temporal information.

The event-only GRU removes several input groups together and changes input-projection size. Treat it as a representation comparison and a valid generator, not as a sensor-only or architecture-only ablation.

There is no standalone missingness-indicator ablation, transformed-versus-raw-gap ablation, retrained context-length sweep, learning-rate sweep, or multi-seed training study. The following context diagnostic changes inference inputs only.

## Fixed-checkpoint context sensitivity

`python src/context_analysis.py` evaluates the same local-validation TCN with hidden width 64 and the same stored validation cutoffs, while retaining only the most recent 1, 8, 32, 61, or all explicit input rows. Every retained row keeps all 136 precomputed causal features. It does not retrain the model, create new selection candidates, reselect a model, or use official test data.

| Explicit input rows | Validation Log Loss |
| --- | ---: |
| 1 | 2.709228 |
| 8 | 1.828089 |
| 32 | 1.451930 |
| 61 | 1.449626 |
| Full prefix | 1.449626 |

Sixty-one rows reproduce full-prefix probabilities exactly in the saved run, consistent with the TCN receptive field. Shortening the input changes boundary padding and removes learned temporal context. This measures the fixed model's inference-time sensitivity, not the quality of models trained with different context lengths. Even one input row retains historical summaries computed before truncation, so one row does not mean one raw event of information.

Results and procedure: `results/analysis/context_sensitivity.csv`, `context_sensitivity.npz`, and `context_procedure.json`.

## Generative analysis

The event-only GRU uses no unavailable future measurements. The evaluation takes the first 100 eligible local-validation indices in sorted order. It samples five independent 20-event continuations per prefix from the full categorical distribution at temperature 1.0. Every sampled event enters the next step's history. Real future events never feed the generated rollout.

For the principal comparisons, each of the five replicate sets contains one generated continuation per prefix: 100 generated sequences compared with 100 real continuations. The code reports mean and sample standard deviation across these five sets. The standard deviation is not a confidence interval. Pooled 500-sequence results are secondary and use unequal sample sizes.

Diagnostics cover:

- Marginal behavior: event-frequency Jensen–Shannon divergence and event entropy.
- Local order: bigram and trigram Jensen–Shannon divergence.
- Diversity: distinct bigram/trigram ratios, duplicate sequence rates, and duplicates within a prefix's five rollouts.
- Limited similarity to training: maximum same-position event agreement against 5,000 sampled training windows, including exact matches within that bank.
- Ordering control: shuffled real continuations preserve event counts while altering sequence order.

Jensen–Shannon values are divergences using natural logarithms, in [0, ln(2)]. N-grams never cross continuation boundaries. Nearest-neighbor comparisons search a sampled bank, not all training substrings. Low match rates do not establish absence of memorization. Local n-gram agreement does not establish long-range realism. The generator does not evaluate future timing or sensor realism.

The first five evaluated prefixes supply saved examples with the last ten observed events, one real continuation, and five sampled continuations. Deterministic selection supports reproduction but may not represent every held-out system. These systems are held out from parameter fitting, although their next-event validation scores also support early stopping; the generation study is not an independent model-selection holdout.

## Final selection, analysis, and uncertainty

The selection lock chooses the lowest local validation Log Loss among completed refittable logistic, boosting, GRU, and TCN candidates, including evaluated feature variants. Uniform and transition baselines remain reference comparisons. A hash protects the saved experiment record, and selection cannot silently change once locked.

The chosen configuration then refits predictive parameters across all 6,500 training systems. Classical refits use a new deterministic 160,000-target sample from that pool. Neural refits use all available targets for the selected epoch count. The original local-training preprocessing stays fixed.

Official test predictions preserve a saved class order and one row per test system. The code checks probability validity and aligns labels by sequence ID. It writes and hashes predictions before reading official labels. A persisted evaluation-start marker blocks an automatic retry that would repeat refitting after label access.

Analysis includes per-class support, Log Loss and recall; ranked high-loss errors; row-normalized confusion matrices; confidence-bin accuracy and ten-bin expected calibration error; and official test performance by prefix-length group. Numerical-feature correlations use a deterministic 30,000-target sample from local training systems. Missingness-group error analysis is not implemented.

Paired local-validation comparisons use 3,000 bootstrap resamples of systems. Final test Log Loss uses 5,000 bootstrap resamples. These intervals condition on the fitted predictions and chosen configuration. They omit retraining variance and the uncertainty introduced by model selection. The study uses one train/validation split and one main training seed.

## Submission requirements

The course requires a 5–8-page report excluding cover and references, a cover with team name and 2–3 student names, and a Git repository URL accessible to teaching staff. The repository must include executable code, README instructions, dependencies, and the experiment log or results table.

The implemented classical models and two distinct neural architectures meet the structural model requirement. The evidence must also include feature comparisons, tuning records, error analysis, and the sampled generative study. The report and presentation must explain failures and limitations as well as favorable results.

The team presentation and individual oral occur separately. Every member should understand the full pipeline and describe their own actual contribution. Use `docs/oral_preparation.md` for practice. Do not invent team details, contributions, an accessible repository, or results from unfinished runs.

Sources: supplied AI2210 project brief and baseline template; implemented source files; recorded data and sampling summaries. Consult the experiment outputs for final numerical findings.
