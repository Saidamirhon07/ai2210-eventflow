# EventFlow: individual oral preparation

This guide describes the implemented pipeline. It does not invent scores or a winning model. Answers about measured performance and selected settings must use the final experiment log. Each team member should understand the complete pipeline and describe only their actual contribution.

## Implemented pipeline at a glance

- Split complete systems 80/20 with seed 2210, giving 5,200 training and 1,300 validation systems. Evaluate one stored cutoff per validation system.
- Draw each validation prefix length between 90 and min(250, sequence length minus 20), inclusive, with a fixed random generator. This reaches at most 230 events because training histories end at 250. Reserve the following real events for held-out continuation analysis; state the mismatch with official prefixes as long as 250.
- Encode current events and context categories, numerical measurements and missingness indicators, observed time features, numerical changes and trailing means, and recent event frequencies. Every history feature is causal and system-local.
- Fit the category schema and numerical median/mean/standard-deviation transform using local training systems. Reuse that frozen transform during final refit. This deliberately leaves some preprocessing information unused rather than changing the representation after model selection.
- Compare uniform and smoothed transition baselines, current-row logistic regression, histogram gradient boosting with engineered history, a GRU, and a causal TCN. All learned parameters start from scratch.
- Classical learners use the same deterministic sample of at most 160,000 target rows. Neural learners use all 956,622 valid next-event target rows from local training systems. The comparison uses identical validation examples but unequal training-data budgets.
- Tune logistic C over 0.1 and 1.0, histogram boosting over two joint tree-count/leaf-count settings, and neural hidden width over 32 and 64. Neural learning rate is fixed at 0.003; do not claim it was tuned.
- Retrain controlled boosting ablations without history, without all numerical sensor/severity information and its derived history, and without explicit time features. Train a separate event-only GRU for generation.
- Evaluate the fixed TCN-64 checkpoint with 1, 8, 32, 61, and all explicit input rows as an inference-time sensitivity diagnostic. Keep all precomputed features. Do not treat these as retrained candidates or reselect the model from them.
- Generate five 20-event sampled continuations from each of 100 deterministic held-out prefixes at temperature 1. Evaluate sample-size-matched event, bigram, trigram, diversity, and sampled-training-neighbor diagnostics.
- Freeze the selected configuration using local validation. Refit predictive parameters using the full training-system pool, with the same 160,000-target budget if a classical model wins or all targets if a neural model wins. Write test probabilities before opening official test labels.

## Task and evaluation

**1. What does the model predict?**  
A probability distribution over the next event, given only the observed history of one system.

**2. What is the main metric?**  
Multiclass Log Loss: the average negative natural logarithm of the probability assigned to the true class. Lower is better.

**3. Why use Log Loss rather than accuracy alone?**  
The task requires probabilities. Log Loss measures their quality and penalizes confident mistakes strongly. Accuracy ignores confidence.

**4. What does a uniform baseline achieve?**  
With 14 classes, every probability is 1/14 and Log Loss is ln(14), approximately 2.639. This mathematical reference also serves as a pipeline sanity check.

**5. Does a lower validation score prove one model is always better?**  
No. The score depends on the split, selected cutoffs, and training randomness. Use the same evaluation examples and examine uncertainty and the size of the difference.

**6. What is a useful secondary metric?**  
Accuracy helps explain top-class decisions. Class-wise loss and calibration help explain probability errors. They do not replace the required Log Loss.

## Data and leakage

**7. How do you create the target?**  
Sort rows within each sequence. At time t, the label is the event at t+1 in the same sequence. The final observed training row has no next-event label. For a prefix of c events, the last input index is c-1 and the target index is c.

**8. Why split by system instead of randomly splitting rows?**  
Rows from one system share context and overlapping histories. A row split would let the model see closely related data from validation systems during training.

**9. Why evaluate at a fixed cutoff?**  
The official task asks for one prediction at the end of each prefix. We store one cutoff per validation system and reuse it across all comparisons. This matches the evaluation unit and prevents changing examples between models.

**10. What is future-information leakage?**  
Using data unavailable at the prediction time. Examples include a future sensor reading, a centered rolling average, a whole-history mean, or the next event itself.

**11. Why fit preprocessing only on the training split?**  
Imputation values, scales, and category vocabularies also learn from data. Fitting them on validation data gives the training pipeline information it should not receive.

**12. When should you use the provided test labels?**  
Only for the final evaluation after choosing the pipeline using training-derived validation. They must not guide features, tuning, early stopping, calibration, or model selection.

**13. How should you handle missing sensor values?**  
The code replaces missing values using local-training medians and adds missingness indicators. We did not run a standalone indicator ablation, so we should not claim a separately measured benefit from the indicators.

**14. Why exclude sequence_id as a predictor?**  
It identifies a system rather than a general operational pattern. Held-out systems have new identifiers.

**15. What does the time gap mean?**  
It is the elapsed time since the preceding observed event. It uses past and current information. It is not the unknown gap to the next event.

**16. Why consider log-transforming time gaps?**  
Large gaps may dominate the numerical range. log(1 + gap) compresses that range. We did not compare raw gaps against log-transformed gaps directly, so the study does not isolate the effect of that transformation.

**17. Which history features does the code provide?**  
Numerical first differences, trailing 8-event numerical means, and event frequencies over the last 8 and 32 events. Explicit time features include the observed gap, an 8-event mean gap, elapsed time, and event index after log(1+x) transformation. Controlled comparisons assess feature groups, not the separate value of every individual channel.

## Models

**18. What does multinomial logistic regression learn?**  
A linear score for each class, followed by softmax to obtain class probabilities. It provides a simple, interpretable reference.

**19. What is its main limitation?**  
It does not learn complex nonlinear temporal interactions automatically. History matters only through the features supplied to it.

**20. What does regularization do in logistic regression?**  
It discourages large coefficients. In common implementations, smaller C means stronger regularization. Choose C using validation.

**21. How does a GRU use history?**  
It reads observations in order and updates a hidden state. Reset and update gates control how past information combines with the current input.

**22. Why might a GRU help here?**  
It could learn patterns involving event order and changing measurements. This is a hypothesis until its validation results support it.

**23. What limits a GRU?**  
It processes steps sequentially, has a finite hidden state, and may fail to retain useful long-range patterns. Our GRU receives the full observed prefix; we did not impose or compare short context windows.

**24. What does a temporal convolutional network do?**  
It applies learned filters along the time axis. Dilated filters reach earlier observations without requiring a very large filter.

**25. What makes the convolution causal?**  
The output at time t uses only inputs at or before t. Left padding or equivalent cropping prevents access to later observations.

**26. What is the receptive field?**  
The number of input rows able to influence an output. Our TCN has two kernel-3 convolutions at each dilation 1, 2, 4, and 8, giving 1 + 4 × (1 + 2 + 4 + 8) = 61 rows. Engineered 32-event frequency features can extend the underlying raw-event reach to 92 events. A GRU reads the full supplied prefix.

**27. Why are a GRU and a TCN genuinely different architectures?**  
A GRU passes a recurrent state through time. A TCN uses temporal convolution filters. Their information flow and computation differ.

**28. Does a larger model guarantee a better result?**  
No. It may fit noise, need more training, or generalize worse. Compare measured performance and computational cost.

**29. How does this implementation represent event categories?**  
It uses one-hot event channels and a learned dense input projection. There is no separate event-embedding table and no pretrained embedding. The projection learns representations from the project training data.

**30. Why mask padded positions?**  
Padding makes batches rectangular but is not observed data. It must not contribute target loss or be mistaken for a valid final event.

## Optimization and experiments

**31. What objective trains the deep models?**  
Cross-entropy on next-event labels. Without extra weighting or smoothing, its mean corresponds to multiclass Log Loss.

**32. What does the learning rate control?**  
The size of parameter updates. Excessive values may destabilize training; very small values may slow learning.

**33. Why use early stopping?**  
Keep the checkpoint with the best training-derived validation loss instead of assuming the last epoch generalizes best.

**34. What makes an ablation controlled?**  
Change one component while keeping the split, evaluation examples, remaining settings, and training budget fixed. Retrain if removing that component changes the learned pipeline.

**35. How would you test whether time information helps?**  
The boosting no-time ablation removes the explicit time feature group while keeping the selected boosting configuration, target sample, and validation examples fixed. It still receives recent-event history, so it tests explicit timing rather than all temporal information.

**36. What did the context-sensitivity diagnostic show?**  
With the same trained TCN-64 and stored features, validation loss was 2.709228 for one input row, 1.828089 for eight, 1.451930 for 32, and 1.449626 for 61 or the full prefix. Sixty-one rows reproduced full-prefix probabilities exactly. This is an inference-time diagnostic, not a comparison of separately trained models.

**37. Why not remove a feature only at inference?**  
That creates a distribution shift. It tests reliance or robustness, not the performance of a model trained without the feature.

**38. What should the experiment log contain?**  
Run identifier, seed, split, features, model settings, training budget, selected epoch, validation metrics, runtime, and saved output paths.

**39. What should you say if an added feature worsens validation loss?**  
Report the result. It may add noise, redundancy, or optimization difficulty. Avoid a causal explanation without a controlled test supporting it.

**40. How should you refit the selected model?**  
Fix the design using validation first. Keep the local-training preprocessing frozen. Refit the chosen model using the full training-system pool and its recorded sample or epoch budget. Write official test predictions, then read the labels and evaluate once.

## Error analysis and generation

**41. What errors should you examine?**  
The implemented analysis reports high-loss cases, class-level loss and recall with support counts, confusion matrices, confidence calibration, and test prefix-length groups. It does not include missingness-group error analysis.

**42. Why might rare-class loss be unreliable?**  
A small number of examples produces noisy averages. Include support counts and avoid strong claims from a few cases.

**43. How do you generate a continuation?**  
Predict the next-event distribution, sample one event, append it, and repeat. Use several independent sampled rollouts from each held-out prefix.

**44. Why is greedy generation insufficient?**  
It always chooses the most probable event and does not measure the range of outcomes represented by the model.

**45. What does sampling temperature do?**  
Divide logits by temperature before softmax. Lower values concentrate probability; higher values spread it. Temperature 1 uses the model's original distribution.

**46. Why use an event-only model for rollouts?**  
Future sensor readings are unknown after the first generated event. An event-only generator avoids inventing those inputs or leaking the real future.

**47. What is exposure bias?**  
During training, the model usually sees real past events. During generation, it sees its own sampled events, so errors may accumulate.

**48. Which three diagnostics cover different generation properties?**  
Event-frequency Jensen-Shannon divergence measures marginal behavior. Bigram or trigram divergence measures local order. Duplicate rates or distinct n-gram ratios measure diversity.

**49. What does Jensen-Shannon divergence measure?**  
The difference between two probability distributions. Zero means equal distributions. With natural logarithms, the divergence is at most ln(2); its square root is Jensen-Shannon distance.

**50. Does matching event frequency prove good generation?**  
No. A shuffled sequence could preserve counts but destroy order. Include ordering diagnostics and inspect representative rollouts.

**51. Does a high distinct n-gram ratio prove realism?**  
No. Random noise can be diverse. Interpret diversity together with marginal and ordering quality, using equal-sized comparison samples.

**52. Does no exact training match prove no memorization?**  
No. It only shows the checked continuations did not exactly match the searched training windows. Partial copying or other forms of memorization remain possible.

**53. What do bigram diagnostics miss?**  
Dependencies spanning more than two events. They do not establish long-range structure or operational plausibility.

**54. How should examples be selected?**  
The code takes the first 100 eligible validation indices in sorted order and shows the first five examples. It saves the last 10 observed events, the real continuation, and five sampled continuations. This is reproducible but may not represent the entire validation population.

**55. What must every team member know before the oral?**  
The final model and score, exact split and cutoff rules, important settings, strongest controlled result, failure cases, generation setup and metrics, reproduction command, and their actual contribution.

## Additional questions for the implemented comparison

**56. Why include histogram gradient boosting?**  
It learns nonlinear interactions in tabular features and provides a nonlinear classical comparison with logistic regression. Engineered causal summaries supply its history information.

**57. Were all approaches trained on the same number of target rows?**  
No. Classical approaches use at most 160,000 sampled targets, while neural approaches use every valid target from local training systems. We use identical validation cutoffs, but this is a practical pipeline comparison, not a controlled architecture-only comparison.

**58. Why keep the local scaler frozen during final refit?**  
It preserves the exact feature representation used to select the model and avoids additional preprocessing decisions after selection. It is conservative: the additional training systems influence predictive weights, not the median, scale, or category vocabulary.

**59. Does the no-sensor ablation remove every numerical measurement?**  
It removes numerical sensor/severity columns, their missingness indicators, their first differences, and their trailing means. Event identities, context categories, explicit time features, and event-frequency summaries remain. Severity is grouped with numerical sensors, so the label must state that limitation.

**60. Does the event-only GRU isolate sensors alone?**  
No. It removes context, timing, all measurements, and engineered history features together. Its purpose is a valid autonomous generator and an input-representation comparison, not a sensor-only causal test.

**61. How strong is the memorization check?**  
It compares each continuation with a fixed sampled bank of 5,000 training windows using same-position event agreement. It does not search every training window. A low exact-match rate is limited evidence and does not prove no memorization.

**62. What uncertainty do five generation runs measure?**  
Variation across five sampled continuations for the same held-out prefix set. The reported sample standard deviation is not a confidence interval and does not measure all dataset or training uncertainty.

**63. Why include shuffled real continuations?**  
Shuffling preserves event counts and breaks order. Its zero marginal divergence and changed ordering metrics demonstrate why frequency matching alone is insufficient.

**64. Did you run several training seeds?**  
No. The study uses one system split and main training seed 2210. Bootstrap resampling and stochastic rollouts add uncertainty diagnostics, but they do not replace repeated model training.

**65. What do the reported bootstrap intervals omit?**  
They condition on the fitted predictions and selected configuration. They do not include variation from retraining or repeating the hyperparameter search.

**66. Does the no-history boosting variant remove all temporal information?**  
No. It removes the history group but retains explicit time channels, including the trailing mean gap. Likewise, the no-time variant still receives order-dependent history summaries.

**67. Why is the generation study not an untouched model-selection holdout?**  
The selected systems never enter gradient fitting, but their next-event validation scores also support early stopping. Generation provides a held-out analysis of the fitted model, not an independent validation set for the entire model-selection procedure.

**68. Does one input row in the context diagnostic mean only one event of information?**  
No. Each row retains precomputed trailing means, differences, event frequencies, and time summaries. Truncation removes explicit neural input rows but does not erase the older information inside those features.

**69. Did context sensitivity change the selected model?**  
No. The diagnostic uses the same saved local TCN-64 weights and validation cutoffs. It adds no model candidates, changes no parameters, and does not alter official predictions or use official test data.

## Complete from the final saved results

- Selected model and reason: consult the locked selection record.
- Validation Log Loss and evaluation support: consult the experiment table.
- Final test Log Loss: consult the final evaluation output.
- Best and unsuccessful changes: consult matched experiment rows.
- Main failure case: consult the error-analysis output.
- Generation count, length, temperature, and diagnostics: consult the generation configuration and results.
- Personal contribution: write an accurate account of work actually completed and understood.

Source: supplied AI2210 EventFlow project brief and baseline template. This study guide does not replace the team's review of the implemented code and measured results.
