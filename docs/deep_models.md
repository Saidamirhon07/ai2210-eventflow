# Sequence model implementation

All learnable parameters start from random initialization. No pretrained model,
embedding, external labels, or external data enter training.

Both architectures first map the 136 prepared features to a hidden vector using a
linear layer, per-event LayerNorm and GELU. The GRU then applies one unidirectional
recurrent layer to the complete observed prefix. The TCN uses four residual blocks,
with dilations 1, 2, 4 and 8. Each block contains two width-three convolutions with
left padding only. The TCN receptive field is 61 input rows. Because each row also includes trailing 32-event frequency summaries, its effective reach for raw event identity extends up to 92 events. Normalization acts over
channels at each individual event; it never combines future timesteps. Both models
end in dropout and a linear 14-class prediction head.

The width search compares 32 and 64 hidden units. Other settings stay fixed:
AdamW, learning rate 0.003, weight decay 0.0001, dropout 0.1, batch size 32, gradient
norm clipping at 1.0, seed 2210, maximum 10 epochs and patience 2. The checkpoint
with lowest local validation Log Loss is retained. Right padding has target -100
and contributes no loss. Validation uses exactly one fixed cutoff per held-out
system. Thus long systems do not receive extra weight in the model-selection
metric, although training gives equal weight to each observed next-event pair.

The event-only GRU uses one-hot event identity as its only input. It shares the
32-unit GRU optimization settings. Comparing it with the full 32-unit GRU tests
the joint contribution of structured measurements, context and engineered
features. Its input dimension and parameter count differ, so this does not isolate
one individual feature group or hold parameter count fixed. Each variant independently
selects its best validation epoch under the same early-stopping rule.

`python -m src.deep --check` perturbs future inputs and verifies that earlier
outputs remain unchanged for both architectures. This directly checks causal
information flow. `load_checkpoint`, `predict_prob` and `refit` support final
training with a frozen architecture and epoch count, without using test labels.
