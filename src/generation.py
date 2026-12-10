"""Held-out stochastic event-only rollouts and reproducible sequence diagnostics.

Only the local training/validation data in prepared.joblib are used. This module
never reads the common test set or its labels.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Sequence

import numpy as np


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence with natural logarithms, not its square root."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.shape != q.shape or np.any(p < 0) or np.any(q < 0):
        raise ValueError("Distributions must have matching shapes and nonnegative mass")
    if p.sum() <= 0 or q.sum() <= 0:
        raise ValueError("Both distributions must contain positive mass")
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2
    posp, posq = p > 0, q > 0
    return float((np.sum(p[posp] * np.log(p[posp] / m[posp])) +
                  np.sum(q[posq] * np.log(q[posq] / m[posq]))) / 2)


def ngram_counts(sequences: np.ndarray, n_classes: int, n: int) -> np.ndarray:
    """Count n-grams separately within each sequence; never cross a boundary."""
    x = np.asarray(sequences, dtype=np.int64)
    if x.ndim != 2 or x.shape[1] < n:
        raise ValueError("Expected equally long sequences containing at least n events")
    if np.any(x < 0) or np.any(x >= n_classes):
        raise ValueError("Event IDs must be within the class vocabulary")
    codes = np.zeros((len(x), x.shape[1] - n + 1), dtype=np.int64)
    for offset in range(n):
        codes = codes * n_classes + x[:, offset:offset + codes.shape[1]]
    return np.bincount(codes.ravel(), minlength=n_classes ** n)


def sequence_diagnostics(reference: np.ndarray, generated: np.ndarray,
                         n_classes: int) -> dict[str, float]:
    """Compare marginal frequencies, local order and within-sample diversity."""
    values = {}
    for n, name in [(1, "event"), (2, "bigram"), (3, "trigram")]:
        real_count = ngram_counts(reference, n_classes, n)
        gen_count = ngram_counts(generated, n_classes, n)
        values[f"js_{name}"] = js_divergence(real_count, gen_count)
        if n > 1:
            values[f"distinct_{name}_ratio"] = float(np.count_nonzero(gen_count) / gen_count.sum())
    values["duplicate_sequence_rate"] = float(1 - len(np.unique(generated, axis=0)) / len(generated))
    marginal = ngram_counts(generated, n_classes, 1).astype(float)
    marginal /= marginal.sum()
    positive = marginal > 0
    values["event_entropy_nats"] = float(-np.sum(marginal[positive] * np.log(marginal[positive])))
    return values


def sample_training_windows(bundle: dict, length: int = 20, n_windows: int = 5000,
                            seed: int = 3210) -> np.ndarray:
    """Uniformly sample a system, then uniformly sample a legal window in it."""
    rng = np.random.default_rng(seed)
    train_idx = np.asarray(bundle["train_idx"], dtype=int)
    eligible = train_idx[[len(bundle["events"][i]) >= length for i in train_idx]]
    if len(eligible) == 0:
        raise ValueError("No training sequence supports the requested window length")
    selected = rng.choice(eligible, size=n_windows, replace=True)
    windows = []
    for i in selected:
        events = np.asarray(bundle["events"][i], dtype=np.int64)
        start = int(rng.integers(len(events) - length + 1))
        windows.append(events[start:start + length])
    return np.stack(windows)


def nearest_training_similarity(sequences: np.ndarray, training_windows: np.ndarray) -> np.ndarray:
    """Maximum same-position event fraction against the fixed sampled window bank.

    This is a limited memorization diagnostic, not a search over all training
    substrings and not evidence that memorization is absent.
    """
    if sequences.shape[1] != training_windows.shape[1]:
        raise ValueError("Nearest-neighbour windows must have the same length")
    best = np.zeros(len(sequences), dtype=np.float64)
    for start in range(0, len(sequences), 32):
        block = sequences[start:start + 32]
        matches = (block[:, None, :] == training_windows[None, :, :]).mean(axis=2)
        best[start:start + len(block)] = matches.max(axis=1)
    return best


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def run_generation(bundle: dict, checkpoint_path: str | Path, output_dir: str | Path,
                   n_prefixes: int = 100, n_rollouts: int = 5, rollout_length: int = 20,
                   seed: int = 2210) -> dict:
    """Sample event-only continuations and save diagnostics and concrete examples."""
    from .deep import load_checkpoint, predict_prob, seed_everything

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(seed, threads=3)
    model, checkpoint = load_checkpoint(checkpoint_path)
    classes = list(bundle["classes"])
    n_classes = len(classes)
    if not checkpoint.get("event_only", False):
        raise ValueError("Generation requires an event-only model, without future sensor inputs")
    if list(checkpoint.get("classes", [])) != classes:
        raise ValueError("Generator class ordering does not match the prepared data")
    if checkpoint.get("model_args", {}).get("input_size") != n_classes:
        raise ValueError("Event-only generator must consume exactly one one-hot column per class")
    model.eval()
    val_indices = sorted(map(int, bundle["val_idx"]))
    indices = []
    cutoffs = []
    for i in val_indices:
        cutoff = int(bundle["cutoffs"][str(i)])
        if len(bundle["events"][i]) >= cutoff + rollout_length:
            indices.append(i)
            cutoffs.append(cutoff)
        if len(indices) == n_prefixes:
            break
    if len(indices) < n_prefixes:
        raise ValueError(f"Need {n_prefixes} eligible held-out prefixes, found {len(indices)}")

    real = np.stack([np.asarray(bundle["events"][i], dtype=np.int64)[c:c + rollout_length]
                     for i, c in zip(indices, cutoffs)])
    histories = [np.asarray(bundle["events"][i][:c], dtype=np.int64).copy()
                 for i, c in zip(indices, cutoffs) for _ in range(n_rollouts)]
    generated = np.empty((n_prefixes * n_rollouts, rollout_length), dtype=np.int64)
    eye = np.eye(n_classes, dtype=np.float32)
    rng = np.random.default_rng(seed)
    # Predict from sampled histories only. No real future event or sensor enters.
    for step in range(rollout_length):
        onehot_histories = [eye[h] for h in histories]
        probability = np.asarray(predict_prob(
            model, onehot_histories, [len(h) for h in histories],
            feature_columns=None, batch_size=64), dtype=np.float64)
        if probability.shape != (len(histories), n_classes):
            raise ValueError(f"Unexpected model probability shape: {probability.shape}")
        if not np.isfinite(probability).all() or np.any(probability < 0):
            raise ValueError("Generator returned invalid probabilities")
        probability /= probability.sum(axis=1, keepdims=True)
        cdf = probability.cumsum(axis=1)
        cdf[:, -1] = 1.0
        sampled = (rng.random(len(histories))[:, None] > cdf).sum(axis=1)
        generated[:, step] = sampled
        histories = [np.append(h, e) for h, e in zip(histories, sampled)]
        print(f"generation step {step + 1}/{rollout_length}", flush=True)
    generated = generated.reshape(n_prefixes, n_rollouts, rollout_length)

    training_bank = sample_training_windows(bundle, rollout_length, seed=seed + 1000)
    real_nearest = nearest_training_similarity(real, training_bank)
    real_diag = sequence_diagnostics(real, real, n_classes)
    real_diag["nearest_train_positional_similarity_mean"] = float(real_nearest.mean())
    real_diag["exact_sampled_training_match_rate"] = float(np.mean(real_nearest == 1.0))

    matched = []
    nearest_gen = np.empty((n_prefixes, n_rollouts), dtype=float)
    for r in range(n_rollouts):
        sample = generated[:, r, :]
        diag = sequence_diagnostics(real, sample, n_classes)
        nearest_gen[:, r] = nearest_training_similarity(sample, training_bank)
        diag["nearest_train_positional_similarity_mean"] = float(nearest_gen[:, r].mean())
        diag["exact_sampled_training_match_rate"] = float(np.mean(nearest_gen[:, r] == 1.0))
        matched.append(diag)
    matched_summary = {key: {
        "mean": float(np.mean([d[key] for d in matched])),
        "std": float(np.std([d[key] for d in matched], ddof=1)) if n_rollouts > 1 else 0.0,
        "real_reference": real_diag[key],
    } for key in matched[0]}
    pooled = sequence_diagnostics(real, generated.reshape(-1, rollout_length), n_classes)
    pooled["nearest_train_positional_similarity_mean"] = float(nearest_gen.mean())
    pooled["exact_sampled_training_match_rate"] = float(np.mean(nearest_gen == 1.0))

    within_prefix_duplicates = [1 - len(np.unique(generated[i], axis=0)) / n_rollouts
                                for i in range(n_prefixes)]
    # Equal-count control: scrambling order preserves each sequence's event counts.
    shuffler = np.random.default_rng(seed + 2000)
    shuffled_sets = [np.stack([shuffler.permutation(seq) for seq in real])
                     for _ in range(n_rollouts)]
    shuffled_diags = [sequence_diagnostics(real, arr, n_classes) for arr in shuffled_sets]
    shuffled_summary = {key: {
        "mean": float(np.mean([d[key] for d in shuffled_diags])),
        "std": float(np.std([d[key] for d in shuffled_diags], ddof=1)) if n_rollouts > 1 else 0.0,
    } for key in shuffled_diags[0]}

    metrics = {
        "procedure": {
            "n_prefixes": n_prefixes, "rollouts_per_prefix": n_rollouts,
            "rollout_length": rollout_length, "total_generated_continuations": n_prefixes * n_rollouts,
            "total_generated_events": n_prefixes * n_rollouts * rollout_length,
            "temperature": 1.0, "sampling": "Full categorical distribution; no top-k, top-p or greedy decoding",
            "torch_threads": 3, "torch_deterministic_algorithms": True,
            "seed": seed, "checkpoint_path": str(checkpoint_path),
            "prefix_selection": "First sorted local-validation sequence indices with at least 20 future events",
            "prefix_lengths": cutoffs,
            "train_window_bank_size": len(training_bank),
            "train_window_sampling": "Seed + 1000; system uniform, then legal start position uniform, with replacement",
            "ngram_boundary_rule": "All n-grams stay inside each 20-event continuation",
            "js_units": "Natural-log divergence in [0, ln(2)], not Jensen-Shannon distance",
        },
        "matched_size": matched_summary,
        "matched_size_runs": matched,
        "pooled_unequal_size": pooled,
        "real_reference": real_diag,
        "within_prefix_duplicate_rate_mean": float(np.mean(within_prefix_duplicates)),
        "shuffled_real_order_control": shuffled_summary,
        "limitations": [
            "Matched-size means and sample SD use five correlated draws conditioned on the same 100 real prefixes; SD is not a confidence interval.",
            "Pooled results compare 500 generated sequences with 100 real sequences; pooled distinct-n-gram ratios are not a fair sample-size-controlled comparison.",
            "The generator models event identity only and cannot assess future sensor realism or inter-arrival-time realism.",
            "Local n-gram agreement does not establish long-range realism.",
            "Nearest-neighbour similarity searches a sampled bank of 5,000 training windows only; low match rates do not prove absence of memorization.",
            "A deterministic first-100-prefix subset is reproducible but may not represent all held-out systems.",
        ],
    }
    examples = []
    for k, (i, c) in enumerate(zip(indices[:5], cutoffs[:5])):
        examples.append({
            "sequence_id": str(bundle["ids"][i]), "prefix_length": c,
            "observed_last_10": [classes[e] for e in bundle["events"][i][max(0, c-10):c]],
            "real_continuation": [classes[e] for e in real[k]],
            "sampled_continuations": [[classes[e] for e in generated[k, r]] for r in range(n_rollouts)],
        })
    (out / "metrics.json").write_text(json.dumps(_json_safe(metrics), indent=2) + "\n")
    (out / "examples.json").write_text(json.dumps(_json_safe(examples), indent=2) + "\n")
    np.savez_compressed(out / "rollouts.npz", real=real, generated=generated,
                        sequence_indices=np.asarray(indices), cutoffs=np.asarray(cutoffs),
                        nearest_train_real=real_nearest, nearest_train_generated=nearest_gen,
                        sampled_training_windows=training_bank,
                        classes=np.asarray(classes, dtype=str))
    with (out / "diagnostics.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["metric", "real_reference", "generated_mean",
                                              "generated_sample_sd", "pooled_generated",
                                              "shuffled_real_mean"])
        writer.writeheader()
        for metric, record in matched_summary.items():
            writer.writerow({"metric": metric, "real_reference": record["real_reference"],
                             "generated_mean": record["mean"], "generated_sample_sd": record["std"],
                             "pooled_generated": pooled[metric],
                             "shuffled_real_mean": shuffled_summary.get(metric, {}).get("mean", "")})
    print(json.dumps(_json_safe({"matched_size": matched_summary,
                                "within_prefix_duplicate_rate_mean": metrics["within_prefix_duplicate_rate_mean"]}), indent=2), flush=True)
    return metrics


def check_diagnostics() -> None:
    """Meaningful checks for boundaries, order sensitivity and JS conventions."""
    assert abs(js_divergence(np.array([1, 0]), np.array([0, 1])) - np.log(2)) < 1e-12
    assert js_divergence(np.array([1, 2]), np.array([1, 2])) == 0
    seq = np.array([[0, 0, 1], [1, 1, 0]])
    # Bigram counts 00,01,10,11 are each 1; joining rows would add a false 11.
    assert np.array_equal(ngram_counts(seq, 2, 2), [1, 1, 1, 1])
    a = np.array([[0, 0, 0, 1, 1, 1]])
    b = np.array([[0, 1, 0, 1, 0, 1]])
    diag = sequence_diagnostics(a, b, 2)
    assert diag["js_event"] == 0 and diag["js_bigram"] > 0 and diag["js_trigram"] > 0
    nn = nearest_training_similarity(np.array([[0, 1, 1], [1, 0, 0]]), np.array([[0, 1, 1]]))
    assert np.array_equal(nn, [1, 0])
    assert sequence_diagnostics(a, np.vstack([a, a]), 2)["duplicate_sequence_rate"] == 0.5
    print("Sequence diagnostic checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", default="data/prepared.joblib")
    parser.add_argument("--checkpoint", default="results/deep/gru_event_only.pt")
    parser.add_argument("--output", default="results/generation")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check_diagnostics()
    else:
        import joblib
        run_generation(joblib.load(args.prepared), args.checkpoint, args.output)
