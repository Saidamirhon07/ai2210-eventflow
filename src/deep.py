"""From-scratch sequence models with grouped, fixed-prefix validation.

No test data are loaded here. Padding contributes neither to training loss nor
validation. All recurrent and convolutional operations are causal.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import time
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def seed_everything(seed: int = 2210, threads: int = 3):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


class CausalBlock(nn.Module):
    def __init__(self, width, dilation, dropout):
        super().__init__()
        self.pad = 2 * dilation
        self.conv1 = nn.Conv1d(width, width, 3, dilation=dilation)
        self.conv2 = nn.Conv1d(width, width, 3, dilation=dilation)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: batch, time, channels. LayerNorm is across channels only.
        z = self.conv1(F.pad(x.transpose(1, 2), (self.pad, 0))).transpose(1, 2)
        z = self.dropout(F.gelu(self.norm1(z)))
        z = self.conv2(F.pad(z.transpose(1, 2), (self.pad, 0))).transpose(1, 2)
        return F.gelu(x + self.dropout(self.norm2(z)))


class SequenceModel(nn.Module):
    def __init__(self, input_size, classes, architecture="gru", hidden=32, dropout=0.1):
        super().__init__()
        self.architecture = architecture
        self.project = nn.Sequential(nn.Linear(input_size, hidden), nn.LayerNorm(hidden), nn.GELU())
        if architecture == "gru":
            self.temporal = nn.GRU(hidden, hidden, num_layers=1, batch_first=True)
        elif architecture == "tcn":
            self.temporal = nn.Sequential(*[CausalBlock(hidden, d, dropout) for d in (1, 2, 4, 8)])
        else:
            raise ValueError(architecture)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, classes))

    def forward(self, x):
        z = self.project(x)
        if self.architecture == "gru":
            z, _ = self.temporal(z)
        else:
            z = self.temporal(z)
        return self.head(z)


def _inputs(bundle, event_only=False):
    if event_only:
        eye = np.eye(len(bundle["classes"]), dtype=np.float32)
        return [eye[np.asarray(y, dtype=np.int64)] for y in bundle["events"]]
    return bundle["X"]


def _batch(xs, events, indices, feature_columns=None):
    lengths = [len(events[int(i)]) - 1 for i in indices]
    dims = xs[int(indices[0])].shape[1] if feature_columns is None else len(feature_columns)
    x = np.zeros((len(indices), max(lengths), dims), dtype=np.float32)
    y = np.full((len(indices), max(lengths)), -100, dtype=np.int64)
    for j, i in enumerate(indices):
        values = xs[int(i)][:-1]
        if feature_columns is not None:
            values = values[:, feature_columns]
        x[j, :lengths[j]] = values
        y[j, :lengths[j]] = events[int(i)][1:]
    return torch.from_numpy(x), torch.from_numpy(y)


@torch.inference_mode()
def predict_prob(model, X_list, prefix_lengths=None, feature_columns=None, batch_size=64):
    """Return one distribution after each supplied prefix, preserving input order."""
    model.eval()
    if prefix_lengths is None:
        prefix_lengths = [len(x) for x in X_list]
    probs = []
    for start in range(0, len(X_list), batch_size):
        seqs = X_list[start:start + batch_size]
        lens = np.asarray(prefix_lengths[start:start + batch_size], dtype=np.int64)
        if np.any(lens < 1) or any(n > len(s) for n, s in zip(lens, seqs)):
            raise ValueError("Invalid prefix length")
        dim = seqs[0].shape[1] if feature_columns is None else len(feature_columns)
        x = np.zeros((len(seqs), int(lens.max()), dim), dtype=np.float32)
        for j, (seq, n) in enumerate(zip(seqs, lens)):
            x[j, :n] = seq[:n] if feature_columns is None else seq[:n, feature_columns]
        logits = model(torch.from_numpy(x))[torch.arange(len(seqs)), torch.from_numpy(lens - 1)]
        probs.append(torch.softmax(logits, dim=-1).numpy())
    return np.concatenate(probs)


def logloss(y, p):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1)).mean())


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = SequenceModel(**checkpoint["model_args"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def train_config(bundle, config, outdir, threads=3):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    config = dict(config)
    name = config["name"]
    seed = int(config.get("seed", 2210))
    seed_everything(seed, threads)
    event_only = config.get("event_only", False)
    xs = _inputs(bundle, event_only)
    events = bundle["events"]
    tr = np.asarray(bundle["train_idx"], dtype=np.int64)
    va = np.asarray(bundle["val_idx"], dtype=np.int64)
    cutoffs = [int(bundle["cutoffs"][str(int(i))]) for i in va]
    val_x = [xs[int(i)] for i in va]
    val_y = np.array([events[int(i)][n] for i, n in zip(va, cutoffs)], dtype=np.int64)
    cols = config.get("feature_columns")
    dims = xs[0].shape[1] if cols is None else len(cols)
    model_args = dict(input_size=dims, classes=len(bundle["classes"]),
                      architecture=config["architecture"], hidden=config["hidden"],
                      dropout=config.get("dropout", 0.1))
    model = SequenceModel(**model_args)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.get("lr", 0.003),
                                  weight_decay=config.get("weight_decay", 0.0001))
    best = float("inf")
    best_epoch = 0
    best_state = None
    bad = 0
    logs = []
    rng = np.random.default_rng(seed)
    started = time.perf_counter()
    for epoch in range(1, config.get("max_epochs", 10) + 1):
        tic = time.perf_counter()
        model.train()
        order = rng.permutation(tr)
        total = 0.0
        count = 0
        for start in range(0, len(order), config.get("batch_size", 32)):
            x, y = _batch(xs, events, order[start:start + config.get("batch_size", 32)], cols)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, len(bundle["classes"])), y.reshape(-1), ignore_index=-100)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            n = int((y != -100).sum())
            total += float(loss.detach()) * n
            count += n
        p = predict_prob(model, val_x, cutoffs, cols)
        score = logloss(val_y, p)
        row = dict(name=name, epoch=epoch, train_log_loss=total/count,
                   val_log_loss=score, epoch_seconds=time.perf_counter()-tic)
        logs.append(row)
        print(json.dumps(row), flush=True)
        # Model selection uses only grouped local validation, one cutoff/system.
        if score < best - 1e-6:
            best, best_epoch = score, epoch
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
        with (outdir / f"{name}_epochs.json").open("w") as f:
            json.dump(logs, f, indent=2)
        if bad >= config.get("patience", 2):
            break
    model.load_state_dict(best_state)
    p = predict_prob(model, val_x, cutoffs, cols)
    checkpoint = dict(state_dict=best_state, model_args=model_args, config=config,
                      feature_columns=cols, event_only=event_only, best_epoch=best_epoch,
                      classes=bundle["classes"])
    torch.save(checkpoint, outdir / f"{name}.pt")
    np.savez_compressed(outdir / f"{name}_validation.npz", probabilities=p,
                        targets=val_y, sequence_indices=va, cutoffs=np.asarray(cutoffs))
    result = dict(name=name, architecture=config["architecture"], event_only=event_only,
                  val_log_loss=best, val_accuracy=float((p.argmax(1)==val_y).mean()),
                  best_epoch=best_epoch, epochs_ran=len(logs),
                  parameters=sum(v.numel() for v in model.parameters()),
                  train_seconds=time.perf_counter()-started, config=config,
                  checkpoint=str(outdir / f"{name}.pt"))
    with (outdir / f"{name}_result.json").open("w") as f:
        json.dump(result, f, indent=2)
    return result


def refit(config, X_list, events_list, epochs, output_path, classes=None, threads=3):
    """Fit a frozen configuration for a frozen epoch count, without validation/test."""
    seed_everything(config.get("seed", 2210), threads)
    if classes is None:
        classes = list(range(int(max(max(y) for y in events_list)) + 1))
    if config.get("event_only", False):
        eye = np.eye(len(classes), dtype=np.float32)
        X_list = [eye[y] for y in events_list]
    cols = config.get("feature_columns")
    dims = X_list[0].shape[1] if cols is None else len(cols)
    args = dict(input_size=dims, classes=len(classes), architecture=config["architecture"],
                hidden=config["hidden"], dropout=config.get("dropout", 0.1))
    model = SequenceModel(**args)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.get("lr", 0.003),
                                  weight_decay=config.get("weight_decay", 0.0001))
    rng = np.random.default_rng(config.get("seed", 2210))
    logs = []
    for epoch in range(1, epochs + 1):
        tic = time.perf_counter(); model.train(); total = 0.; count = 0
        order = rng.permutation(len(events_list))
        for start in range(0, len(order), config.get("batch_size", 32)):
            x, y = _batch(X_list, events_list, order[start:start+config.get("batch_size", 32)], cols)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            loss = F.cross_entropy(pred.reshape(-1, len(classes)), y.reshape(-1), ignore_index=-100)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            n = int((y != -100).sum()); total += float(loss.detach()) * n; count += n
        row = dict(epoch=epoch, train_log_loss=total/count, seconds=time.perf_counter()-tic)
        logs.append(row); print(json.dumps(row), flush=True)
    output_path = Path(output_path); output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=model.state_dict(), model_args=args, config=config,
                    feature_columns=cols, event_only=config.get("event_only", False),
                    best_epoch=epochs, classes=classes), output_path)
    output_path.with_suffix(".epochs.json").write_text(json.dumps(logs, indent=2))
    return model


def configs():
    return [dict(name=f"{arch}_h{h}", architecture=arch, hidden=h, seed=2210,
                 lr=0.003, weight_decay=0.0001, dropout=0.1, batch_size=32,
                 max_epochs=10, patience=2, event_only=False)
            for arch in ("gru", "tcn") for h in (32, 64)]


def run_experiments(bundle_path, outdir="results/deep", threads=3, names=None, reuse=False):
    bundle = joblib.load(bundle_path)
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    results = []
    for cfg in configs():
        if names and cfg["name"] not in names:
            continue
        result_file = outdir / f"{cfg['name']}_result.json"
        if reuse and result_file.exists():
            result = json.loads(result_file.read_text())
            if result["config"] != cfg:
                raise ValueError("Cached model configuration differs; rerun without --reuse")
        else:
            result = train_config(bundle, cfg, outdir, threads)
        results.append(result)
    if not names or "gru_event_only" in names:
        # Match h32 GRU optimization exactly to isolate structured-input removal.
        cfg = configs()[0].copy(); cfg.update(name="gru_event_only", event_only=True)
        result_file = outdir / "gru_event_only_result.json"
        if reuse and result_file.exists():
            result = json.loads(result_file.read_text())
            if result["config"] != cfg:
                raise ValueError("Cached model configuration differs; rerun without --reuse")
        else:
            result = train_config(bundle, cfg, outdir, threads)
        results.append(result)
    all_results = [json.loads(p.read_text()) for p in sorted(outdir.glob("*_result.json"))]
    (outdir / "results.json").write_text(json.dumps(all_results, indent=2))
    if all_results:
        with (outdir / "results.csv").open("w", newline="") as f:
            fields = ["name", "architecture", "event_only", "val_log_loss", "val_accuracy",
                      "best_epoch", "epochs_ran", "parameters", "train_seconds"]
            writer=csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader(); writer.writerows(all_results)
    return all_results


def check_causality():
    seed_everything(2210, 1)
    for arch in ("gru", "tcn"):
        m = SequenceModel(8, 14, arch, hidden=16).eval()
        x = torch.randn(2, 50, 8)
        y = x.clone(); y[:, 25:] = torch.randn_like(y[:, 25:]) * 10
        with torch.inference_mode():
            assert torch.allclose(m(x)[:, :25], m(y)[:, :25], atol=1e-6), arch
    print("Causality checks passed for GRU and TCN.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--bundle", default="data/prepared.joblib")
    parser.add_argument("--outdir", default="results/deep")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--names", nargs="*")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--reuse", action="store_true", help="Explicitly reuse matching existing run records; use only with unchanged prepared data")
    args=parser.parse_args()
    if args.check:
        check_causality()
    else:
        run_experiments(args.bundle, args.outdir, args.threads, args.names, args.reuse)
