#!/usr/bin/env python3
"""
Calibration analysis of the cached logits (Table 6), following the
temperature-scaling procedure of Guo et al. (2017).

No validation split exists (models are trained on the full training set), so for
every model the test set is split into two stratified halves: the temperature T*
minimizing the negative log-likelihood is fitted on one half, and the expected
calibration error (ECE) of the raw softmax outputs (15 equal-width bins, no
temperature applied) is computed on the other half. Both are averaged over 5
random splits.

Writes <logits-dir>/calibration_per_model.csv and prints, per dataset and model,
mean +- standard deviation over replicates of the raw ECE and of T*.

Usage:
    python scripts/calibration.py --logits-dir results/calibration
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

N_SPLITS = 5
N_BINS = 15


def ece(conf, correct, n_bins=N_BINS):
    """Expected calibration error with ``n_bins`` equal-width confidence bins."""
    edges = np.linspace(0, 1, n_bins + 1)
    edges[0] = -1e-9
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        if m.sum():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def fit_T(logits, y):
    """Temperature minimizing the NLL (LBFGS on log T)."""
    lg = torch.tensor(logits)
    yy = torch.tensor(y, dtype=torch.long)
    logT = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(lg / logT.exp(), yy)
        loss.backward()
        return loss
    opt.step(closure)
    return float(logT.exp().detach())


def raw_ece(logits, y):
    """ECE of the raw softmax outputs (no temperature applied)."""
    p = torch.softmax(torch.tensor(logits), 1).numpy()
    return ece(p.max(1), (p.argmax(1) == y).astype(float))


def stratified_halves(y, rng):
    a, b = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        a.append(idx[: len(idx) // 2])
        b.append(idx[len(idx) // 2:])
    return np.concatenate(a), np.concatenate(b)


def analyze(path):
    d = np.load(path)
    logits, y = d["logits"].astype(np.float64), d["y"].astype(np.int64)
    per_split = []
    for split in range(N_SPLITS):
        rng = np.random.default_rng(split)
        ia, ib = stratified_halves(y, rng)
        T = fit_T(logits[ia], y[ia])
        per_split.append(dict(T=T, ece_raw=raw_ece(logits[ib], y[ib])))
    agg = {k: float(np.mean([s[k] for s in per_split])) for k in per_split[0]}
    return dict(dataset=str(d["dataset"]), variant=str(d["variant"]), rep=str(d["replicate"]),
                run=str(d["run"]), n=len(y), K=int(logits.shape[1]),
                max_abs_logit=float(d["max_abs_logit"]), **agg)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--logits-dir", default="results/calibration")
    args = p.parse_args()

    files = sorted(Path(args.logits_dir).glob("*.npz"))
    if not files:
        raise SystemExit(f"no .npz files in {args.logits_dir}")
    rows = [analyze(f) for f in files]
    out = Path(args.logits_dir) / "calibration_per_model.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} models)")
    print_summary(rows)


def print_summary(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["variant"])].append(r)
    for ds in sorted({r["dataset"] for r in rows}):
        print(f"\n{ds}: raw ECE (15 equal-width bins) and fitted temperature T*, mean +- std over replicates")
        for (d, variant), rs in sorted(groups.items()):
            if d != ds:
                continue
            e = np.array([float(r["ece_raw"]) for r in rs])
            t = np.array([float(r["T"]) for r in rs])
            print(f"  {variant:20s} n={len(rs)}  ECE {e.mean():.3f} +- {e.std():.3f}   T* {t.mean():.2f} +- {t.std():.2f}")


if __name__ == "__main__":
    main()
