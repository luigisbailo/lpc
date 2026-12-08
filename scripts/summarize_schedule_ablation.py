#!/usr/bin/env python3
"""
Summarize the gamma-schedule ablation (Table 9) submitted with
scripts/generate_schedule_ablation_jobs.py.

Reads <results-dir>/schedule_<dataset>_{factor_<f>,two_regime}/<k>/lpc_lin_pen_*.pkl
and reports mean +- standard deviation over replicates of the final-epoch test
accuracy, DeepFool score, class-separation ratio R (test), mean binarity peak
separation (test) and within-class variation NC1 (test). Incomplete runs are
listed and skipped.

Usage:
    python scripts/summarize_schedule_ablation.py --results-dir results [--csv out.csv]
"""
import argparse
import csv
import pickle
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lpc.evaluation import final_value  # noqa: E402

TOTAL_EPOCHS = 1000
DIR_RE = re.compile(r"^schedule_(?P<ds>cifar10|cifar100)_(?:factor_(?P<f>[0-9.]+)|(?P<two>two_regime))$")
METRICS = [  # (key, label, scale, decimals)
    ("acc_test", "Acc. (%)", 100, 2),
    ("deepfool", "DeepFool", 1, 3),
    ("dist_ratio_test", "R (test)", 1, 2),
    ("binarity_peaks_mean", "Peaks (test)", 1, 2),
    ("nc_within_var", "NC1 (test)", 1, 4),
]


def collect(results_dir):
    rows, incomplete = [], []
    for d in sorted(Path(results_dir).iterdir()):
        m = DIR_RE.match(d.name)
        if not m:
            continue
        schedule = "two-regime" if m["two"] else f"constant x{float(m['f']):g}"
        for pkl in sorted(d.glob("*/lpc_lin_pen_*.pkl")):
            with open(pkl, "rb") as f:
                r = pickle.load(f)
            n_ep = int(np.asarray(r.get("epochs", [-1])).ravel()[-1])
            if n_ep < TOTAL_EPOCHS or not (pkl.parent / f"training_completed_{pkl.stem}.flag").exists():
                incomplete.append(f"{d.name}/{pkl.parent.name}/{pkl.stem} (epochs={n_ep})")
                continue
            dm = r.get("distance_margins_test") or {}
            bt = r.get("binarity_test") or {}
            ct = r.get("collapse_test") or {}
            rows.append(dict(
                dataset=m["ds"], schedule=schedule, factor=float(m["f"]) if m["f"] else 0.0,
                replicate=pkl.parent.name,
                acc_test=final_value(r.get("accuracy_test")),
                deepfool=final_value(r.get("deepfool_score")),
                dist_ratio_test=final_value(dm.get("average_distance_ratio")),
                binarity_peaks_mean=final_value(bt.get("peaks_distance_mean")),
                nc_within_var=final_value(ct.get("within_class_variation")),
            ))
    return rows, incomplete


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", required=True)
    p.add_argument("--csv", default=None, help="Optional per-run CSV output.")
    args = p.parse_args()

    rows, incomplete = collect(args.results_dir)
    for i in incomplete:
        print(f"[incomplete] {i}")
    if not rows:
        raise SystemExit("no completed runs found")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    groups = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["factor"], r["schedule"])].append(r)
    for ds in ("cifar10", "cifar100"):
        keys = sorted(k for k in groups if k[0] == ds)
        if not keys:
            continue
        print(f"\n{ds.upper()}  (mean +- std over replicates)")
        print(f"{'schedule':16s} {'n':>2s} " + " ".join(f"{lab:>18s}" for _, lab, _, _ in METRICS))
        for key in keys:
            rs = groups[key]
            cells = []
            for name, _, scale, nd in METRICS:
                v = np.array([r[name] for r in rs], dtype=float)
                v = v[np.isfinite(v)] * scale
                cells.append(f"{v.mean():.{nd}f} +- {v.std():.{nd}f}" if v.size else "--")
            print(f"{key[2]:16s} {len(rs):2d} " + " ".join(f"{c:>18s}" for c in cells))


if __name__ == "__main__":
    main()
