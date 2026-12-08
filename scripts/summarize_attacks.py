#!/usr/bin/env python3
"""
Summarize AutoAttack / fixed-subset PGD results (Table 5 and Appendix B).

Reads <out-dir>/attack_results.csv (scripts/eval_autoattack.py) and, if present,
<out-dir>/pgd_results.csv (scripts/eval_pgd_fixed_subset.py). For AutoAttack the
robust accuracy of a checkpoint is the minimum over the raw and rescaled logits.
Prints, per model (paper names; NoPen runs trained with weight decay 0.1 are
NoPenWD), mean +- standard deviation over replicates (in %) of the clean test
accuracy (final epoch, full test set, from the run pickle) and of the robust
accuracies, plus the maximum over replicates for AutoAttack.

Usage:
    python scripts/summarize_attacks.py --out-dirs results/attacks/trades_cifar10 --lr-index 0
    python scripts/summarize_attacks.py --out-dirs results/attacks/cifar10 results/attacks/wd1_cifar10
"""
import argparse
import csv
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lpc.evaluation import final_value  # noqa: E402
from summarize_results import NAMES  # noqa: E402

NOPENWD_WEIGHT_DECAY = 0.1  # NoPenWD (Appendix B): the NoPen architecture with weight decay 0.1


def read_csv(path):
    if not Path(path).exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def run_info(run_dir, run_name):
    """Final-epoch test accuracy and training weight decay of a run (from its pickle)."""
    pkl = Path(run_dir) / f"{run_name}.pkl"
    if not pkl.exists():
        return float("nan"), float("nan")
    with open(pkl, "rb") as f:
        res = pickle.load(f)
    weight_decay = res.get("training_hypers", {}).get("weight_decay", float("nan"))
    return final_value(res.get("accuracy_test")), float(weight_decay)


def paper_name(model, weight_decays):
    """Model name used in the paper."""
    if model == "no_pen" and weight_decays and np.allclose(weight_decays, NOPENWD_WEIGHT_DECAY):
        return NAMES["no_penWD"]
    return NAMES.get(model, model)


def model_order(model):
    """Sort key: row order of the paper's tables, then other models by name."""
    order = list(NAMES)
    return (order.index(model) if model in order else len(order), model)


def fmt(v):
    v = np.asarray(v, dtype=float) * 100
    return f"{v.mean():6.2f} +- {v.std():5.2f}" if v.size else "--"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dirs", nargs="+", required=True)
    p.add_argument("--lr-index", default=None, help="Only runs with this learning-rate index.")
    args = p.parse_args()

    for out_dir in args.out_dirs:
        rows = [r for r in read_csv(Path(out_dir) / "attack_results.csv")
                if r["robust_acc"] not in ("", "nan")
                and (args.lr_index is None or r["lr_index"] == str(args.lr_index))]
        pgd = [r for r in read_csv(Path(out_dir) / "pgd_results.csv")
               if args.lr_index is None or r["lr_index"] == str(args.lr_index)]
        if not rows and not pgd:
            print(f"[{out_dir}] no results")
            continue

        # (model, eps) -> {(run_dir, run_name): {scaling: robust_acc}}
        aa = defaultdict(lambda: defaultdict(dict))
        runs = defaultdict(set)
        for r in rows:
            aa[(r["model"], float(r["eps_x255"]))][(r["run_dir"], r["run_name"])][r["scaling"]] = float(r["robust_acc"])
            runs[r["model"]].add((r["run_dir"], r["run_name"]))
        pg = defaultdict(list)
        for r in pgd:
            pg[(r["model"], float(r["eps_x255"]))].append(float(r["robust_acc"]))
            runs[r["model"]].add((r["run_dir"], r["run_name"]))
        eps_aa = sorted({e for _, e in aa})
        eps_pgd = sorted({e for _, e in pg})

        print(f"\n{out_dir}" + (f"  (lr index {args.lr_index})" if args.lr_index is not None else ""))
        header = f"  {'model':12s} {'n':>2s} {'clean':>16s}"
        header += "".join(f"{f'AA {e:g}/255':>18s}{'max':>7s}" for e in eps_aa)
        header += "".join(f"{f'PGD {e:g}/255':>18s}" for e in eps_pgd)
        print(header)
        for model in sorted(runs, key=model_order):
            info = [run_info(d, n) for d, n in sorted(runs[model])]
            clean = [acc for acc, _ in info if np.isfinite(acc)]
            name = paper_name(model, [wd for _, wd in info])
            line = f"  {name:12s} {len(runs[model]):2d} {fmt(clean):>16s}"
            for e in eps_aa:
                per_run = aa.get((model, e), {})
                incomplete = [k for k, v in per_run.items() if len(v) < 2]
                if incomplete:
                    print(f"  warning: {name} eps={e:g} has only one logit scaling for {len(incomplete)} run(s)")
                vals = [min(v.values()) for v in per_run.values()]
                mx = f"{100 * max(vals):6.2f}" if vals else "--"
                line += f"{fmt(vals):>18s}{mx:>7s}"
            for e in eps_pgd:
                line += f"{fmt(pg.get((model, e), [])):>18s}"
            print(line)


if __name__ == "__main__":
    main()
