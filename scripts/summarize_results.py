#!/usr/bin/env python3
r"""
Print the per-model metrics of Tables 2, 3, 4 and of the final-epoch
neural-collapse table (Appendix C.1) from the files written by
scripts/find_best_results.py (best learning rate per replicate).

All values are mean +- standard deviation over replicates of the final-epoch
metric (Min P. in Table 2 is the minimum over replicates). Accuracies are in %.
PGD columns are present once scripts/eval_pgd.py has been run before
find_best_results.py.

Usage:
    python scripts/summarize_results.py --best-results results/cifar10/best_results.pkl \
        --nopenwd-best-results results/wd1_cifar10/best_results.pkl
    python scripts/summarize_results.py --best-results results/imagenet/best_results.pkl
"""
import argparse
import pickle

import numpy as np

NAMES = {
    "lpc_lin_pen": "LPC", "wide_lpc_lin_pen": "LPC-Wide", "narrow_lpc_lin_pen": "LPC-Narrow",
    "scl_lpc_lin_pen": "LPC-SCL", "lpc_no_pen": "LPC-NoPen", "lin_pen": "LinPen",
    "nonlin_pen": "NonlinPen", "scl_no_pen": "SCL", "arcface_no_pen": "ArcFace",
    "squentropy_no_pen": "Squentropy", "no_pen": "NoPen", "no_penWD": "NoPenWD",
}
TABLE2_MODELS = ["lpc_lin_pen", "wide_lpc_lin_pen", "narrow_lpc_lin_pen", "lin_pen"]


def last_row(x):
    """Final-epoch values, one per replicate: last row of an (epochs, replicates)
    array, or the array itself for metrics stored once per run."""
    a = np.asarray(x, dtype=float)
    return a[-1] if a.ndim == 2 else a


def eps_value(key):
    """Numeric budget of a 'pgd_epsilon_score/eps=4/255' key (for sorting)."""
    num, _, den = key.split("=")[1].partition("/")
    return float(num) / float(den or 1)


def sub(key, subkey):
    return lambda r: r[key][subkey]


def report(title, results, models, columns):
    """columns: list of (label, extractor, scale, fmt, reducer); fmt is the number
    of decimals or a format spec such as ".2e"."""
    print(f"\n{title}")
    print(f"  {'model':12s}" + "".join(f"{lab:>24s}" for lab, *_ in columns))
    for m in models:
        if m not in results:
            continue
        cells = []
        for _, extract, scale, fmt, reducer in columns:
            spec = fmt if isinstance(fmt, str) else f".{fmt}f"
            try:
                v = last_row(extract(results[m])) * scale
                v = v[np.isfinite(v)]
                if reducer == "min":
                    cells.append(f"{v.min():{spec}}")
                else:
                    cells.append(f"{v.mean():{spec}} +- {v.std():{spec}}")
            except (KeyError, TypeError, ValueError):
                cells.append("n/a")
        print(f"  {NAMES.get(m, m):12s}" + "".join(f"{c:>24s}" for c in cells))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--best-results", required=True)
    p.add_argument("--nopenwd-best-results", default=None,
                   help="best_results.pkl of the weight-decay-0.1 NoPen runs (NoPenWD).")
    args = p.parse_args()

    with open(args.best_results, "rb") as f:
        results = pickle.load(f)
    if args.nopenwd_best_results:
        with open(args.nopenwd_best_results, "rb") as f:
            results["no_penWD"] = pickle.load(f)["no_pen"]
    models = [m for m in NAMES if m in results]

    pgd_keys = sorted({k for r in results.values() for k in r if k.startswith("pgd_epsilon_score/")},
                      key=eps_value)
    t4 = [("DeepFool", lambda r: r["deepfool_score"], 1, 3, None)]
    t4 += [(f"PGD {k.split('=')[1]}", (lambda r, k=k: r[k]), 1, 3, None) for k in pgd_keys]
    t4 += [("Accuracy (%)", lambda r: r["accuracy_test"], 100, 2, None),
           ("Gen. gap (%)", lambda r: last_row(r["accuracy_train"]) - last_row(r["accuracy_test"]), 100, 2, None)]
    report("Table 4: DeepFool score, PGD robust accuracy, test accuracy (gen. gap: ImageNet)",
           results, models, t4)

    report("Table 3: latent point collapse and output sensitivity", results, models, [
        ("Sigma_W", sub("collapse_train", "sigma_w"), 1, ".2e", None),
        ("Norm mean", lambda r: r["norm_mean_train"], 1, 4, None),
        ("R (train)", sub("distance_margins_train", "average_distance_ratio"), 1, 2, None),
        ("Avg. grad norm", sub("lipschitz_estimation_train", "average_gradient_norm"), 1, 4, None),
        ("H (test)", lambda r: r["entropy_test"], 1, 3, None),
    ])

    report("Table 2: binary encoding (train)", results, [m for m in TABLE2_MODELS if m in results], [
        ("Score", sub("binarity_train", "score_mean"), 1, 3, None),
        ("Peaks", sub("binarity_train", "peaks_distance_mean"), 1, 2, None),
        ("Min P.", sub("binarity_train", "peaks_distance_min"), 1, 2, "min"),
        ("CoV", lambda r: r["coeff_var_norm_train"], 1, 3, None),
    ])

    report("Appendix C.1: final-epoch neural-collapse metrics (train)", results, models, [
        ("NC1", sub("collapse_train", "within_class_variation_weighted"), 1, ".2e", None),
        ("Equinorm", sub("collapse_train", "equinorm"), 1, 4, None),
        ("Equiangular", sub("collapse_train", "equiangular"), 1, 4, None),
        ("Max angle", sub("collapse_train", "maxangle"), 1, 4, None),
    ])


if __name__ == "__main__":
    main()
