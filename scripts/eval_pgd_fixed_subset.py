#!/usr/bin/env python3
r"""
PGD columns of Table 5: PGD-100 on the same fixed 1000-image subset that
scripts/eval_autoattack.py attacks, so PGD and AutoAttack robust accuracies are
comparable image by image.

PGD: L-inf, DLR loss (invariant to logit rescaling, so one run suffices),
5 random restarts, cosine step-size schedule, step size eps/4.
Runs are selected as in scripts/eval_autoattack.py; results are appended to
``<out-dir>/pgd_results.csv`` (finished combinations are skipped on a re-run).

Example (Table 5):
    python scripts/eval_pgd_fixed_subset.py --results-dir results/trades_cifar10 --dataset-dir datasets \
        --out-dir results/attacks/trades_cifar10 --eps 4 8 --lr-index 0 \
        --models no_pen squentropy_no_pen lpc_lin_pen
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lpc import evaluation as ev  # noqa: E402
from lpc.pgd import pgd_linf_batch  # noqa: E402
from eval_autoattack import select_runs  # noqa: E402

FIELDS = ["run_dir", "replicate", "run_name", "model", "lr_index", "eps_x255", "robust_acc", "n", "seconds"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", required=True)
    p.add_argument("--dataset-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--models", nargs="+", default=["no_pen", "squentropy_no_pen", "lpc_lin_pen"])
    sel = p.add_mutually_exclusive_group()
    sel.add_argument("--lr-index", type=int, default=None)
    sel.add_argument("--all-lrs", action="store_true")
    p.add_argument("--eps", type=float, nargs="+", default=[4, 8], help="In /255 units.")
    p.add_argument("--n-examples", type=int, default=1000)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = select_runs(args.results_dir, args.models, args.lr_index, args.all_lrs)
    if not runs:
        raise SystemExit(f"no checkpoints selected under {args.results_dir}")
    dataset_name = ev.load_config(runs[0][0])["dataset"]["name"]
    x, y, input_dims, num_classes = ev.fixed_test_subset(dataset_name, args.dataset_dir, args.n_examples)
    mean, std = ev.dataset_mean_std(dataset_name, args.dataset_dir, cache_dir=args.out_dir)

    out_csv = Path(args.out_dir) / "pgd_results.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_csv.exists():
        with open(out_csv, newline="") as f:
            done = {(r["run_dir"], r["run_name"], r["eps_x255"]) for r in csv.DictReader(f)}

    for rep_dir, run, model_name in runs:
        net, _ = ev.load_run(rep_dir, run, num_classes, input_dims)
        model = ev.NormalizedModel(net, mean, std).to(device).eval()
        for prm in model.parameters():
            prm.requires_grad_(False)
        for eps255 in args.eps:
            if (str(rep_dir), run, str(eps255)) in done:
                print(f"[skip] {rep_dir.name}/{run} eps={eps255:g}")
                continue
            t0 = time.time()
            _, flags = pgd_linf_batch(model, x, y, eps=eps255 / 255.0, steps=args.steps, alpha=None,
                                      restarts=5, device=device, loss="dlr", schedule="cosine",
                                      mini_batch_size=500)
            acc = float(flags.float().mean())
            new = not out_csv.exists()
            with open(out_csv, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                if new:
                    w.writeheader()
                w.writerow({"run_dir": str(rep_dir), "replicate": rep_dir.name, "run_name": run,
                            "model": model_name, "lr_index": run.rpartition("_")[2], "eps_x255": eps255,
                            "robust_acc": acc, "n": len(y), "seconds": round(time.time() - t0, 1)})
            print(f"[{rep_dir.name}/{run}] PGD eps={eps255:g}/255: {acc:.4f} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
