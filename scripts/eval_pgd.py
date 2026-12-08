#!/usr/bin/env python3
r"""
PGD columns of Table 4: L-inf PGD robust accuracy of the selected runs.

For every replicate directory (``<results-dir>/<k>/``) and model, the run with the
best final test accuracy is attacked (paper model-selection rule) on 1000 random
test images with PGD: DLR loss, cosine step-size schedule, step size eps/4,
5 random restarts, 100 iterations (50 on ImageNet). The robust accuracy is stored
in that run's pickle under ``pgd_epsilon_score/eps=<eps>``, which
``scripts/find_best_results.py`` then stacks over replicates.

Paper budgets: CIFAR eps in {4, 8, 12}/255, ImageNet eps in {1, 2}/255.

Usage:
    python scripts/eval_pgd.py --results-dir results/cifar10 --dataset-dir datasets \
        --epsilons 4/255,8/255,12/255
    python scripts/eval_pgd.py --results-dir results/imagenet --dataset-dir /path/to/imagenet \
        --epsilons 1/255,2/255
"""
import argparse
import pickle
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lpc import evaluation as ev  # noqa: E402
from lpc.pgd import pgd_linf_batch  # noqa: E402

CIFAR_MODELS = [
    "lpc_lin_pen", "wide_lpc_lin_pen", "narrow_lpc_lin_pen", "scl_lpc_lin_pen", "lpc_no_pen",
    "no_pen", "scl_no_pen", "arcface_no_pen", "squentropy_no_pen", "lin_pen", "nonlin_pen",
]
IMAGENET_MODELS = ["lpc_lin_pen", "no_pen"]


def parse_eps(token):
    token = token.strip()
    if "/" in token:
        num, den = token.split("/")
        return float(num) / float(den), f"{int(float(num))}/{int(float(den))}"
    return float(token), token


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", required=True, help="Directory with one subdirectory per replicate.")
    p.add_argument("--dataset-dir", required=True)
    p.add_argument("--epsilons", required=True, help="Comma-separated, e.g., 4/255,8/255,12/255")
    p.add_argument("--models", nargs="+", default=None, help="Default: all paper models of the dataset.")
    p.add_argument("--subdir", default=None, help="Process only this replicate directory (e.g., '1').")
    p.add_argument("--sample-size", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0, help="Seed for the random test subset and PGD.")
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    subdirs = ev.replicate_dirs(args.results_dir)
    if args.subdir:
        subdirs = [d for d in subdirs if d.name == args.subdir]
    if not subdirs:
        raise SystemExit(f"no replicate directories found under {args.results_dir}")
    dataset_name = ev.load_config(subdirs[0])["dataset"]["name"]
    is_imagenet = dataset_name.lower() == "imagenet"
    eps_items = [parse_eps(t) for t in args.epsilons.split(",") if t.strip()]
    steps = 50 if is_imagenet else 100
    models = args.models or (IMAGENET_MODELS if is_imagenet else CIFAR_MODELS)

    testset = ev.raw_testset(dataset_name, args.dataset_dir)
    mean, std = ev.dataset_mean_std(dataset_name, args.dataset_dir, cache_dir=args.results_dir)
    num_classes = len(testset.classes)
    input_dims = testset[0][0].shape[-1]
    print(f"{dataset_name}: eps={[t for _, t in eps_items]} steps={steps} models={models}")

    for model_name in models:
        for sd in subdirs:
            run, acc = ev.best_lr_run(sd, model_name)
            if run is None:
                continue
            if not (sd / f"checkpoint_{run}.pth.tar").exists():
                print(f"[skip] missing checkpoint for {sd}/{run}")
                continue
            net, _ = ev.load_run(sd, run, num_classes, input_dims)
            model = ev.NormalizedModel(net, mean, std).to(device).eval()

            n = min(args.sample_size, len(testset))
            idx = list(range(len(testset)))
            random.shuffle(idx)
            loader = torch.utils.data.DataLoader(
                torch.utils.data.Subset(testset, idx[:n]),
                batch_size=16 if is_imagenet else min(128, n), shuffle=False, num_workers=2)

            n_correct = 0
            with torch.no_grad():
                for xb, yb in loader:
                    n_correct += int(model(xb.to(device)).argmax(1).eq(yb.to(device)).sum())
            print(f"[{sd.name}] {run} (acc {acc:.4f}) clean accuracy on the {n} attacked images: "
                  f"{n_correct / max(1, n):.4f}")

            scores = {}
            for eps, token in eps_items:
                robust, seen = 0, 0
                for xb, yb in loader:
                    _, flags = pgd_linf_batch(model, xb.to(device), yb.to(device), eps=eps, steps=steps,
                                              alpha=None, restarts=5, device=device, loss="dlr",
                                              schedule="cosine")
                    robust += int(flags.sum())
                    seen += int(yb.numel())
                scores[f"pgd_epsilon_score/eps={token}"] = robust / max(1, seen)
                print(f"[{sd.name}] {run} (acc {acc:.4f}) PGD eps={token}: {robust / max(1, seen):.4f}")

            pkl = sd / f"{run}.pkl"
            with open(pkl, "rb") as f:
                data = pickle.load(f)
            data.update(scores)
            with open(pkl, "wb") as f:
                pickle.dump(data, f)


if __name__ == "__main__":
    main()
