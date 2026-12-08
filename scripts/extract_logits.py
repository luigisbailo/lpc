#!/usr/bin/env python3
r"""
Cache test-set logits for the calibration study (Table 6).

For every replicate directory and model, the run with the best final test
accuracy (paper rule) is evaluated without augmentation and with the training
normalization:
  - CIFAR: the full 10,000-image test set;
  - ImageNet: 20 validation images per class (20,000 images), so that the
    temperature can be fitted on one half and evaluated on the other.
One file per (dataset, replicate, run): <out-dir>/<dataset>_k<replicate>_<run>.npz
with logits, labels and run metadata. Analyze them with scripts/calibration.py.

Usage:
    python scripts/extract_logits.py --results-dir results/cifar10 --dataset-dir datasets \
        --out-dir results/calibration
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lpc import evaluation as ev  # noqa: E402

CIFAR_MODELS = ["lpc_lin_pen", "narrow_lpc_lin_pen", "wide_lpc_lin_pen", "scl_lpc_lin_pen", "lpc_no_pen",
                "lin_pen", "nonlin_pen", "no_pen", "scl_no_pen", "arcface_no_pen", "squentropy_no_pen"]
IMAGENET_MODELS = ["lpc_lin_pen", "no_pen"]


def normalized_testset(dataset_name, dataset_dir, mean, std):
    import torchvision
    import torchvision.transforms as T
    if dataset_name.lower() == "imagenet":
        tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(mean, std)])
        val = torchvision.datasets.ImageNet(str(dataset_dir), split="val", transform=tf)
        idx = [c * 50 + j for c in range(1000) for j in range(20)]  # val set is sorted by class
        return torch.utils.data.Subset(val, idx), 1000, 224
    tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    testset = getattr(torchvision.datasets, dataset_name)(str(dataset_dir), train=False, download=True, transform=tf)
    return testset, len(testset.classes), 32


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", required=True, help="Directory with one subdirectory per replicate.")
    p.add_argument("--dataset-dir", required=True)
    p.add_argument("--out-dir", default="results/calibration")
    p.add_argument("--models", nargs="+", default=None, help="Default: all paper models of the dataset.")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    reps = ev.replicate_dirs(args.results_dir)
    dataset_name = ev.load_config(reps[0])["dataset"]["name"]
    ds = dataset_name.lower()
    models = args.models or (IMAGENET_MODELS if ds == "imagenet" else CIFAR_MODELS)
    mean, std = ev.dataset_mean_std(dataset_name, args.dataset_dir, cache_dir=args.out_dir)
    testset, num_classes, input_dims = normalized_testset(dataset_name, args.dataset_dir, mean, std)
    loader = torch.utils.data.DataLoader(testset, batch_size=128 if ds == "imagenet" else 500,
                                         shuffle=False, num_workers=8)

    for rep in reps:
        for model in models:
            run, _ = ev.best_lr_run(rep, model)
            if run is None:
                continue
            path = out / f"{ds}_k{rep.name}_{run}.npz"
            if path.exists():
                print(f"[skip] {path.name}")
                continue
            net, meta = ev.load_run(rep, run, num_classes, input_dims)
            net.to(device)
            t0 = time.time()
            lg, yy = [], []
            for xb, yb in loader:
                lg.append(net(xb.to(device))["x_output"].float().cpu())
                yy.append(yb)
            logits = torch.cat(lg).numpy().astype(np.float32)
            y = torch.cat(yy).numpy().astype(np.int32)
            acc = float((logits.argmax(1) == y).mean())
            np.savez_compressed(path, logits=logits, y=y, run=run, variant=model, dataset=ds,
                                replicate=rep.name, gamma=float(meta["gamma"]), epoch=int(meta["epoch"]),
                                max_abs_logit=float(np.abs(logits).max()), acc=acc)
            print(f"[done] {path.name}: acc={acc:.4f} max|logit|={np.abs(logits).max():.1f} "
                  f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
