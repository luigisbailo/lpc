"""
Helpers shared by the post-hoc evaluation scripts in ``scripts/``.

- Run names follow ``scripts/main.py::build_filename``:
  ``[wide_|narrow_][squentropy_][scl_][arcface_][lpc_]{lin_pen|nonlin_pen|no_pen}[_<lr index>]``.
- A training run directory (one replicate) holds ``<run>.pkl`` (metrics),
  ``checkpoint_<run>.pth.tar`` (weights) and the training config ``*.yml``
  (copied there by ``scripts/generate_submit_slurm_jobs.py``).
- Model selection follows the paper: for every replicate, the learning rate with
  the best final test accuracy (``best_lr_run``).
- Attacks run in [0, 1] pixel space; dataset normalization is folded into
  ``NormalizedModel``.
"""

import json
import pickle
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

import lpc.networks as networks

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

RUN_RE = re.compile(
    r"^(?P<width>wide_|narrow_)?(?P<squentropy>squentropy_)?(?P<scl>scl_)?"
    r"(?P<arcface>arcface_)?(?P<l2>lpc_)?"
    r"(?P<base>lin_pen|nonlin_pen|no_pen)(?:_(?P<sample>.+))?$"
)


# ---------------------------------------------------------------------------
# Run names and model construction (mirrors scripts/main.py)
# ---------------------------------------------------------------------------

def parse_run_name(name):
    """Decode a run name into the flags used to build the network."""
    m = RUN_RE.match(name)
    if m is None:
        return None
    g = m.groupdict()
    return {
        "run_name": name,
        "base": g["base"],
        "l2_loss": bool(g["l2"]),
        "scl": bool(g["scl"]),
        "arcface": bool(g["arcface"]),
        "squentropy": bool(g["squentropy"]),
        "width": (g["width"] or "").rstrip("_"),
        "sample": g["sample"] or "",
    }


def find_config(run_dir):
    """Training config stored next to the checkpoints of a run directory."""
    run_dir = Path(run_dir)
    cfgs = sorted(run_dir.glob("*.yml")) + sorted(run_dir.glob("*.yaml"))
    return cfgs[0] if cfgs else None


def load_config(run_dir):
    """Parsed training config of a run directory (see ``find_config``)."""
    path = find_config(run_dir)
    if path is None:
        raise FileNotFoundError(f"no config yaml in {run_dir}")
    with open(path) as f:
        return yaml.safe_load(f)


def load_state_dict(path):
    """State dict of a training checkpoint, with the DDP ``module.`` prefix removed."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"]
    sd = {(k[len("module."):] if k.startswith("module.") else k): v for k, v in sd.items()}
    meta = {"epoch": ckpt.get("epoch", -1), "gamma": ckpt.get("gamma", float("nan"))}
    return sd, meta


def build_model(entry, num_classes, input_dims):
    """Instantiate the network of a run (``entry`` = config + parsed run name)."""
    arch = entry["cfg"]["architecture"]
    hypers = arch.get("hypers", {})
    if entry["width"] == "wide":
        pen_nodes = hypers.get("penultimate_nodes_wide")
    elif entry["width"] == "narrow":
        pen_nodes = hypers.get("penultimate_nodes_narrow")
    else:
        pen_nodes = hypers.get("penultimate_nodes")
    return getattr(networks, arch["backbone"])(
        architecture_type=entry["base"],
        architecture=arch,
        num_classes=num_classes,
        penultimate_nodes=pen_nodes,
        input_dims=input_dims,
    )


def load_run(run_dir, run_name, num_classes, input_dims):
    """Network of ``run_dir/checkpoint_<run_name>.pth.tar`` with its weights, in eval mode."""
    cfg = load_config(run_dir)
    net = build_model({"cfg": cfg, **parse_run_name(run_name)}, num_classes, input_dims)
    sd, meta = load_state_dict(Path(run_dir) / f"checkpoint_{run_name}.pth.tar")
    net.load_state_dict(sd, strict=True)
    return net.eval(), meta


class NormalizedModel(nn.Module):
    """[0, 1] input -> normalized input -> logits, optionally multiplied by ``logit_scale``."""

    def __init__(self, net, mean, std, logit_scale=1.0):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32).view(1, -1, 1, 1))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32).view(1, -1, 1, 1))
        self.logit_scale = float(logit_scale)

    def forward(self, x):
        out = self.net((x - self.mean) / self.std)
        if isinstance(out, dict):
            out = out["x_output"]
        return out * self.logit_scale


# ---------------------------------------------------------------------------
# Model selection (paper rule)
# ---------------------------------------------------------------------------

def final_value(x):
    """Last finite entry of a logged metric (scalar, list or (epochs, 1) array)."""
    if x is None:
        return float("nan")
    a = np.asarray(x, dtype=float).ravel()
    a = a[np.isfinite(a)]
    return float(a[-1]) if a.size else float("nan")


def best_lr_run(run_dir, model):
    """Run of ``model`` in ``run_dir`` with the best final test accuracy.

    ``model`` is a run name without the learning-rate index, e.g., ``lpc_lin_pen``.
    Same rule as ``scripts/find_best_results.py``. Returns
    ``(run_name, final_test_accuracy)`` or ``(None, nan)``.
    """
    best, best_acc = None, -1.0
    for pkl in sorted(Path(run_dir).glob(f"{model}_*.pkl")):
        stem = pkl.stem
        prefix, _, idx = stem.rpartition("_")
        if prefix != model or not idx.isdigit():
            continue
        with open(pkl, "rb") as f:
            res = pickle.load(f)
        acc = final_value(res.get("accuracy_test"))
        if np.isfinite(acc) and acc > best_acc:
            best, best_acc = stem, acc
    return best, (best_acc if best is not None else float("nan"))


def replicate_dirs(results_dir):
    """Replicate subdirectories (``1``, ``2``, ...) of a results directory."""
    return sorted((d for d in Path(results_dir).iterdir() if d.is_dir() and d.name.isdigit()),
                  key=lambda d: int(d.name))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def dataset_mean_std(dataset_name, dataset_dir, cache_dir=None):
    """Per-channel normalization used in training (scripts/main.py::compute_mean_std)."""
    if dataset_name.lower() == "imagenet":
        return list(IMAGENET_MEAN), list(IMAGENET_STD)
    cache = Path(cache_dir) / f"mean_std_{dataset_name.lower()}.json" if cache_dir else None
    if cache is not None and cache.exists():
        with open(cache) as f:
            d = json.load(f)
        return d["mean"], d["std"]
    import torchvision
    import torchvision.transforms as T
    trainset = getattr(torchvision.datasets, dataset_name)(
        str(dataset_dir), train=True, download=True, transform=T.ToTensor())
    loader = torch.utils.data.DataLoader(trainset, batch_size=len(trainset), shuffle=False)
    data = next(iter(loader))[0].numpy()
    mean = data.mean(axis=(0, 2, 3)).tolist()
    std = data.std(axis=(0, 2, 3)).tolist()
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "w") as f:
            json.dump({"mean": mean, "std": std}, f)
    return mean, std


def raw_testset(dataset_name, dataset_dir):
    """Test set as [0, 1] tensors (ImageNet: resize 256, center crop 224)."""
    import torchvision
    import torchvision.transforms as T
    if dataset_name.lower() == "imagenet":
        tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor()])
        return torchvision.datasets.ImageNet(str(dataset_dir), split="val", transform=tf)
    return getattr(torchvision.datasets, dataset_name)(
        str(dataset_dir), train=False, download=True, transform=T.ToTensor())


def fixed_subset_indices(dataset_name, n_total, n):
    """Fixed evaluation subset: the first ``n`` test images (CIFAR test sets are
    already shuffled); for ImageNet, whose validation set is sorted by class, a
    strided subset (one image per class for n = 1000)."""
    n = min(n, n_total)
    if dataset_name.lower() == "imagenet":
        stride = n_total // n
        return [i * stride for i in range(n)]
    return list(range(n))


def fixed_test_subset(dataset_name, dataset_dir, n):
    """(x in [0, 1], y, input_dims, num_classes) of the fixed evaluation subset."""
    testset = raw_testset(dataset_name, dataset_dir)
    idx = fixed_subset_indices(dataset_name, len(testset), n)
    xs, ys = zip(*(testset[i] for i in idx), strict=True)
    x = torch.stack(xs)
    y = torch.tensor(ys)
    return x, y, x.shape[-1], len(testset.classes)


@torch.no_grad()
def predict(model, x, bs, device):
    outs = []
    for i in range(0, x.shape[0], bs):
        outs.append(model(x[i:i + bs].to(device)).cpu())
    return torch.cat(outs)
