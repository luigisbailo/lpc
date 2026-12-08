#!/usr/bin/env python3
r"""Theory check of Appendix C.2 (Table 8): classifier norms, equilibrium,
curvature and logit range of the trained LPC models.

Models: lpc_lin_pen at gamma_max = 1e6, CIFAR-10 / CIFAR-100, all replicates, at
the learning rate selected by the paper's rule (best final test accuracy per
replicate), i.e., the checkpoints behind Tables 3 and 4. Nothing is retrained.
The implemented penalty is (gamma/P)||z||^2 per sample, so gamma/P takes the
place of gamma. The three bounds are evaluated at the mean of M_W over the
replicates; the M_W of each replicate is printed with its run.

Sections, as in Table 8: A classifier | B equilibrium | C curvature at the
collapse points | D output range.

Usage:
    python scripts/theory_check.py --results-dirs results/cifar10 results/cifar100 \
        --dataset-dir datasets --out results/theory_check.txt
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision
import torchvision.transforms as T

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from lpc import evaluation as ev  # noqa: E402

MODEL = "lpc_lin_pen"
N_SAMPLES = 5000          # training samples for the per-sample quantities (B, C)
N_PAIRS = 5000            # test samples for the maximal pairwise logit distance (D)
LINES = []


def w(s=""):
    LINES.append(s)
    print(s, flush=True)


def row(label, value):
    w(f"  {label:<55s} {value}")


def loaders(dataset_name, dataset_dir, cache_dir):
    """Train/test sets WITHOUT augmentation (eval-mode statistics)."""
    mean, std = ev.dataset_mean_std(dataset_name, dataset_dir, cache_dir=cache_dir)
    tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    cls = getattr(torchvision.datasets, dataset_name)
    return (cls(str(dataset_dir), train=True, download=True, transform=tf),
            cls(str(dataset_dir), train=False, download=True, transform=tf))


@torch.no_grad()
def forward_all(net, dset, n, dev, bs=500):
    idx = list(range(min(n, len(dset))))
    zs, lg, ys = [], [], []
    for i in range(0, len(idx), bs):
        xb = torch.stack([dset[j][0] for j in idx[i:i + bs]]).to(dev)
        yb = torch.tensor([dset[j][1] for j in idx[i:i + bs]])
        o = net(xb)
        zs.append(o["x_penultimate"].float().cpu())
        lg.append(o["x_output"].float().cpu())
        ys.append(yb)
    return torch.cat(zs), torch.cat(lg), torch.cat(ys)


def fmt(a):
    a = np.asarray(a, dtype=float)
    return f"{a.mean():.6g} ± {a.std(ddof=1) if a.size > 1 else 0:.3g}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dirs", nargs="+", required=True,
                    help="CIFAR results directories (one subdirectory per replicate).")
    ap.add_argument("--dataset-dir", required=True)
    ap.add_argument("--out", default="results/theory_check.txt")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    w("=" * 78)
    w("THEORY CHECK (Table 8) — bounded classifier weights (LPC, gamma_max = 1e6)")
    w("=" * 78)
    w(f"""
Models: {MODEL}, all replicates (seeds), learning rate selected by the paper's
rule (best final test accuracy per replicate): the checkpoints of Tables 3 and 4.
Nothing is retrained. Statistics use no augmentation, model in eval mode.
Notation: z = penultimate representation (P nodes), W = classifier (K x P) with
rows w_i, b = classifier bias, p = softmax(Wz + b), K = number of classes.
The penalty is (gamma/P)||z||^2 per sample, so gamma/P takes the place of gamma.
""")

    for results_dir in args.results_dirs:
        reps = ev.replicate_dirs(results_dir)
        if not reps:
            raise SystemExit(f"no replicate directories found under {results_dir}")
        dataset_name = ev.load_config(reps[0])["dataset"]["name"]
        trainset, testset = loaders(dataset_name, args.dataset_dir, results_dir)
        K = len(trainset.classes)
        w("=" * 78)
        w(f"DATASET: {dataset_name.upper()}  (K = {K})")
        w("=" * 78)
        rows = []
        for root in reps:
            k = root.name
            run, acc = ev.best_lr_run(root, MODEL)
            if run is None:
                w(f"  [seed {k}] no {MODEL} run, skipped")
                continue
            net, meta = ev.load_run(root, run, K, 32)
            net.to(dev)
            W = net.output_layer.weight.detach().float().cpu()      # (K, P)
            P = W.shape[1]
            gamma = float(meta["gamma"])
            g_eff = gamma / P
            MW = W.norm(dim=1).max().item()

            # B equilibrium: stationarity in z gives z = (w_y - sum_i p_i w_i) / (2 gamma/P)
            z, logits, y = forward_all(net, trainset, N_SAMPLES, dev)
            p = torch.softmax(logits, dim=1)
            drive = W[y] - p @ W
            pred = drive.norm(dim=1) / (2 * g_eff)
            cos = torch.nn.functional.cosine_similarity(z, drive, dim=1).numpy()

            # C largest eigenvalue of the cross-entropy Hessian W^T (diag(p) - p p^T) W
            lam = []
            for pi in p:
                Hp = torch.diag(pi) - torch.outer(pi, pi)
                lam.append(torch.linalg.eigvalsh(W.t() @ Hp @ W)[-1].item())
            lam = np.array(lam)

            # D logit range on the test set
            _, lg_te, _ = forward_all(net, testset, len(testset), dev)
            sub = lg_te[:N_PAIRS]

            rows.append(dict(
                g_eff=g_eff, MW=MW,
                zn=z.norm(dim=1).mean().item(), pred=pred.mean().item(), cos=cos.mean(),
                lam=lam.mean(),
                fte=lg_te.norm(dim=1).max().item(), diam=torch.cdist(sub, sub).max().item(),
            ))
            w(f"  [seed {k}] run={run}  acc={acc * 100:.2f}%  gamma={gamma:.4g}  P={P}  "
              f"gamma/P={g_eff:.6g}  M_W={MW:.4g}")

        if not rows:
            continue

        v = {key: np.array([r[key] for r in rows], dtype=float) for key in rows[0]}  # per seed
        g_eff_m = v["g_eff"].mean()
        MW_m = v["MW"].mean()  # the three bounds are evaluated at the seed mean of M_W
        bound_z = MW_m / g_eff_m
        bound_f = 2 * np.sqrt(K) * MW_m ** 2 / g_eff_m
        n_samples, n_pairs = min(N_SAMPLES, len(trainset)), min(N_PAIRS, len(testset))

        w("")
        w("A. CLASSIFIER (mean ± std over seeds)")
        w("-" * 78)
        row("M_W = max_i ||w_i||", fmt(v["MW"]))
        row("M_W range over seeds", f"{v['MW'].min():.4g} to {v['MW'].max():.4g}")

        w("")
        w(f"B. EQUILIBRIUM ({n_samples} training samples; mean ± std over seeds)")
        w("-" * 78)
        row("measured mean ||z||", fmt(v["zn"]))
        row("stationarity ||w_y - sum_i p_i w_i|| / (2 gamma/P)", fmt(v["pred"]))
        row("cosine similarity of z and w_y - sum_i p_i w_i", fmt(v["cos"]))
        row("bound M_W / (gamma/P) at the seed-mean M_W", f"{bound_z:.4g}")
        row("bound / measured mean ||z||", f"{bound_z / v['zn'].mean():.4g}")

        w("")
        w(f"C. CURVATURE AT THE COLLAPSE POINTS ({n_samples} training samples)")
        w("-" * 78)
        row("lambda_max of the CE Hessian W^T (diag(p) - p p^T) W", fmt(v["lam"]))
        row("penalty curvature 2 gamma/P", f"{2 * g_eff_m:.6g}")
        row("lambda_max / (2 gamma/P)", f"{v['lam'].mean() / (2 * g_eff_m):.4g}")
        row("worst case K M_W^2 at the seed-mean M_W", f"{K * MW_m ** 2:.4g}")

        w("")
        w("D. OUTPUT RANGE   f(x) = W z + b")
        w("-" * 78)
        row("max ||f(x)|| over the test set", fmt(v["fte"]))
        row(f"max ||f(x1) - f(x2)|| over {n_pairs} test samples", fmt(v["diam"]))
        row("bound 2 sqrt(K) M_W^2 / (gamma/P) at the seed-mean M_W", f"{bound_f:.4g}")
        row("bound / measured max ||f(x1) - f(x2)||", f"{bound_f / v['diam'].mean():.4g}")
        w("")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(LINES) + "\n")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
