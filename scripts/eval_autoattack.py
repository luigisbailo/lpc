#!/usr/bin/env python3
r"""
AutoAttack evaluation (Table 5 and Appendix B of the paper).

Standard L-inf AutoAttack (Croce & Hein, 2020: APGD-CE, APGD-T, FAB-T, Square)
on a fixed subset of the test set (the first 1000 images), identical for all
models. Every attack is run twice: on the raw logits and on the logits rescaled
so that their maximal absolute value on the clean subset is 10 (a rescaling that
changes no decision); the reported robust accuracy is the minimum of the two
(see scripts/summarize_attacks.py).

Which runs are attacked, per replicate directory ``<results-dir>/<k>/``:
  default         the learning rate with the best final test accuracy (paper rule);
  --lr-index i    the run trained with learning-rate index i (Table 5: i = 0, lr = 1e-4);
  --all-lrs       every learning rate.

Results are appended to ``<out-dir>/attack_results.csv``; finished
(run, scaling, eps) combinations are skipped on a re-run.

Examples:
    # Appendix B: undefended CIFAR-10 and CIFAR-100 models (NoPenWD from results/wd1_<dataset>)
    for ds in cifar10 cifar100; do
        python scripts/eval_autoattack.py --results-dir results/$ds --dataset-dir datasets \
            --out-dir results/attacks/$ds --eps 4 8 \
            --models lpc_lin_pen narrow_lpc_lin_pen lpc_no_pen no_pen scl_no_pen arcface_no_pen squentropy_no_pen
        python scripts/eval_autoattack.py --results-dir results/wd1_$ds --dataset-dir datasets \
            --out-dir results/attacks/wd1_$ds --eps 4 8 --models no_pen
    done
    # Table 5: TRADES models at lr = 1e-4
    python scripts/eval_autoattack.py --results-dir results/trades_cifar10 --dataset-dir datasets \
        --out-dir results/attacks/trades_cifar10 --eps 4 8 --lr-index 0 \
        --models no_pen squentropy_no_pen lpc_lin_pen
    # Self-test: random weights, synthetic data, tiny attack budgets (CPU, no dataset needed)
    python scripts/eval_autoattack.py --self-test
"""
import argparse
import csv
import pickle
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from lpc import evaluation as ev  # noqa: E402

CSV_FIELDS = [
    "timestamp", "dataset", "run_dir", "replicate", "run_name", "model", "lr_index",
    "epoch", "gamma", "n_examples", "clean_acc", "scaling", "logit_scale", "attack",
    "eps_x255", "robust_acc", "seconds", "notes",
]


def select_runs(results_dir, models, lr_index=None, all_lrs=False):
    """(replicate_dir, run_name, model) triples to attack."""
    out = []
    for rep in ev.replicate_dirs(results_dir):
        for model in models:
            if all_lrs or lr_index is not None:
                for pkl in sorted(rep.glob(f"{model}_*.pkl")):
                    prefix, _, idx = pkl.stem.rpartition("_")
                    if prefix != model or not idx.isdigit():
                        continue
                    if lr_index is not None and int(idx) != lr_index:
                        continue
                    out.append((rep, pkl.stem, model))
            else:
                run, _ = ev.best_lr_run(rep, model)
                if run is not None:
                    out.append((rep, run, model))
    return [(rep, run, model) for rep, run, model in out
            if (rep / f"checkpoint_{run}.pth.tar").exists()]


def _shrink_for_smoke(aa, num_classes):
    aa.apgd.n_iter, aa.apgd.n_restarts = 5, 1
    aa.apgd_targeted.n_iter, aa.apgd_targeted.n_restarts = 5, 1
    aa.apgd_targeted.n_target_classes = min(1, num_classes - 1)
    aa.fab.n_iter, aa.fab.n_restarts = 5, 1
    aa.fab.n_target_classes = min(1, num_classes - 1)
    aa.square.n_queries = 20


def run_autoattack(model, x, y, eps, bs, seed, device, num_classes, log_path, smoke=False):
    """Robust accuracy under standard L-inf AutoAttack, from AutoAttack's per-point result."""
    from autoattack import AutoAttack
    aa = AutoAttack(model, norm="Linf", eps=eps, version="standard",
                    seed=seed, device=device, log_path=log_path, verbose=True)
    aa.apgd_targeted.n_target_classes = min(9, num_classes - 1)
    aa.fab.n_target_classes = min(9, num_classes - 1)
    if smoke:
        _shrink_for_smoke(aa, num_classes)
    # y_adv is the clean prediction where no attack succeeded and the adversarial
    # prediction elsewhere, so y_adv == y are AutoAttack's robust flags.
    _, y_adv = aa.run_standard_evaluation(x, y, bs=bs, return_labels=True)
    return (y_adv.cpu() == y.cpu()).float().mean().item()


def done_keys(path):
    if not Path(path).exists():
        return set()
    with open(path, newline="") as f:
        return {(r["run_dir"], r["run_name"], r["scaling"], r["eps_x255"]) for r in csv.DictReader(f)
                if r.get("robust_acc", "") not in ("", "nan")}


def append_row(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def evaluate_run(rep_dir, run, model_name, data, args, device):
    x, y, input_dims, num_classes, mean, std, dataset_name = data
    net, meta = ev.load_run(rep_dir, run, num_classes, input_dims)
    net.to(device)
    base = ev.NormalizedModel(net, mean, std).to(device).eval()
    logits = ev.predict(base, x, args.batch_size, device)
    clean_acc = (logits.argmax(1) == y).float().mean().item()
    max_abs = logits.abs().max().item()
    rescale = 10.0 / max_abs if max_abs > 0 else 1.0
    print(f"[{rep_dir.name}/{run}] clean_acc={clean_acc:.4f} max|logit|={max_abs:.3g} rescale={rescale:.3g}")

    out_csv = Path(args.out_dir) / "attack_results.csv"
    (Path(args.out_dir) / "aa_logs").mkdir(parents=True, exist_ok=True)
    done = done_keys(out_csv)
    scalings = {"raw": (1.0, base),
                "rescaled": (rescale, ev.NormalizedModel(net, mean, std, logit_scale=rescale).to(device).eval())}
    for scaling in args.scalings:
        scale, model = scalings[scaling]
        for eps255 in args.eps:
            if (str(rep_dir), run, scaling, str(eps255)) in done:
                print(f"  {scaling:8s} eps={eps255}/255 already done, skipping")
                continue
            tag = f"{rep_dir.parent.name}_{rep_dir.name}_{run}_{scaling}_{eps255:g}"
            t0 = time.time()
            try:
                racc = run_autoattack(
                    model, x, y, eps255 / 255.0, args.batch_size, args.seed, device, num_classes,
                    log_path=str(Path(args.out_dir) / "aa_logs" / f"{tag}.log"), smoke=args.smoke)
                notes = ""
            except Exception as e:  # record the failure and continue with the next attack
                racc, notes = float("nan"), f"ERROR: {type(e).__name__}: {e}"
                print(notes)
            append_row(out_csv, {
                "timestamp": time.strftime("%F %T"), "dataset": dataset_name, "run_dir": str(rep_dir),
                "replicate": rep_dir.name, "run_name": run, "model": model_name,
                "lr_index": run.rpartition("_")[2], "epoch": meta["epoch"], "gamma": meta["gamma"],
                "n_examples": x.shape[0], "clean_acc": round(clean_acc, 4), "scaling": scaling,
                "logit_scale": round(scale, 4), "attack": "aa-standard", "eps_x255": eps255,
                "robust_acc": round(racc, 4) if racc == racc else "nan",
                "seconds": round(time.time() - t0, 1), "notes": notes})
            print(f"  {scaling:8s} eps={eps255}/255 robust_acc={racc:.4f} ({time.time() - t0:.0f}s)")


def self_test(args):
    """Random-weight LPC checkpoints, synthetic data, tiny attack budgets. The labels
    are the network's own predictions, so the clean accuracy is 1 and all four
    attacks run. The temporary directory is removed whether or not the test passes."""
    tmp = Path(tempfile.mkdtemp(prefix="lpc_aa_selftest_"))
    try:
        _self_test_in(tmp, args)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("SELF-TEST PASSED: clean accuracy 1.0; APGD-CE, APGD-T, FAB-T and Square ran for both scalings")


def _self_test_in(tmp, args):
    rep = tmp / "cifar10" / "1"
    rep.mkdir(parents=True)
    shutil.copy(REPO / "configs" / "cifar10.yml", rep / "cifar10.yml")
    with open(rep / "cifar10.yml") as f:
        cfg = yaml.safe_load(f)
    for name in ["lpc_lin_pen", "wide_lpc_lin_pen", "narrow_lpc_lin_pen", "scl_lpc_lin_pen", "lpc_no_pen",
                 "no_pen", "scl_no_pen", "arcface_no_pen", "squentropy_no_pen", "lin_pen", "nonlin_pen"]:
        assert ev.parse_run_name(name + "_3")["sample"] == "3", name
    assert ev.parse_run_name("squentropy_no_pen_0")["squentropy"]
    for i, acc in enumerate([0.5, 0.7]):
        net = ev.build_model({"cfg": cfg, **ev.parse_run_name("lpc_lin_pen")}, 10, 32)
        torch.save({"state_dict": {"module." + k: v for k, v in net.state_dict().items()},
                    "epoch": 0, "gamma": 1e6}, rep / f"checkpoint_lpc_lin_pen_{i}.pth.tar")
        with open(rep / f"lpc_lin_pen_{i}.pkl", "wb") as f:
            pickle.dump({"accuracy_test": np.array([[0.1], [acc]])}, f)
    runs = select_runs(tmp / "cifar10", ["lpc_lin_pen"])
    assert [r for _, r, _ in runs] == ["lpc_lin_pen_1"], runs

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mean, std = [0.5, 0.5, 0.5], [0.25, 0.25, 0.25]
    g = torch.Generator().manual_seed(0)
    x = torch.rand(8, 3, 32, 32, generator=g)
    net, _ = ev.load_run(rep, "lpc_lin_pen_1", 10, 32)
    y = ev.predict(ev.NormalizedModel(net, mean, std).to(device).eval(), x, 8, device).argmax(1)
    data = (x, y, 32, 10, mean, std, "CIFAR10")
    args.out_dir, args.batch_size, args.eps, args.smoke = str(tmp / "out"), 8, [8.0], True
    args.scalings = ["raw", "rescaled"]
    for rep_dir, run, model in runs * 2:  # the second pass skips the finished combinations
        evaluate_run(rep_dir, run, model, data, args, device)

    with open(tmp / "out" / "attack_results.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2, rows
    assert all(float(r["clean_acc"]) == 1.0 and r["robust_acc"] not in ("", "nan") for r in rows), rows
    logs = sorted((tmp / "out" / "aa_logs").glob("*.log"))
    assert len(logs) == 2, logs
    for log in logs:
        text = log.read_text()
        for attack in ("APGD-CE", "APGD-T", "FAB-T", "SQUARE"):
            assert f"robust accuracy after {attack}" in text, f"{attack} did not run ({log.name})"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", help="Directory with one subdirectory per replicate.")
    p.add_argument("--dataset-dir")
    p.add_argument("--out-dir", default="results/attacks")
    p.add_argument("--models", nargs="+", default=["lpc_lin_pen", "no_pen"])
    sel = p.add_mutually_exclusive_group()
    sel.add_argument("--lr-index", type=int, default=None)
    sel.add_argument("--all-lrs", action="store_true")
    p.add_argument("--eps", type=float, nargs="+", default=[4, 8], help="In /255 units.")
    p.add_argument("--scalings", nargs="+", default=["raw", "rescaled"], choices=["raw", "rescaled"])
    p.add_argument("--n-examples", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true", help="Tiny attack budgets (testing only).")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    if args.self_test:
        self_test(args)
        return
    if not (args.results_dir and args.dataset_dir):
        p.error("--results-dir and --dataset-dir are required")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    runs = select_runs(args.results_dir, args.models, args.lr_index, args.all_lrs)
    if not runs:
        raise SystemExit(f"no checkpoints selected under {args.results_dir}")
    dataset_name = ev.load_config(runs[0][0])["dataset"]["name"]
    x, y, input_dims, num_classes = ev.fixed_test_subset(dataset_name, args.dataset_dir, args.n_examples)
    mean, std = ev.dataset_mean_std(dataset_name, args.dataset_dir, cache_dir=args.out_dir)
    data = (x, y, input_dims, num_classes, mean, std, dataset_name)
    print(f"{dataset_name}: {len(runs)} checkpoints, {x.shape[0]} test images, eps={args.eps}/255")
    for rep_dir, run, model in runs:
        evaluate_run(rep_dir, run, model, data, args, device)


if __name__ == "__main__":
    main()
