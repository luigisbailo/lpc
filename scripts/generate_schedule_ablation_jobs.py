#!/usr/bin/env python3
"""
Submit the gamma-schedule ablation of Appendix C.3 (Table 9).

LPC (lin_pen + L2 penalty) at a fixed learning rate of 5e-4 on CIFAR-10 and
CIFAR-100, with
  - a single-regime schedule with one constant factor f in {1.25, 1.5, 1.75, 2, 2.25}
    (gamma <- f * gamma every 5 epochs from 1e-4 up to gamma_max = 1e6), 5 replicates;
  - the paper's two-regime schedule (configs/cifar10.yml / cifar100.yml unchanged),
    10 replicates on CIFAR-10 and 5 on CIFAR-100.
Everything else follows the paper protocol (1000 epochs, cosine LR decay from epoch 200).

Results: <results-dir>/schedule_<dataset>_factor_<f>/<k>/ and
<results-dir>/schedule_<dataset>_two_regime/<k>/; summarize them with
scripts/summarize_schedule_ablation.py. The jobs use the SLURM template of
scripts/generate_submit_slurm_jobs.py (adapt its site-specific settings).
"""
import argparse
from pathlib import Path

import yaml

from generate_submit_slurm_jobs import CPUS_PER_GPU, TEMPLATE_JOB, submit_slurm_jobs

REPO = Path(__file__).resolve().parents[1]
FACTORS = [1.25, 1.5, 1.75, 2.0, 2.25]
LR = 0.0005
BASE_CONFIGS = {"cifar10": REPO / "configs/cifar10.yml", "cifar100": REPO / "configs/cifar100.yml"}
TWO_REGIME_REPLICATES = {"cifar10": list(range(1, 11)), "cifar100": list(range(1, 6))}
DUAL_REGIME_KEYS = ["gamma_scheduler_factor_1", "gamma_scheduler_step_1", "gamma_max_exp_1",
                    "gamma_scheduler_factor_2", "gamma_scheduler_step_2", "gamma_max_exp_2",
                    "gamma_max_coeff_1", "gamma_max_coeff_2"]


def constant_factor_config(base: Path, dest: Path, factor: float) -> Path:
    """Copy of the base config with a single-regime schedule of constant factor."""
    cfg = yaml.safe_load(base.read_text())
    h = cfg["training"]["hypers"]
    for k in DUAL_REGIME_KEYS:  # without them the trainer uses the single-regime branch
        h.pop(k, None)
    h["gamma_scheduler_type"] = "exponential"
    h["gamma_scheduler_factor"] = factor
    h["gamma_scheduler_step"] = 5
    h["gamma_scheduler_init"] = 1
    h["gamma"] = 0.0001
    h["gamma_max_exp"] = 6
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return dest


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--hours', type=int, required=True)
    p.add_argument('--n-gpus', type=int, default=1)
    p.add_argument('--dataset-dir', required=True)
    p.add_argument('--results-dir', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--datasets', nargs='+', default=list(BASE_CONFIGS), choices=list(BASE_CONFIGS))
    p.add_argument('--factors', type=float, nargs='+', default=FACTORS)
    args = p.parse_args()

    config_dir = Path(args.output_dir) / "schedule_ablation_configs"
    common = dict(template=TEMPLATE_JOB, dataset_dir=args.dataset_dir, results_dir=args.results_dir,
                  output_dir=args.output_dir, lrs=[LR], variants=["lpc"], weight_decay=None,
                  hours=args.hours, n_gpus=args.n_gpus, n_cpus=CPUS_PER_GPU * args.n_gpus)
    for ds in args.datasets:
        for f in args.factors:
            cfg = constant_factor_config(BASE_CONFIGS[ds], config_dir / f"{ds}_factor_{f:g}.yml", f)
            submit_slurm_jobs(config=str(cfg), id_name=f"schedule_{ds}_factor_{f:g}",
                              replicates=[1, 2, 3, 4, 5], **common)
        submit_slurm_jobs(config=str(BASE_CONFIGS[ds]), id_name=f"schedule_{ds}_two_regime",
                          replicates=TWO_REGIME_REPLICATES[ds], **common)


if __name__ == '__main__':
    main()
