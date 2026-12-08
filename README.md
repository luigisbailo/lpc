# Latent Point Collapse (LPC)

Latent Point Collapse (LPC) is the official implementation accompanying the paper *Latent Point Collapse on a Low Dimensional Embedding in Deep Neural Network Classifiers* (Transactions on Machine Learning Research, 2026; [OpenReview](https://openreview.net/forum?id=h0IFTvq5Uj)). The package provides the training code, configuration files and evaluation scripts used for the results reported in the paper on CIFAR-10, CIFAR-100 and ImageNet; see [Reproducing the paper's results](#reproducing-the-papers-results).

## Abstract
The topological properties of latent representations play a critical role in determining the performance of deep neural network classifiers. In particular, the emergence of well-separated class embeddings in the latent space has been shown to improve both generalization and robustness. In this paper, we propose a method to force the collapse of latent representations belonging to the same class into a single point, which enhances class separability in the latent space while confining network outputs to a bounded range.
We demonstrate that this phenomenon, which we call *latent point collapse* (LPC), is induced by adding a strong L<sub>2</sub> penalty on the penultimate-layer representations and arises from the interplay between the L<sub>2</sub> penalty and the cross-entropy loss.
We note that the added penalty makes the loss strongly convex with respect to the penultimate representations, and that increasing its strength tightens the confinement and reduces the within-class spread of the representations.
In addition, we show the practical utility of applying this compressing loss term to the latent representations of a low-dimensional linear penultimate layer.
LPC can be viewed as a stronger manifestation of *neural collapse* (NC): while NC only requires within-class representations to converge around their class means relative to between-class separation, LPC enforces absolute convergence to single points near the origin, yielding more pronounced improvements in robustness and generalization and removing the over-confidence of cross-entropy training.

## Installation

```bash
git clone https://github.com/luigisbailo/lpc
cd lpc
pip install -e .                  # the lpc package and its dependencies
pip install -e ".[attacks]"       # adds AutoAttack, for scripts/eval_autoattack.py
pip install -e ".[notebook]"      # adds matplotlib, seaborn and Jupyter, for notebooks/lpc_demo.ipynb
```

The package requires Python 3.10 or later. Training requires Linux x86_64 with CUDA GPUs (`scripts/main.py` uses the NCCL backend). `faiss-gpu` is installed only on Linux x86_64 and is used only for the entropy estimate of representations wider than 512 dimensions; without a GPU, or without FAISS, that estimate runs on the CPU (FAISS or scikit-learn) with the same Euclidean distances. The SLURM job templates activate a conda environment named `lpc`; install the package there.

## Repository structure

**Core package (`lpc/`)**
- `networks.py` – ResNet (CIFAR) and WideResNet (ImageNet) backbones with an optional linear or nonlinear penultimate layer.
- `trainer.py` – Training loop with learning-rate and γ scheduling, evaluation, metrics and checkpointing.
- `metrics.py` – Collapse diagnostics, entropy estimation, class-separation ratio, binary-encoding (GMM) metrics and input-gradient norms.
- `losses.py` – ArcFace, supervised contrastive and squentropy losses.
- `deepfool.py` – DeepFool attack used for the DeepFool score, adapted from [LTS4/DeepFool](https://github.com/LTS4/DeepFool) (see [License](#license)).
- `pgd.py` – L∞ PGD attack (DLR-type loss, cosine step schedule) used for the PGD results.
- `evaluation.py` – Helpers for the evaluation scripts: run selection, checkpoint loading, fixed test subsets.
- `utils.py` – Checkpoint I/O.

**Scripts, configurations and notebook**
- `scripts/main.py` – Training entry point: parses the config, prepares the datasets, builds the model and runs the trainer on one or more GPUs.
- `configs/*.yml` – Definitions (dataset, architecture, training hyperparameters) of the experiments listed under [Reproducing the paper's results](#reproducing-the-papers-results).
- `scripts/train_*.sh` – Bash wrappers that submit the CIFAR-10, CIFAR-100, ImageNet and TRADES sweeps of the paper.
- `scripts/*_jobs.py` – SLURM job generators for the experiment grids.
- `scripts/eval_*.py`, `extract_logits.py`, `calibration.py`, `theory_check.py` – Post-hoc evaluation of trained checkpoints (PGD, AutoAttack, calibration, theory check).
- `scripts/find_best_results.py`, `scripts/summarize_*.py` – Model selection and the tables of the paper.
- `notebooks/lpc_demo.ipynb` – Latent point collapse on a synthetic dataset and MNIST (Figure 1).

**Execution flow**
1. **Configure** – Pick an experiment configuration from `configs/` (e.g., `cifar10.yml`).
2. **Launch** – Start training with `torchrun scripts/main.py`, passing the learning rate and the model flags.
3. **Initialize** – The main script loads the data, instantiates the backbone and initializes the process group; on more than one GPU, the trainer wraps the model in `DistributedDataParallel`.
4. **Train** – The trainer runs the loop with the γ schedule of the LPC penalty, logs the metrics and saves checkpoints to the results directory.
5. **Evaluate** – Collapse metrics and accuracy statistics are written to pickle files for downstream analysis and visualization.

## Configuration files
Every configuration under `configs/` has the same three sections. `configs/cifar10.yml`:

```yaml
dataset:
    name: CIFAR10

architecture:
    backbone: ResNet
    backbone_model: 18
    hypers:
        nodes_head: []
        penultimate_nodes: 64
        penultimate_nodes_wide: 128
        penultimate_nodes_narrow: 32
        activation: SiLU


training:
    hypers:
        batch_size: 128
        train_epochs: 1000
        total_epochs: 1000
        logging: 50
        gamma_scheduler_factor_1: 2
        gamma_scheduler_step_1: 5
        gamma_max_exp_1: 3
        gamma_scheduler_factor_2: 1.25
        gamma_scheduler_step_2: 5
        gamma_max_exp_2: 6
        gamma_scheduler_init: 1
        gamma: 0.0001
        lr_scheduler_start: 200
        lr_min: 0.00000001
        optimizer: AdamW
        weight_decay: 0.0005
        convergence_thres: 0.999
```

- `dataset.name` is a `torchvision.datasets` class. CIFAR datasets are downloaded automatically; ImageNet must be prepared beforehand (see [ImageNet](#imagenet)).
- `architecture.backbone` is a class of `lpc/networks.py` (`ResNet` or `WideResNet`), and `backbone_model` its depth (`18`, `50`) or depth and width (`50-2`). `penultimate_nodes` is the width of the penultimate layer; `--penultimate-nodes wide` or `narrow` uses `penultimate_nodes_wide` or `penultimate_nodes_narrow` instead.
- `training.hypers` holds the optimization settings and the γ schedule. The configs define no learning rate: it is passed with `--lr` (required). `--weight-decay` overrides `weight_decay`; all other values come from the YAML file.

| Key (`training.hypers`) | Meaning |
| --- | --- |
| `batch_size` | Batch size per GPU. |
| `train_epochs`, `total_epochs` | Epochs per job and in total: a job trains at most `train_epochs` epochs, and the next job resumes from the checkpoint until `total_epochs` is reached. |
| `logging` | Evaluation and metric logging every `logging` epochs and at the last epoch of a job. |
| `gamma`, `gamma_scheduler_init` | Initial coefficient γ of the LPC penalty and the epoch from which the schedule increases it. |
| `gamma_scheduler_factor_1`, `gamma_scheduler_step_1`, `gamma_max_exp_1` | First regime: γ is multiplied by the factor every `step` epochs, up to 10<sup>`gamma_max_exp_1`</sup>. |
| `gamma_scheduler_factor_2`, `gamma_scheduler_step_2`, `gamma_max_exp_2` | Second regime, up to γ<sub>max</sub> = 10<sup>`gamma_max_exp_2`</sup>. The optional `gamma_max_coeff_1` and `gamma_max_coeff_2` (default 1) multiply the two limits (`cifar10_06.yml`, `cifar10_08.yml`, `cifar10_12.yml`, `cifar10_14.yml`). |
| `gamma_scheduler_factor`, `gamma_scheduler_step`, `gamma_max_exp` | Single-regime schedule, used when the `_1`/`_2` keys are absent: γ is multiplied by the factor every `step` epochs up to 10<sup>`gamma_max_exp`</sup> (`gamma_scheduler_type: exponential`). Only the schedule ablation uses it; `scripts/generate_schedule_ablation_jobs.py` writes these keys. |
| `lr_scheduler_start`, `lr_min` | Cosine decay of the learning rate from epoch `lr_scheduler_start` to `lr_min` at `total_epochs`; the output layer keeps the initial learning rate. |
| `warmup_factor`, `warmup_begin`, `warmup_end` | Linear learning-rate warm-up (ImageNet). |
| `epochs_accuracy` | Optional: print the accuracy on about 10,000 training samples per GPU and 10,000 test samples every `epochs_accuracy` epochs (ImageNet). |
| `optimizer`, `weight_decay` | `torch.optim` class and weight decay. |
| `convergence_thres` | Training accuracy that defines the terminal phase of training; the first evaluation epoch above it is stored as `convergence_epoch` (`False` if none). Every job detects it anew, so for a run split over several jobs the stored value is that of the last job. |
| `checkpoint_epochs` | Optional: also save the checkpoint every `checkpoint_epochs` epochs (TRADES). |
| `adv_*` | TRADES adversarial training (`configs/cifar10_trades.yml`). |

## Running training
Training is launched through `torchrun`, so the same command works for single- and multi-GPU runs. The required arguments are the config file, the learning rate, the dataset directory, the results directory and the architecture type.

Single-GPU example (LPC on CIFAR-10 at learning rate 10<sup>-4</sup>):

```bash
torchrun --nproc_per_node=1 scripts/main.py \
    --config configs/cifar10.yml \
    --lr 0.0001 \
    --dataset-dir /path/to/data \
    --results-dir runs/cifar10/1 \
    --architecture-type lin_pen \
    --l2-loss true \
    --sample 0
```

Multi-GPU example (4 GPUs on a single node):

```bash
torchrun --nproc_per_node=4 scripts/main.py \
    --config configs/cifar10.yml \
    --lr 0.0001 \
    --dataset-dir /path/to/data \
    --results-dir runs/cifar10_4gpus/1 \
    --architecture-type lin_pen \
    --l2-loss true \
    --scl false \
    --arcface false \
    --sample 0
```

`batch_size` is per GPU, so the second example trains with a global batch of 4 × 128 = 512; the paper's CIFAR runs used one GPU.

Every process downloads a missing CIFAR dataset, and simultaneous downloads into the same directory can fail. Before the first multi-GPU run or SLURM sweep on a new `--dataset-dir`, download the dataset once, e.g., with `python -c "from torchvision.datasets import CIFAR10; CIFAR10('/path/to/data', download=True)"` (`CIFAR100` likewise).

The evaluation scripts expect the layout written by the SLURM helpers: one directory `<experiment>/<k>/` per replicate, with a numeric `k` (the scripts take `--results-dir <experiment>`); run names ending in `_<learning-rate index>` (`--sample 0` above); and a copy of the YAML config next to the checkpoints (`cp configs/cifar10.yml runs/cifar10/1/` for the first example). `scripts/eval_*.py`, `extract_logits.py` and `theory_check.py` do not find runs without this layout.

The bash helpers submit the sweeps of the paper through SLURM:

```bash
bash scripts/train_cifar10.sh
bash scripts/train_cifar100.sh
bash scripts/train_imagenet.sh
```

Export environment variables such as `DATASET_DIR`, `RESULTS_DIR`, `OUTPUT_DIR`, `HOURS` or `GPUS` before running these helpers to override the defaults; `scripts/train_imagenet.sh` requires `DATASET_DIR`.

> **Note:** the generated SLURM scripts assume the software stack and scheduler configuration of the cluster used for the paper (`module load python`, `conda activate lpc`, A100 GPUs, NCCL settings). Adapt the templates in `scripts/generate_submit_slurm_jobs.py` and `scripts/imagenet_generate_submit_slurm_jobs.py` to your environment before submitting jobs.

### ImageNet

- `--dataset-dir` must have the layout that `torchvision.datasets.ImageNet` reads: the devkit archive `ILSVRC2012_devkit_t12.tar.gz` (or the `meta.bin` that torchvision builds from it) and the folders `train/` and `val/` with one subfolder per class. torchvision can create the folders from the original archives `ILSVRC2012_img_train.tar` and `ILSVRC2012_img_val.tar` in the same directory.
- `configs/imagenet.yml` trains `train_epochs: 10` of the `total_epochs: 200` epochs per job. After all jobs submitted by `bash scripts/train_imagenet.sh` have finished, run the script again: every job resumes from its checkpoint. Repeat until every run directory contains `training_completed_<run>.flag` (20 submissions); finished runs exit without training. Do not resubmit while jobs are still queued or running: two jobs of the same run would overwrite each other's checkpoint and results.
- `batch_size: 64` is per GPU. `scripts/train_imagenet.sh` uses 2 GPUs (global batch 128), as in the paper's runs.
- The learning rate warms up linearly over the first 5 epochs (see [Implementation notes](#implementation-notes)).

### Command-line arguments

| Flag | Purpose |
| --- | --- |
| `--config` | Path to the YAML configuration file. |
| `--lr` | Learning rate (required; the configs define none). |
| `--weight-decay` | Override the weight decay of the YAML file (NoPenWD: 0.1). |
| `--dataset-dir` | Root directory of the datasets. CIFAR datasets are downloaded automatically; ImageNet must already be present. |
| `--results-dir` | Output directory for the checkpoint, the result pickle and the completion flag. Created if missing. |
| `--architecture-type` | `lin_pen` (linear penultimate layer), `nonlin_pen` (penultimate layer with activation) or `no_pen` (classifier on the backbone output). |
| `--l2-loss` | Add the LPC penalty on the penultimate representations. |
| `--scl` | Add the supervised contrastive loss on the backbone output. |
| `--squentropy` | Replace cross-entropy with squentropy. |
| `--arcface` | Replace the whole loss (cross-entropy, LPC penalty and supervised contrastive loss) with the ArcFace loss. |
| `--penultimate-nodes` | `wide` or `narrow`: use `penultimate_nodes_wide` or `penultimate_nodes_narrow` of the config. |
| `--sample` | Suffix of the run name; the job generators pass the learning-rate index. |

`--l2-loss`, `--scl`, `--squentropy` and `--arcface` take `true` or `false` (case insensitive; default `false`).

Behind the scenes `scripts/main.py`:
1. Loads the dataset with the training augmentations and the normalization (per-channel mean and standard deviation of the training set for CIFAR, the standard ImageNet statistics for ImageNet).
2. Builds the backbone with the requested penultimate layer; with more than one GPU, the trainer wraps it in `DistributedDataParallel`.
3. Instantiates the trainer, which runs the training loop, evaluates on the training and test sets every `logging` epochs and computes the metrics.
4. Saves the checkpoint and merges the new metrics into the run's pickle file in the results directory.

## Monitoring and outputs
The results directory contains, for every run (see [Model names](#model-names)):

- `checkpoint_<run-name>.pth.tar` — Model weights, optimizer and scheduler states, last epoch, γ and the epoch at which the second γ regime started. The trainer resumes from this checkpoint if it exists.
- `<run-name>.pkl` — All logged metrics; a resumed job appends its epochs to the existing ones.
- `training_completed_<run-name>.flag` — Written when the run reaches `total_epochs`.

The pickle file stores the logged metrics (the periodic accuracy of `epochs_accuracy` is only printed), including:

- training and test accuracy;
- collapse diagnostics on the training and test sets (Σ<sub>W</sub>, NC1, equinorm, equiangularity, maximal-angle deviation);
- mean representation norm, coefficients of variation and class-separation ratio R, and the binary-encoding (GMM) metrics of models with a linear penultimate layer;
- at the last epoch of each job: the DeepFool score, the average input-gradient norm on the training set and the entropy H on the test set.

## Resuming and continuing runs
Launching the same command again with an existing results directory resumes the run:

- The checkpoint is reloaded, together with the optimizer and scheduler states, γ and the start epoch of the second γ regime.
- The metrics of the new epochs are appended to the existing pickle.
- If the run already reached `total_epochs`, the script exits without training.

## Reproducing the paper's results

Every experiment has 5 replicates (10 for the two-regime control of the CIFAR-10 schedule ablation). Within each replicate, the learning rate with the best final test accuracy is selected: on CIFAR from 1e-4, 2e-4, 4e-4, 8e-4 and 1.6e-3 (learning-rate index *i* for 1e-4 · 2<sup>*i*</sup>), on ImageNet from 1e-4, 1e-3 and 5e-5 (indices 0, 1 and 2). Results are written to `results/<experiment>/<replicate>/`, with one pickle and one checkpoint per run and a copy of the training config per replicate. Except `scripts/summarize_schedule_ablation.py`, which lists and skips unfinished runs, the evaluation scripts do not skip them (`scripts/find_best_results.py` prints a warning for every run without `training_completed_<run>.flag`): run them only after all runs have finished.

### Model names

| Paper | `--variants` of the job generators | `scripts/main.py` flags | Run name |
| --- | --- | --- | --- |
| LPC | `lpc` | `--architecture-type lin_pen --l2-loss true` | `lpc_lin_pen` |
| LPC-Wide | `lpc_wide` | `--architecture-type lin_pen --l2-loss true --penultimate-nodes wide` | `wide_lpc_lin_pen` |
| LPC-Narrow | `lpc_narrow` | `--architecture-type lin_pen --l2-loss true --penultimate-nodes narrow` | `narrow_lpc_lin_pen` |
| LPC-SCL | `lpc_scl` | `--architecture-type lin_pen --l2-loss true --scl true` | `scl_lpc_lin_pen` |
| LPC-NoPen | `lpc_no_pen` | `--architecture-type no_pen --l2-loss true` | `lpc_no_pen` |
| LinPen | `lin_pen` | `--architecture-type lin_pen` | `lin_pen` |
| NonlinPen | `nonlin_pen` | `--architecture-type nonlin_pen` | `nonlin_pen` |
| NoPen | `no_pen` | `--architecture-type no_pen` | `no_pen` |
| NoPenWD | `no_pen` with `--weight-decay 0.1` | `--architecture-type no_pen --weight-decay 0.1` | `no_pen` (in `results/wd1_<dataset>`) |
| SCL | `no_pen_scl` | `--architecture-type no_pen --scl true` | `scl_no_pen` |
| ArcFace | `no_pen_arcface` | `--architecture-type no_pen --arcface true` | `arcface_no_pen` |
| Squentropy | `no_pen_squentropy` | `--architecture-type no_pen --squentropy true` | `squentropy_no_pen` |

The run name is followed by `_<learning-rate index>` (e.g., `lpc_lin_pen_0`). On ImageNet, the paper trains only LPC and NoPen.

### Training

```bash
bash scripts/train_cifar10.sh          # all CIFAR-10 models, and NoPenWD (results/wd1_cifar10)
bash scripts/train_cifar100.sh         # all CIFAR-100 models, and NoPenWD (results/wd1_cifar100)
bash scripts/train_imagenet.sh         # DATASET_DIR=/path/to/imagenet; repeat until all runs are complete (see ImageNet)
bash scripts/train_cifar10_trades.sh   # TRADES: NoPen, squentropy, LPC (results/trades_cifar10)
python scripts/generate_schedule_ablation_jobs.py --hours 10 --dataset-dir datasets \
    --results-dir results --output-dir jobs_outputs   # gamma-schedule ablation
```

Figure 2: LPC on CIFAR-10 at learning rate 10<sup>-4</sup> with γ<sub>max</sub> = 6×10<sup>5</sup>, 8×10<sup>5</sup>, 10<sup>6</sup>, 1.2×10<sup>6</sup> and 1.4×10<sup>6</sup>:

```bash
for c in cifar10_06 cifar10_08 cifar10 cifar10_12 cifar10_14; do
    python scripts/generate_submit_slurm_jobs.py --hours 10 --n-gpus 1 --config configs/$c.yml \
        --id-name gamma_scaling_$c --dataset-dir datasets --results-dir results \
        --output-dir jobs_outputs --variants lpc --lrs 0.0001
done
```

### Tables

**Tables 2, 3, 4 and 7 (Table 7: final-epoch neural-collapse metrics, Appendix C.1)**

```bash
python scripts/eval_pgd.py --results-dir results/cifar10 --dataset-dir datasets --epsilons 4/255,8/255,12/255
python scripts/eval_pgd.py --results-dir results/wd1_cifar10 --dataset-dir datasets --epsilons 4/255,8/255,12/255 --models no_pen
python scripts/eval_pgd.py --results-dir results/imagenet --dataset-dir /path/to/imagenet --epsilons 1/255,2/255
python scripts/find_best_results.py --results-dir results/cifar10 --output-dir results/cifar10
python scripts/find_best_results.py --results-dir results/wd1_cifar10 --output-dir results/wd1_cifar10
python scripts/summarize_results.py --best-results results/cifar10/best_results.pkl \
    --nopenwd-best-results results/wd1_cifar10/best_results.pkl
```
(likewise for `cifar100` with `wd1_cifar100`, and for `imagenet`). The trainer computes the collapse metrics, the class-separation ratio and the binary-encoding metrics at every evaluation, and the DeepFool score, the gradient norm and the entropy at the last epoch of each job; the tables use the final epoch.

**Table 5 (TRADES) and AutoAttack on the undefended models (Appendix B)**

```bash
python scripts/eval_autoattack.py --results-dir results/trades_cifar10 --dataset-dir datasets \
    --out-dir results/attacks/trades_cifar10 --lr-index 0 --eps 4 8 --models no_pen squentropy_no_pen lpc_lin_pen
python scripts/eval_pgd_fixed_subset.py --results-dir results/trades_cifar10 --dataset-dir datasets \
    --out-dir results/attacks/trades_cifar10 --lr-index 0 --eps 4 8
python scripts/summarize_attacks.py --out-dirs results/attacks/trades_cifar10 --lr-index 0

python scripts/eval_autoattack.py --results-dir results/cifar10 --dataset-dir datasets --out-dir results/attacks/cifar10 \
    --eps 4 8 --models lpc_lin_pen narrow_lpc_lin_pen lpc_no_pen no_pen scl_no_pen arcface_no_pen squentropy_no_pen
python scripts/eval_autoattack.py --results-dir results/wd1_cifar10 --dataset-dir datasets \
    --out-dir results/attacks/wd1_cifar10 --eps 4 8 --models no_pen
python scripts/summarize_attacks.py --out-dirs results/attacks/cifar10 results/attacks/wd1_cifar10

python scripts/eval_autoattack.py --results-dir results/cifar100 --dataset-dir datasets --out-dir results/attacks/cifar100 \
    --eps 4 8 --models lpc_lin_pen narrow_lpc_lin_pen lpc_no_pen no_pen scl_no_pen arcface_no_pen squentropy_no_pen
python scripts/eval_autoattack.py --results-dir results/wd1_cifar100 --dataset-dir datasets \
    --out-dir results/attacks/wd1_cifar100 --eps 4 8 --models no_pen
python scripts/summarize_attacks.py --out-dirs results/attacks/cifar100 results/attacks/wd1_cifar100
```
The clean accuracy of Table 5 is the final-epoch accuracy on the full test set, read from the run pickles; the robust accuracies use the fixed subset of the first 1000 test images.

**Table 6 (calibration; on ImageNet, the first 20 validation images of each class, 20,000 images)**

```bash
python scripts/extract_logits.py --results-dir results/cifar10 --dataset-dir datasets --out-dir results/calibration
python scripts/extract_logits.py --results-dir results/cifar100 --dataset-dir datasets --out-dir results/calibration
python scripts/extract_logits.py --results-dir results/imagenet --dataset-dir /path/to/imagenet --out-dir results/calibration
python scripts/calibration.py --logits-dir results/calibration
```

**Table 8 (theory check, Appendix C.2) and Table 9 (schedule ablation, Appendix C.3)**

```bash
python scripts/theory_check.py --results-dirs results/cifar10 results/cifar100 --dataset-dir datasets
python scripts/summarize_schedule_ablation.py --results-dir results
```

### What the release covers

- Tables 2–9: the commands above.
- Figure 1: `notebooks/lpc_demo.ipynb`.
- Figure 2: the training runs above; the analysis and plotting code is not included.
- Figure 4: the per-epoch training-set metrics of the CIFAR runs, stored in the pickles (`collapse_train`, `convergence_epoch`); the plotting code is not included.
- Figures 3 and 5: the γ<sub>max</sub> sweep (γ<sub>max</sub> from 10 to 10<sup>7</sup> on CIFAR-10 and CIFAR-100) is not included.

## Implementation notes

Implementation details behind the reported numbers:

- **WideResNet "50-2" (ImageNet).** `lpc/networks.py` applies the width factor 2 to both the bottleneck width and the block outputs: the bottleneck widths are 4× and the block outputs 2× those of ResNet-50, so the backbone output has 4096 dimensions and the model about 270 million parameters (torchvision's `wide_resnet50_2` widens only the bottlenecks: 2048 dimensions, 69 million parameters).
- **ImageNet training.** The learning rate warms up linearly from 0.1 · lr at epoch 0 to lr at epoch 5, so epochs 1–5 train at 0.28, 0.46, 0.64, 0.82 and 1.0 times lr (`warmup_*` in `configs/imagenet.yml`). Training images are augmented with `RandomResizedCrop(224)` (torchvision defaults) and horizontal flips; evaluation uses `Resize(256)` and `CenterCrop(224)`.
- **Batch size.** `batch_size` is per GPU. The CIFAR runs used one GPU (batch 128); the ImageNet runs used two GPUs with 64 images each (global batch 128).
- **Class grouping.** The class means (Σ<sub>W</sub>, NC1, equinorm, equiangularity, maximal-angle deviation) and the class-separation ratio R group the representations by predicted label, not by true label. The test-set collapse metrics use 5,000 random test samples; on ImageNet, the validation images of 100 random classes (fixed seed) that are predicted as one of these classes. On more than one GPU with more than 100,000 training samples (the paper's ImageNet runs), the training-set Σ<sub>W</sub>, NC1, equinorm, equiangularity and maximal-angle deviation use a random 20% of each predicted class on every GPU (fixed seed).
- **Class-separation ratio R.** The training-set R is computed on 10,000 random training samples (split evenly across GPUs), the test-set R on at most 10,000 test samples.
- **Entropy H.** Kozachenko–Leonenko estimate (k = 20) on 10,000 test representations (a random subset on ImageNet), standardized per dimension, divided by the dimension. The nearest-neighbor distances are Euclidean: scikit-learn's ball tree up to 512 dimensions, FAISS `IndexFlatL2` above (on the GPU if available, otherwise on the CPU; scikit-learn if FAISS is not installed).
- **Coefficient of variation (Table 2).** The CoV of the representation norms on the training set (`coeff_var_norm_train`); `coeff_var_abs_train` is the CoV of the absolute entries |z<sub>j</sub>|.
- **Binary encoding (Table 2).** One two-component Gaussian mixture per penultimate node, fit on 10,000 random training samples standardized per node.
- **Training-set metrics** are computed in evaluation mode on training images with the training augmentation. On more than one GPU, the batch-norm running statistics are not synchronized across GPUs: each GPU evaluates its share of the training set with its own statistics, while the checkpoint and the test-set metrics use those of the first GPU. On ImageNet, the average input-gradient norm uses 100,000 random training images.
- **DeepFool score.** Mean of ‖r‖/‖x‖ in normalized input space over 1000 random test images, misclassified ones included; overshoot 0.02, at most 50 iterations, candidate classes restricted to the 10 largest logits.
- **PGD.** The loss is a DLR variant that divides the logit margin by the full logit range (largest minus smallest logit) instead of by the difference between the largest and the third-largest logit. Of the 5 random restarts, PGD keeps for each image the one with the largest cross-entropy loss and evaluates robustness on it.
- **ArcFace.** The loss uses only the classifier weights, so the classifier bias keeps its initialization; the bias is included in the logits used for accuracy, calibration and all attacks. The margin grows from 0.1 to 0.5 (0.01 per epoch) and the scale from 16 to 64 (1 per epoch).
- **Seeds.** Replicates are not seeded: they differ in initialization and augmentation, and runs are not bit-reproducible. The order of the training samples is the same in every run: `DistributedSampler` uses its default seed and reshuffles every epoch.

## License

Apache License 2.0 (see [LICENSE](LICENSE)). `lpc/deepfool.py` is adapted from [LTS4/DeepFool](https://github.com/LTS4/DeepFool), whose repository carries no license; the Apache License of this repository does not apply to that file.

## Citation
If you use LPC in academic work, please cite:

```bibtex
@article{sbailo2026latent,
  title   = {Latent Point Collapse on a Low Dimensional Embedding in Deep Neural Network Classifiers},
  author  = {Luigi Sbail{\`o} and Luca M. Ghiringhelli},
  journal = {Transactions on Machine Learning Research},
  year    = {2026},
  url     = {https://openreview.net/forum?id=h0IFTvq5Uj}
}
```
