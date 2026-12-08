#!/bin/bash
# Launch the ImageNet training sweep used in the LPC paper (LPC and NoPen,
# 3 learning rates, 5 replicates).
# Each job trains train_epochs (10) of the total_epochs (200) set in
# configs/imagenet.yml and saves a checkpoint; the next job of the same run resumes
# from it. Re-run this script after all previously submitted jobs have finished,
# until every run directory contains training_completed_<run>.flag (20 rounds);
# completed runs exit without training. Do not re-run while jobs are still queued
# or running: two jobs of the same run would overwrite each other's checkpoint.
# DATASET_DIR (the ImageNet root read by torchvision.datasets.ImageNet) is required.
# Override the other defaults by exporting HOURS/GPUS/RESULTS_DIR/OUTPUT_DIR before invoking.
# batch_size in configs/imagenet.yml is per GPU: the global batch size is batch_size x GPUS.

set -euo pipefail

HOURS=${HOURS:-20}
GPUS=${GPUS:-2}
CONFIG=${CONFIG:-configs/imagenet.yml}
DATASET_DIR=${DATASET_DIR:?export DATASET_DIR=<ImageNet root for torchvision.datasets.ImageNet: train/, val/ and ILSVRC2012_devkit_t12.tar.gz or meta.bin>}
RESULTS_DIR=${RESULTS_DIR:-results}
OUTPUT_DIR=${OUTPUT_DIR:-jobs_outputs}
ID_NAME=${ID_NAME:-imagenet}

python scripts/imagenet_generate_submit_slurm_jobs.py \
  --hours "${HOURS}" \
  --n-gpus "${GPUS}" \
  --config "${CONFIG}" \
  --id-name "${ID_NAME}" \
  --dataset-dir "${DATASET_DIR}" \
  --results-dir "${RESULTS_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --skip-directory-prompt
