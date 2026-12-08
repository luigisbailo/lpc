#!/bin/bash
# Launch the TRADES adversarial-training runs of Table 5 (CIFAR-10): NoPen,
# squentropy and LPC, 5 replicates x 5 learning rates (the table reports
# lr = 1e-4, run index 0). Checkpoints are written every 50 epochs, so a
# resubmitted job resumes from the last one.
# Override defaults by exporting HOURS/GPUS/DATASET_DIR/RESULTS_DIR/OUTPUT_DIR before calling this script.

set -euo pipefail

HOURS=${HOURS:-24}
GPUS=${GPUS:-1}
CONFIG=${CONFIG:-configs/cifar10_trades.yml}
DATASET_DIR=${DATASET_DIR:-datasets}
RESULTS_DIR=${RESULTS_DIR:-results}
OUTPUT_DIR=${OUTPUT_DIR:-jobs_outputs}
ID_NAME=${ID_NAME:-trades_cifar10}

python scripts/generate_submit_slurm_jobs.py \
  --hours "${HOURS}" \
  --n-gpus "${GPUS}" \
  --config "${CONFIG}" \
  --id-name "${ID_NAME}" \
  --dataset-dir "${DATASET_DIR}" \
  --results-dir "${RESULTS_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --variants no_pen no_pen_squentropy lpc
