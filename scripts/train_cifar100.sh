#!/bin/bash
# Launch the CIFAR-100 training sweeps used in the paper:
#   - all model variants (including squentropy), 5 replicates x 5 learning rates;
#   - NoPenWD: the NoPen architecture with weight decay 0.1 (results under wd1_${ID_NAME}).
# Override defaults by exporting HOURS/GPUS/DATASET_DIR/RESULTS_DIR/OUTPUT_DIR before calling this script.

set -euo pipefail

HOURS=${HOURS:-10}
GPUS=${GPUS:-1}
CONFIG=${CONFIG:-configs/cifar100.yml}
DATASET_DIR=${DATASET_DIR:-datasets}
RESULTS_DIR=${RESULTS_DIR:-results}
OUTPUT_DIR=${OUTPUT_DIR:-jobs_outputs}
ID_NAME=${ID_NAME:-cifar100}

python scripts/generate_submit_slurm_jobs.py \
  --hours "${HOURS}" \
  --n-gpus "${GPUS}" \
  --config "${CONFIG}" \
  --id-name "${ID_NAME}" \
  --dataset-dir "${DATASET_DIR}" \
  --results-dir "${RESULTS_DIR}" \
  --output-dir "${OUTPUT_DIR}"

python scripts/generate_submit_slurm_jobs.py \
  --hours "${HOURS}" \
  --n-gpus "${GPUS}" \
  --config "${CONFIG}" \
  --id-name "wd1_${ID_NAME}" \
  --dataset-dir "${DATASET_DIR}" \
  --results-dir "${RESULTS_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --variants no_pen \
  --weight-decay 0.1
