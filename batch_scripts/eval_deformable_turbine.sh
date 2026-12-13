#!/bin/bash -l
# Test-set evaluation (no training) of the two Deformable DETR Turbine checkpoints.
#   array task 0 -> Variant 1 (Adaptive Sampler only)   models/deformable/deformable_sampler_best.pth
#   array task 1 -> Variant 3 (Sampler + Inner-SIoU)     models/deformable/detr_adaptive_sampler_best.pth
#
# Submit from the repo root:
#   sbatch batch_scripts/eval_deformable_turbine.sh
# Logs:    batchlogs/deformable/eval_turbine_<task>.out / .err
# Results: metrics/deformable/<run>/evaluation_final_test/performance_summary.txt
#          and the "[PARSE_EVAL_JSON] {"split": "Final_Test", ...}" line in the log.

#SBATCH --account=turbine
#SBATCH --partition=debug
#SBATCH --job-name=eval_deformable
#SBATCH --array=0-1
#SBATCH --output=batchlogs/deformable/eval_turbine_%a.out
#SBATCH --error=batchlogs/deformable/eval_turbine_%a.err
#SBATCH --mail-type=ALL
#SBATCH --time=0-08:00:00
#SBATCH --mem=128g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=34
#SBATCH --gres=gpu:a100:1

source /home/hs7569/dsci601/bin/activate

export PYTHONPATH=$(pwd)
export PYTHONDONTWRITEBYTECODE=1

CHECKPOINTS=(
  "models/deformable/deformable_sampler_best.pth"
  "models/deformable/detr_adaptive_sampler_best.pth"
)
PLOTS_DIRS=(
  "metrics/deformable/deformable_sampler/"
  "metrics/deformable/detr_adaptive_sampler/"
)
FLAGS=(
  "--adaptive-sampler"
  "--adaptive-sampler --inner-siou"
)

i=${SLURM_ARRAY_TASK_ID:-0}

python3 inference/evaluate_checkpoint.py \
  --config config/eval_deformable_turbine.yaml \
  --checkpoint "${CHECKPOINTS[$i]}" \
  --plots-dir "${PLOTS_DIRS[$i]}" \
  ${FLAGS[$i]}
