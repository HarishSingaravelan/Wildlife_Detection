#!/bin/bash -l
# Deformable DETR ablations on the 3-class Caribou dataset (150 epochs each).
#   array task 0 -> Variant 1 (Adaptive Sampler only)   -> deformable_sampler
#   array task 1 -> Variant 2 (Inner-SIoU only)          -> deformable_inner
#   array task 2 -> Variant 3 (Sampler + Inner-SIoU)     -> deformable_sampler_inner
#
# Submit from the repo root:
#   sbatch batch_scripts/train_deformable_caribou.sh
# If a task hits the time limit, resubmit just that task (it resumes from its last checkpoint):
#   sbatch --array=<task> batch_scripts/train_deformable_caribou.sh
#
# Estimated time: ~1,065 steps/epoch at ~1.9 steps/s  ->  ~9-10 min/epoch  ->  ~24-26 h per run.
# Logs:    batchlogs/deformable_caribou/<task>.out
# Results: "[PARSE_EVAL_JSON] {"split": "Final_Test", ...}" at the end of each log,
#          metrics/deformable_caribou/<name>/evaluation_final_test/performance_summary.txt

#SBATCH --account=turbine
#SBATCH --partition=tier3
#SBATCH --job-name=deform_caribou
#SBATCH --array=0-2
#SBATCH --output=batchlogs/deformable_caribou/train_%a.out
#SBATCH --error=batchlogs/deformable_caribou/train_%a.err
#SBATCH --mail-type=ALL
#SBATCH --time=2-00:00:00
#SBATCH --mem=128g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=34
#SBATCH --gres=gpu:a100:1

source /home/hs7569/dsci601/bin/activate

export PYTHONPATH=$(pwd)
export PYTHONDONTWRITEBYTECODE=1

NAMES=("deformable_sampler" "deformable_inner" "deformable_sampler_inner")
FLAGS=("--adaptive-sampler" "--inner-siou" "--adaptive-sampler --inner-siou")

i=${SLURM_ARRAY_TASK_ID:-0}

python3 modeling/detr/train_with_config.py \
  --config config/train_deformable_caribou.yaml \
  --group deformable_caribou \
  --name "${NAMES[$i]}" \
  ${FLAGS[$i]} \
  --resume
