#!/bin/bash -l
# SAHI Turbine runs that replace results trained on the older full-image split.
#   array task 0 -> Standard DETR V3 (Sampler + Inner-SIoU) -> detr/detr_sampler_inner_sahi
#   array task 1 -> D-FINE V1 (Sampler only)                -> dfine/dfine_sampler_sahi
#   array task 2 -> D-FINE V3 (Sampler + Inner-SIoU)        -> dfine/dfine_sampler_inner_sahi
#
# Settings match the existing SAHI runs of the same architecture:
#   Standard DETR: 400 epochs, batch 16, lr 1e-5, StepLR 40, eval every 5 (as detr/detr_adaptive, detr/detr_inner)
#   D-FINE:        200 epochs, batch 16, lr 1e-5, StepLR 40, eval every 5 (same for V1 and V3)
#
# Submit from the repo root:
#   sbatch batch_scripts/train_turbine_sahi_reruns.sh
# Resuming after a timeout: sbatch --array=<task> batch_scripts/train_turbine_sahi_reruns.sh
# (train_with_config.py keeps the checkpoint LRs on resume, so the StepLR schedule continues.)
#
# Estimated time: DETR ~5 days (detr/detr_adaptive took ~5 days), D-FINE ~5-6 days.
# Logs:    batchlogs/turbine_sahi_reruns/train_<task>.out
# Results: metrics/<group>/<name>/evaluation_final_test/performance_summary.txt

#SBATCH --account=turbine
#SBATCH --partition=tier3
#SBATCH --job-name=turbine_reruns
#SBATCH --array=0-2
#SBATCH --output=batchlogs/turbine_sahi_reruns/train_%a.out
#SBATCH --error=batchlogs/turbine_sahi_reruns/train_%a.err
#SBATCH --mail-type=ALL
#SBATCH --time=7-10:00:00   # must end before the 17 Dec 08:00 maintenance window
#SBATCH --mem=256g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=34
#SBATCH --gres=gpu:a100:1

source /home/hs7569/dsci601/bin/activate

export PYTHONPATH=$(pwd)
export PYTHONDONTWRITEBYTECODE=1

GROUPS_=("detr"                    "dfine"             "dfine")
NAMES=("detr_sampler_inner_sahi"   "dfine_sampler_sahi" "dfine_sampler_inner_sahi")
ARCHS=("standard_detr"             "dfine"             "dfine")
EPOCHS=(400                        200                 200)
FLAGS=("--adaptive-sampler --inner-siou" "--adaptive-sampler" "--adaptive-sampler --inner-siou")

i=${SLURM_ARRAY_TASK_ID:-0}

python3 modeling/detr/train_with_config.py \
  --config config/train_turbine_sahi.yaml \
  --group "${GROUPS_[$i]}" \
  --name "${NAMES[$i]}" \
  --arch "${ARCHS[$i]}" \
  --epochs "${EPOCHS[$i]}" \
  --batch-size 16 \
  --step-size 40 \
  --eval-every 5 \
  ${FLAGS[$i]} \
  --resume
