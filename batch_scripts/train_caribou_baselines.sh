#!/bin/bash -l
# V0 baselines (no Adaptive Sampler, no Inner-SIoU) on the 3-class Caribou dataset.
#   array task 0 -> Faster R-CNN    -> faster_rcnn_caribou/faster_rcnn_v0
#   array task 1 -> Standard DETR   -> detr_caribou/detr_v0
#   array task 2 -> D-FINE          -> dfine_caribou/dfine_v0
#   array task 3 -> Deformable DETR -> deformable_caribou/deformable_v0
#
# Settings match each architecture's existing Caribou runs (V1-V3), read from their checkpoints:
#   Faster R-CNN:    50 epochs,  batch 32, lr 1e-5, StepLR 40, eval every 5
#   Standard DETR:   400 epochs, batch 32, lr 1e-5, StepLR 40, eval every 10
#   D-FINE:          400 epochs, batch 16, lr 1e-5, StepLR 20, eval every 5
#   Deformable DETR: 150 epochs, batch 4,  lr 1e-5, StepLR 40, eval every 10
#
# Submit from the repo root:
#   sbatch batch_scripts/train_caribou_baselines.sh
# Logs:    batchlogs/caribou_baselines/train_<task>.out
# Results: metrics/<group>/<name>/evaluation_final_test/performance_summary.txt

#SBATCH --account=turbine
#SBATCH --partition=tier3
#SBATCH --job-name=caribou_v0
#SBATCH --array=0-3
#SBATCH --output=batchlogs/caribou_baselines/train_%a.out
#SBATCH --error=batchlogs/caribou_baselines/train_%a.err
#SBATCH --mail-type=ALL
#SBATCH --time=2-12:00:00
#SBATCH --mem=128g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=34
#SBATCH --gres=gpu:a100:1

source /home/hs7569/dsci601/bin/activate

export PYTHONPATH=$(pwd)
export PYTHONDONTWRITEBYTECODE=1

GROUPS_=("faster_rcnn_caribou" "detr_caribou"  "dfine_caribou" "deformable_caribou")
NAMES=("faster_rcnn_v0"        "detr_v0"       "dfine_v0"      "deformable_v0")
ARCHS=("faster_rcnn"           "standard_detr" "dfine"         "deformable_detr")
EPOCHS=(50                     400             400             150)
BATCH=(32                      32              16              4)
STEP=(40                       40              20              40)
EVAL=(5                        10              5               10)

i=${SLURM_ARRAY_TASK_ID:-0}

python3 modeling/detr/train_with_config.py \
  --config config/train_caribou.yaml \
  --group "${GROUPS_[$i]}" \
  --name "${NAMES[$i]}" \
  --arch "${ARCHS[$i]}" \
  --epochs "${EPOCHS[$i]}" \
  --batch-size "${BATCH[$i]}" \
  --step-size "${STEP[$i]}" \
  --eval-every "${EVAL[$i]}" \
  --resume
