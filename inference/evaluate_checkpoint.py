"""
Test-set evaluation of an already-trained checkpoint, without retraining.

Runs exactly the same "Final evaluation on test set" step as
``modeling/detr/train_detr.py`` (same DETREvaluator, same logging), so the
output, i.e. the ``[PARSE_EVAL_JSON] {"split": "Final_Test", ...}`` line and
``<plots_dir>/evaluation_final_test/performance_summary.txt``, is directly
comparable with the runs that finished training.

It works by building the normal trainer with ``num_epochs = 0``: the training
loop is skipped and the trainer goes straight to its final test evaluation,
which loads ``output_model_path`` with ``.pth`` replaced by ``_best.pth``.

Usage
-----
    python inference/evaluate_checkpoint.py \
        --config config/eval_deformable_turbine.yaml \
        --checkpoint models/deformable/deformable_sampler_best.pth \
        --plots-dir metrics/deformable/deformable_sampler/ \
        --adaptive-sampler

Note: the reported "epoch" in the Final_Test JSON is 0 (= num_epochs), not the
epoch at which the checkpoint was saved.
"""

import argparse
import os
import sys

import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from modeling.detr.train_detr import DETRTrainerWithAblations  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="YAML config describing the dataset and architecture")
    ap.add_argument("--checkpoint", required=True, help="best-model state dict, must end in '_best.pth'")
    ap.add_argument("--plots-dir", required=True, help="metrics folder; results go to <plots-dir>/evaluation_final_test/")
    ap.add_argument("--adaptive-sampler", action="store_true", help="run was trained with the Adaptive Sampler")
    ap.add_argument("--inner-siou", action="store_true", help="run was trained with Inner-SIoU")
    ap.add_argument("--batch-size", type=int, default=None)
    args = ap.parse_args()

    if not args.checkpoint.endswith("_best.pth"):
        sys.exit("--checkpoint must end in '_best.pth' (the trainer derives it from output_model_path)")
    if not os.path.isfile(args.checkpoint):
        sys.exit(f"checkpoint not found: {args.checkpoint}")

    with open(args.config) as f:
        config = yaml.safe_load(f)

    config.setdefault("ablations", {})
    config["ablations"]["use_adaptive_sampler"] = args.adaptive_sampler
    config["ablations"]["use_inner_siou"] = args.inner_siou

    training = config["training"]
    training["num_epochs"] = 0                 # skip training, go straight to final test
    training["resume_checkpoint"] = None
    training["output_model_path"] = args.checkpoint[: -len("_best.pth")] + ".pth"
    if args.batch_size:
        training["batch_size"] = args.batch_size

    config["evaluation"]["plots_dir"] = args.plots_dir.rstrip("/") + "/"

    print("=" * 70)
    print("TEST-ONLY EVALUATION OF EXISTING CHECKPOINT")
    print(f"  Checkpoint       : {args.checkpoint}")
    print(f"  Architecture     : {config['model']['architecture']}")
    print(f"  Adaptive Sampler : {args.adaptive_sampler}")
    print(f"  Inner-SIoU       : {args.inner_siou}")
    print(f"  Test annotations : {config['data']['test_ann_file']}")
    print(f"  Output           : {config['evaluation']['plots_dir']}evaluation_final_test/")
    print("=" * 70, flush=True)

    trainer = DETRTrainerWithAblations(config)
    trainer.current_epoch = 0
    trainer.train()
    print("\n✅ Done!", flush=True)


if __name__ == "__main__":
    main()
