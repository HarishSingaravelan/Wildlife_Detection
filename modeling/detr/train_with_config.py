"""
Train with an explicit config file and per-run overrides, without editing
config/config.yaml.

Uses the same trainer as ``modeling/detr/train_detr.py``. Output paths are
derived from ``--group`` and ``--name``:

    models/<group>/<name>.pth          (best model -> <name>_best.pth)
    checkpoints/<group>/<name>/        (epoch_N.pth every save_checkpoint_every)
    metrics/<group>/<name>/            (evaluation plots and summaries)

``--resume`` restarts from the latest checkpoints/<group>/<name>/epoch_N.pth,
so a job that hit its time limit can simply be resubmitted.

Example
-------
    python modeling/detr/train_with_config.py \
        --config config/train_deformable_caribou.yaml \
        --group deformable_caribou --name deformable_sampler \
        --adaptive-sampler --resume
"""

import argparse
import glob
import os
import re
import sys

import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from modeling.detr.train_detr import DETRTrainerWithAblations  # noqa: E402


# --arch value -> (config architecture, pretrained weights), as used in config/config.yaml
ARCHS = {
    "faster_rcnn": ("faster_rcnn", "resnet50_fpn"),
    "standard_detr": ("standard_detr", "facebook/detr-resnet-50"),
    "deformable_detr": ("deformable_detr", "SenseTime/deformable-detr"),
    "dfine": ("dfine", "ustc-community/dfine_x_coco"),
}


def latest_checkpoint(ckpt_dir):
    found = []
    for p in glob.glob(os.path.join(ckpt_dir, "epoch_*.pth")):
        m = re.search(r"epoch_(\d+)\.pth$", p)
        if m:
            found.append((int(m.group(1)), p))
    return max(found)[1] if found else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--group", required=True, help="output sub-folder, e.g. deformable_caribou")
    ap.add_argument("--name", required=True, help="run name, e.g. deformable_sampler")
    ap.add_argument("--adaptive-sampler", action="store_true")
    ap.add_argument("--inner-siou", action="store_true")
    ap.add_argument("--arch", choices=sorted(ARCHS), default=None, help="override model.architecture")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None, help="override training.learning_rate")
    ap.add_argument("--step-size", type=int, default=None, help="override training.scheduler_step_size")
    ap.add_argument("--eval-every", type=int, default=None, help="override training.eval_every_n_epochs")
    ap.add_argument("--resume", action="store_true", help="resume from the latest epoch checkpoint if one exists")
    args = ap.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    config.setdefault("ablations", {})
    config["ablations"]["use_adaptive_sampler"] = args.adaptive_sampler
    config["ablations"]["use_inner_siou"] = args.inner_siou

    training = config["training"]
    training["output_model_path"] = f"models/{args.group}/{args.name}.pth"
    training["checkpoint_dir"] = f"checkpoints/{args.group}/{args.name}/"
    config["evaluation"]["plots_dir"] = f"metrics/{args.group}/{args.name}/"
    if args.arch:
        config["model"]["architecture"], config["model"]["pretrained_model"] = ARCHS[args.arch]
    for key, val in (("num_epochs", args.epochs), ("batch_size", args.batch_size), ("learning_rate", args.lr),
                     ("scheduler_step_size", args.step_size), ("eval_every_n_epochs", args.eval_every)):
        if val is not None:
            training[key] = val

    training["resume_checkpoint"] = latest_checkpoint(training["checkpoint_dir"]) if args.resume else None
    # Keep the checkpoint's learning rates on resume so the StepLR schedule is not restarted.
    training["reset_lr_on_resume"] = False

    print("=" * 70)
    print(f"RUN {args.group}/{args.name}")
    print(f"  Config           : {args.config}")
    print(f"  Architecture     : {config['model']['architecture']} ({config['model']['pretrained_model']})")
    print(f"  Sampler / Inner  : {args.adaptive_sampler} / {args.inner_siou}")
    print(f"  Epochs           : {training['num_epochs']}")
    print(f"  Batch / LR       : {training['batch_size']} / {training['learning_rate']}")
    print(f"  LR step / eval   : {training['scheduler_step_size']} / {training['eval_every_n_epochs']}")
    print(f"  Resume from      : {training['resume_checkpoint']}")
    print("=" * 70, flush=True)

    trainer = DETRTrainerWithAblations(config)
    trainer.train()
    print("\n✅ Done!", flush=True)


if __name__ == "__main__":
    main()
