"""Explicit checkpoint loading, with visible reports for legacy partial migration."""

from pathlib import Path
import json
import torch
from opendet.modeling.backbones.hgnetv2 import HGNetV2
from tools.data.crop_augmentation import CropAugmentation


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if "tasks" in config["model"] or not isinstance(config["train"], dict):
        raise ValueError(
            "Use the single-head config with one train ann_file and img_prefix"
        )
    if config["image_size"] % 32 or config["image_size"] < 32:
        raise ValueError("image_size must be a positive multiple of 32")
    if config.get("batch_size", 1) < 1 or config.get("epochs", 1) < 1:
        raise ValueError("batch_size and epochs must be positive")
    if "crop_augmentation" in config:
        policy = CropAugmentation(config["crop_augmentation"])
        if policy.enabled and not config.get("augment", True):
            raise ValueError(
                "crop_augmentation requires augment=true in training config")
    return config


def load_weights(model, path, backbone_only=False, strict=False):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    destination = model.backbone if backbone_only else model
    if backbone_only and isinstance(destination, HGNetV2):
        # A partial prefix/shape match is unsafe for a new backbone. Use the
        # complete, pruned state exported by prepare_backbone.py.
        strict = True
        if checkpoint.get("backbone", destination.name) != destination.name:
            raise ValueError(
                f"Backbone checkpoint does not match {destination.name}")
        if "deformable" in checkpoint and checkpoint[
                "deformable"] != destination.deformable:
            raise ValueError(
                "Backbone DCNv2 setting differs; use prepare_backbone.py with matching --deformable"
            )
    current = destination.state_dict()
    loaded, skipped = {}, []
    for name, value in state.items():
        # Strip exact leading prefixes without Python 3.9's str.removeprefix.
        if name.startswith("module."):
            name = name[len("module."):]
        if backbone_only and name.startswith("backbone."):
            name = name[len("backbone."):]
        if name in current and hasattr(
                value, "shape") and current[name].shape == value.shape:
            loaded[name] = value
        else:
            skipped.append(name)
    # Basis and unused framework modules never migrate implicitly.
    missing = sorted(set(current) - set(loaded))
    report = {"loaded": len(loaded), "missing": missing, "skipped": skipped}
    if not loaded or (strict and (missing or skipped)):
        raise ValueError(f"Checkpoint is incompatible: {json.dumps(report)}")
    destination.load_state_dict(loaded, strict=False)
    print(json.dumps(report, ensure_ascii=False))
    return report
