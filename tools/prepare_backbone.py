"""Download/convert HGNetv2 pretraining once, before starting torchrun."""

import os
import sys

sys.path.insert(0,
                os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
import hashlib
import json
from pathlib import Path

import torch

from opendet.modeling.backbones.hgnetv2 import (HGNET_MODELS, HGNetV2,
                                                create_hgnet_features)


def export_backbone(name,
                    output,
                    checkpoint=None,
                    *,
                    deformable=False,
                    seed=42):
    output = Path(output)
    if output.exists():
        raise FileExistsError(
            f"Refusing to overwrite {output}; choose a new output path")
    if checkpoint is not None and not Path(checkpoint).is_file():
        raise FileNotFoundError(checkpoint)
    if deformable and name != "hgnetv2_b4":
        raise ValueError("--deformable requires --backbone hgnetv2_b4")
    features = create_hgnet_features(name,
                                     pretrained=True,
                                     checkpoint=checkpoint)
    # All ranks subsequently load the same complete state, including the new
    # residual adapters. Their random weights are reproducible and NOT pretrained.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        backbone = HGNetV2(name, deformable=deformable)
    backbone.features.load_state_dict(features.state_dict(), strict=True)
    state = {key: value.cpu() for key, value in backbone.state_dict().items()}
    backbone.load_state_dict(state, strict=True)
    import timm
    source = HGNET_MODELS[name][0]
    metadata = {
        "format": "openocrv2-det-backbone",
        "backbone": name,
        "source_model": source,
        "source_checkpoint":
        str(Path(checkpoint).resolve()) if checkpoint else None,
        "timm_version": str(timm.__version__),
        "torch_version": str(torch.__version__),
        "feature_stride": 16,
        "feature_channels": backbone.out_channels,
        "parameters": sum(p.numel() for p in backbone.parameters()),
        "deformable": deformable,
    }
    if deformable:
        metadata["dcn_initialization"] = {
            "type": "zero_residual",
            "seed": seed,
            "pretrained": False,
            "stages": [2, 3],
            "strides": [8, 16],
            "bottleneck_channels": [128, 256],
            "kernel_size": 3,
            "deform_groups": 2,
        }
    if checkpoint:
        digest = hashlib.sha256()
        with open(checkpoint, "rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        metadata["source_sha256"] = digest.hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    try:
        torch.save({**metadata, "model": state}, temporary)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(
        json.dumps(
            {
                **metadata, "output": str(output.resolve()),
                "loaded_tensors": len(state)
            },
            ensure_ascii=False,
            indent=2))
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone",
                        choices=HGNET_MODELS,
                        default="hgnetv2_b2")
    parser.add_argument(
        "--output", help="Defaults to weights/<backbone>[_dcn]_ssld_stage2.pt")
    parser.add_argument(
        "--checkpoint",
        help="Offline full timm classification .safetensors/.pth")
    parser.add_argument("--deformable",
                        action="store_true",
                        help="Add identity-initialized B4 DCNv2 adapters")
    parser.add_argument("--seed",
                        type=int,
                        default=42,
                        help="Initialization seed for new DCNv2 adapters")
    args = parser.parse_args()
    suffix = "_dcn" if args.deformable else ""
    export_backbone(args.backbone,
                    args.output
                    or f"weights/{args.backbone}{suffix}_ssld_stage2.pt",
                    args.checkpoint,
                    deformable=args.deformable,
                    seed=args.seed)


if __name__ == "__main__":
    main()
