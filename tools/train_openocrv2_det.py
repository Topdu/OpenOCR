"""Readable single-GPU/CPU or torchrun DDP training loop."""

import os
import sys

sys.path.insert(0,
                os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
import copy
import json
import math
import random
from datetime import datetime
from pathlib import Path
import time
import numpy as np
import torch
from torch.utils.data import DataLoader, ConcatDataset
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel
from opendet.losses.lra_loss import LRALoss
from opendet.modeling import build_model
from tools.data.parquet_text_dataset import ParquetTextDataset, TextDataset, collate
from tools.utils.basis import load_basis
from tools.utils.det_checkpoint import load_config, load_weights
from tools.utils.training_state import (capture_runtime, data_manifest,
                                        restore_runtime, save_checkpoint)

CHECKPOINT_FORMAT = "openocrv2-det-single-head-1"
LEGACY_CHECKPOINT_FORMATS = {"unitd-single-head-1"}


def is_compatible_checkpoint_format(fmt):
    return fmt == CHECKPOINT_FORMAT or fmt in LEGACY_CHECKPOINT_FORMATS


def build_architecture(model_config):
    """Map the training config to the opendet registry contract."""
    return {
        "Backbone": {
            "name": "HGNetV2",
            "variant": model_config.get("backbone", "hgnetv2_b4"),
            "deformable": model_config.get("deformable", True),
            "norm_eval": model_config.get("backbone_norm_eval", False),
        },
        "Neck": {
            "name": "LRAProjection",
            "out_channels": 256,
        },
        "Head": {
            "name": "LRAHead",
            "num_coefficients": model_config.get("num_coefficients", 14),
            "upsample": model_config.get("upsample", 4),
        },
    }


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def fmt_duration(seconds):
    """Compact human duration for logs: 45s / 12.3min / 8.4h / 2.1d."""
    if seconds is None:
        return None
    seconds = max(0.0, float(seconds))
    if seconds < 90:
        return f"{seconds:.0f}s"
    minutes = seconds / 60
    if minutes < 90:
        return f"{minutes:.1f}min"
    hours = minutes / 60
    if hours < 36:
        return f"{hours:.1f}h"
    return f"{hours / 24:.1f}d"


def learning_rate(config, step, steps_per_epoch):
    total = config["epochs"] * steps_per_epoch
    progress = min(step / max(total, 1), 1)
    rate = (config["lr"] - config.get("min_lr", 1e-7)) * (
        1 - progress)**0.9 + config.get("min_lr", 1e-7)
    warmup = config.get("warmup_steps", 500)
    if step < warmup:
        rate *= 0.001 + 0.999 * step / warmup
    return rate


@torch.no_grad()
def update_ema(ema, model, step, momentum=0.0001):
    # Same exponential momentum formula as the supplied ExpMomentumEMAHook.
    coefficient = (1 - momentum) * math.exp(-(step + 1) / 8000) + momentum
    source = model.state_dict()
    for name, tensor in ema.state_dict().items():
        if tensor.is_floating_point():
            tensor.lerp_(source[name], coefficient)
        else:
            tensor.copy_(source[name])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",
                        default="configs/det/openocrv2/openocrv2_det.json")
    parser.add_argument("--data-root", default=".")
    parser.add_argument(
        "--basis", help="Original eigenanchor npz; overrides the JSON path")
    parser.add_argument("--output", help="Override config['output']")
    parser.add_argument("--device",
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--workers",
        type=int,
        help="DataLoader workers per rank; overrides config['workers']")
    parser.add_argument(
        "--amp",
        action="store_true",
        default=None,
        help="Mixed precision; overrides config['amp']",
    )
    parser.add_argument(
        "--resume",
        help="Resume last.pt or step-*.pt, including mid-epoch progress")
    parser.add_argument(
        "--weights",
        help="Explicit partial migration of a legacy model checkpoint")
    parser.add_argument("--backbone-weights",
                        help="Explicit initialization of the backbone only")
    parser.add_argument(
        "--max-steps",
        type=int,
        help="Stop at this global step and save a resumable last.pt",
    )
    parser.add_argument(
        "--stop-after-epoch",
        type=int,
        help="Stop after this complete epoch, keeping last.pt resumable",
    )
    args = parser.parse_args()
    if args.resume and (args.weights or args.backbone_weights):
        parser.error("--resume cannot be combined with initialization weights")
    config = load_config(args.config)
    save_interval = int(config.get("save_interval", 1000))
    keep_checkpoints = int(config.get("keep_checkpoints", 3))
    if save_interval < 0 or keep_checkpoints < 0:
        parser.error("save_interval and keep_checkpoints must be nonnegative")
    # Run settings live in the config JSON; matching CLI flags override it.
    # config["basis"] may be absolute (Path / absolute keeps the absolute one),
    # which makes --data-root unnecessary for the parquet pipeline.
    args.output = args.output or config.get("output", "output/det/openocrv2")
    if args.workers is None:
        args.workers = int(config.get("workers", 4))
    if args.amp is None:
        args.amp = bool(config.get("amp", False))
    if args.max_steps is None:
        args.max_steps = int(config.get("max_steps", 0) or 0)
    if args.stop_after_epoch is None:
        args.stop_after_epoch = int(config.get("stop_after_epoch", 0) or 0)
    checkpoint = torch.load(args.resume, map_location="cpu",
                            weights_only=True) if args.resume else None
    if checkpoint is not None and not is_compatible_checkpoint_format(
            checkpoint.get("format")):
        raise ValueError(
            "Resume requires a standalone OpenOCRv2-Det checkpoint")
    if checkpoint is not None and not checkpoint.get(
            "epoch_complete") and checkpoint.get("resume_version") != 2:
        raise ValueError(
            "Old step-limited checkpoints cannot resume mid-epoch")
    basis_path = args.basis or str(Path(args.data_root) / config["basis"])
    basis = load_basis(basis_path, config["model"].get("num_coefficients", 14))
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
    if world > 1:
        backend = "nccl" if device.type == "cuda" and os.name != "nt" else "gloo"
        torch.distributed.init_process_group(backend=backend)
    try:
        seed = config.get("seed", 42)
        seed_everything(seed)  # Same initial model on every DDP rank.
        model = build_model(build_architecture(config["model"])).to(device)
        prediction_stride = 16 // config["model"].get("upsample", 4)
        train_config = config["train"]
        if train_config.get("dataset") == "parquet":
            # Unified parquet shards (points-only labels), streamed.
            parquet_files = train_config.get("parquet_files") or []
            resolved = [
                pattern if Path(pattern).is_absolute() else str(
                    Path(args.data_root) / pattern)
                for pattern in parquet_files
            ]
            if checkpoint is not None and checkpoint.get("data_manifest"):
                resolved = [
                    entry["path"]
                    for entry in checkpoint["data_manifest"]["files"]
                ]
            dataset = ParquetTextDataset(
                resolved,
                basis,
                config["image_size"],
                prediction_stride,
                config.get("augment", True),
                repeat=config.get("repeat", 1),
                seed=seed,
                rank=rank,
                world=world,
                shuffle_buffer=train_config.get("shuffle_buffer", 2048),
                read_unit_row_groups=train_config.get("read_unit_row_groups",
                                                      16),
                batch_size=config["batch_size"],
                crop_augmentation=config.get("crop_augmentation"),
            )
            sampler = None
        else:
            dataset = TextDataset(
                Path(args.data_root) / train_config["ann_file"],
                Path(args.data_root) / train_config["img_prefix"],
                basis,
                config["image_size"],
                prediction_stride,
                config.get("augment", True),
                crop_augmentation=config.get("crop_augmentation"),
            )
            repeat = config.get("repeat", 1)
            if not isinstance(repeat, int) or repeat < 1:
                raise ValueError("repeat must be a positive integer")
            if repeat > 1:
                dataset = ConcatDataset([dataset] * repeat)
            sampler = (DistributedSampler(
                dataset, num_replicas=world, rank=rank, seed=seed)
                       if world > 1 else None)
        generator = torch.Generator()
        loader = DataLoader(
            dataset,
            batch_size=config["batch_size"],
            sampler=sampler,
            shuffle=sampler is None
            and not isinstance(dataset, ParquetTextDataset),
            num_workers=args.workers,
            collate_fn=collate,
            pin_memory=device.type == "cuda",
            worker_init_fn=seed_worker,
            generator=generator,
        )
        # Parquet workers emit full batches, including masked invalid/padded rows.
        if isinstance(dataset, ParquetTextDataset):
            steps_per_epoch = dataset.steps_per_epoch
        else:
            steps_per_epoch = len(loader)
        total_steps = config["epochs"] * steps_per_epoch
        effective_total = total_steps
        if args.max_steps:
            effective_total = min(effective_total, args.max_steps)
        if args.stop_after_epoch:
            effective_total = min(effective_total,
                                  args.stop_after_epoch * steps_per_epoch)
        if rank == 0:
            print(
                f"[train] world={world} batch/rank={config['batch_size']} "
                f"global_batch={config['batch_size'] * world} "
                f"image_size={config['image_size']} "
                f"steps/epoch={steps_per_epoch} epochs={config['epochs']} "
                f"total_steps={total_steps} (effective {effective_total}) "
                f"amp={bool(args.amp)} workers={args.workers}",
                flush=True,
            )
            if isinstance(dataset, ParquetTextDataset):
                print(
                    f"[train] data: {len(dataset.file_paths)} parquet shards, "
                    f"{dataset.total_rows} rows",
                    flush=True,
                )
        criterion = LRALoss(basis, prediction_stride).to(device)
        if rank == 0 and config.get("crop_augmentation"):
            print(
                f"[crop] policy: {json.dumps(config['crop_augmentation'], sort_keys=True)}",
                flush=True)
        optimizer = torch.optim.AdamW(model.parameters(),
                                      lr=config["lr"],
                                      weight_decay=config.get(
                                          "weight_decay", 0.01))
        scaler_enabled = args.amp and device.type == "cuda"
        scaler = (torch.amp.GradScaler("cuda", enabled=scaler_enabled)
                  if hasattr(torch.amp, "GradScaler") else
                  torch.cuda.amp.GradScaler(enabled=scaler_enabled))
        if args.backbone_weights:
            load_weights(model, args.backbone_weights, backbone_only=True)
        if args.weights:
            load_weights(model, args.weights)
        ema = (copy.deepcopy(model).eval().requires_grad_(False) if config.get(
            "ema", True) else None)
        start_epoch, step, resume_epoch_step = 0, 0, 0
        manifest = data_manifest(dataset)
        loader_settings = {
            "workers": args.workers,
            "amp": bool(args.amp),
            "device_type": device.type
        }
        if args.resume:
            # Run-control keys (paths, loader counts, smoke limits) may differ
            # on resume; everything that changes the training math must match.
            ephemeral = {
                "output", "workers", "max_steps", "stop_after_epoch",
                "save_interval", "keep_checkpoints"
            }
            saved_cfg = {
                k: v
                for k, v in checkpoint["config"].items() if k not in ephemeral
            }
            current_cfg = {
                k: v
                for k, v in config.items() if k not in ephemeral
            }
            if saved_cfg != current_cfg or checkpoint["world_size"] != world:
                raise ValueError(
                    "Resume config/world_size must match the saved training run"
                )
            if not torch.equal(checkpoint["basis"].cpu(),
                               torch.as_tensor(basis)):
                raise ValueError("Resume basis must match the saved basis")
            if checkpoint.get("data_manifest") is not None and checkpoint[
                    "data_manifest"] != manifest:
                raise ValueError(
                    "Resume dataset files/metadata changed since the checkpoint"
                )
            if not checkpoint["epoch_complete"] and checkpoint.get(
                    "loader_settings") != loader_settings:
                raise ValueError(
                    "Mid-epoch resume requires the same workers, AMP and device type"
                )
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            scaler.load_state_dict(checkpoint["scaler"])
            if ema is not None:
                ema.load_state_dict(checkpoint["ema"])
            start_epoch, step = checkpoint["epoch"], checkpoint["step"]
            if not checkpoint["epoch_complete"]:
                start_epoch -= 1
                resume_epoch_step = checkpoint["epoch_step"]
            if args.max_steps and step >= args.max_steps:
                raise ValueError(
                    "--max-steps must exceed the resumed global step")
        output = Path(args.output)
        if rank == 0:
            output.mkdir(parents=True, exist_ok=True)
            (output / "config.json").write_text(json.dumps(config, indent=2),
                                                encoding="utf-8")
        network = (DistributedDataParallel(
            model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            find_unused_parameters=False,
            broadcast_buffers=False,
        ) if world > 1 else model)
        if checkpoint is not None and checkpoint.get("runtime_by_rank"):
            restore_runtime(checkpoint["runtime_by_rank"][rank], model, device)

        def write_checkpoint(epoch, epoch_step, complete):
            runtime = capture_runtime(model, device)
            runtimes = [None] * world
            if world > 1:
                torch.distributed.all_gather_object(runtimes, runtime)
            else:
                runtimes[0] = runtime
            if rank == 0:
                state = {
                    "format": CHECKPOINT_FORMAT,
                    "resume_version": 2,
                    "config": config,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
                    "ema": ema.state_dict() if ema is not None else None,
                    "basis": torch.as_tensor(basis),
                    "world_size": world,
                    "epoch": epoch + 1,
                    "epoch_step": epoch_step,
                    "step": step,
                    "epoch_complete": complete,
                    "runtime_by_rank": runtimes,
                    "loader_settings": loader_settings,
                    "data_manifest": manifest,
                    "consecutive_nonfinite": consecutive_nonfinite,
                }
                path = save_checkpoint(output, state, keep_checkpoints)
                print(
                    f"[checkpoint] step={step} epoch_step={epoch_step} epoch_complete={complete} -> {path}",
                    flush=True)
            if world > 1:
                torch.distributed.barrier()

        # Timing bookkeeping for the log lines (per run; resumes restart the clock).
        run_started = time.time()
        last_log_step, last_log_time = step, run_started
        smoothed_sec_per_step = None
        consecutive_nonfinite = checkpoint.get("consecutive_nonfinite",
                                               0) if checkpoint else 0
        for epoch in range(start_epoch, config["epochs"]):
            epoch_seed = seed + epoch * world + rank
            seed_everything(epoch_seed)
            generator.manual_seed(epoch_seed)
            if sampler is not None:
                sampler.set_epoch(epoch)
            if isinstance(dataset, ParquetTextDataset):
                dataset.set_epoch(epoch)
            network.train()
            stopped = False
            epoch_started = time.time()
            replay_steps = resume_epoch_step if epoch == start_epoch else 0
            epoch_start_step = step - replay_steps
            iterator = iter(loader)
            if replay_steps:
                if rank == 0:
                    print(
                        f"[resume] Replaying {replay_steps} batches to restore the data cursor (no optimizer updates)",
                        flush=True)
                for replay_index in range(replay_steps):
                    try:
                        next(iterator)
                    except StopIteration as error:
                        raise ValueError(
                            "Saved epoch_step exceeds the current data stream"
                        ) from error
                    if rank == 0 and (replay_index + 1) % 1000 == 0:
                        print(
                            f"[resume] replay {replay_index + 1}/{replay_steps}",
                            flush=True)
                restore_runtime(checkpoint["runtime_by_rank"][rank], model,
                                device)
                last_log_time = time.time()
            for batch in iterator:
                batch["images"] = batch["images"].to(device, non_blocking=True)
                batch["maps"] = batch["maps"].to(device, non_blocking=True)
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate(config, step, steps_per_epoch)
                optimizer.zero_grad(set_to_none=True)
                # bf16 而非 fp16: 指数域与 fp32 相同, 前向不会像 fp16 那样在
                # 65504 处溢出(fp16 曾在 ~1650 步让 sparse 系数变 inf, 匹配矩阵
                # 非法直接崩)。A800 原生支持; GradScaler 保留无害且 checkpoint
                # 格式不变。
                with torch.autocast(
                        device_type=device.type,
                        dtype=torch.bfloat16,
                        enabled=args.amp and device.type == "cuda",
                ):
                    predictions = network(batch["images"])
                # Keep basis projection, matching and loss accumulation in fp32.
                losses = criterion(predictions, batch)
                total_loss = sum(losses.values())
                finite = torch.isfinite(total_loss).to(dtype=torch.int32)
                if world > 1:
                    torch.distributed.all_reduce(
                        finite, op=torch.distributed.ReduceOp.MIN)
                if not finite.item():
                    # 跳过该步而不是崩溃: 不反传/不更新参数/不更新 EMA,
                    # step 照常推进以保持与数据流和 LR 进度对齐
                    consecutive_nonfinite += 1
                    skip_record = {
                        "event": "nonfinite_loss_skipped",
                        "step": step + 1,
                        "loss": float(total_loss.detach()),
                        "consecutive": consecutive_nonfinite,
                    }
                    if rank == 0:
                        print(json.dumps(skip_record), flush=True)
                        with (output / "train.jsonl").open(
                                "a", encoding="utf-8") as stream:
                            stream.write(json.dumps(skip_record) + "\n")
                    if consecutive_nonfinite >= config.get(
                            "max_consecutive_nonfinite", 50):
                        raise FloatingPointError(
                            f"{consecutive_nonfinite} consecutive nonfinite losses "
                            f"around step {step}: training is diverging, not a spike"
                        )
                else:
                    consecutive_nonfinite = 0
                    scaler.scale(total_loss).backward()
                    if config.get("grad_clip"):
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                       config["grad_clip"])
                    previous_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if ema is not None and scaler.get_scale(
                    ) >= previous_scale:
                        update_ema(ema, model, step)
                step += 1
                if rank == 0 and (step == 1 or
                                  step % config.get("log_interval", 20) == 0):
                    now = time.time()
                    interval_steps = step - last_log_step
                    interval_s = now - last_log_time
                    sec_per_step = (interval_s /
                                    interval_steps if interval_steps > 0
                                    and interval_s > 0 else None)
                    if sec_per_step is not None:
                        smoothed_sec_per_step = (
                            sec_per_step if smoothed_sec_per_step is None else
                            0.7 * smoothed_sec_per_step + 0.3 * sec_per_step)
                    last_log_step, last_log_time = step, now
                    epoch_step = step - epoch_start_step
                    imgs_per_sec = (interval_steps * config["batch_size"] *
                                    world / interval_s if interval_s > 0
                                    and interval_steps > 0 else None)
                    eta_epoch_s = (smoothed_sec_per_step *
                                   max(0, steps_per_epoch - epoch_step) if
                                   smoothed_sec_per_step is not None else None)
                    eta_total_s = (smoothed_sec_per_step *
                                   max(0, effective_total - step) if
                                   smoothed_sec_per_step is not None else None)
                    record = {
                        "time":
                        datetime.now().isoformat(timespec="seconds"),
                        "epoch":
                        epoch + 1,
                        "epoch_step":
                        epoch_step,
                        "steps_per_epoch":
                        steps_per_epoch,
                        "step":
                        step,
                        "total_steps":
                        effective_total,
                        "progress_pct":
                        round(100.0 * step / max(effective_total, 1), 2),
                        "lr":
                        optimizer.param_groups[0]["lr"],
                        **{
                            name: float(value.detach())
                            for name, value in losses.items()
                        },
                        "sec_per_step":
                        round(sec_per_step, 3) if sec_per_step else None,
                        "imgs_per_sec":
                        round(imgs_per_sec, 1) if imgs_per_sec else None,
                        "elapsed":
                        fmt_duration(now - run_started),
                        "eta_epoch":
                        fmt_duration(eta_epoch_s),
                        "eta_total":
                        fmt_duration(eta_total_s),
                    }
                    if device.type == "cuda":
                        record["mem_gb"] = round(
                            torch.cuda.max_memory_allocated(device) / 2**30, 1)
                    print(json.dumps(record), flush=True)
                    with (output / "train.jsonl").open(
                            "a", encoding="utf-8") as stream:
                        stream.write(json.dumps(record) + "\n")
                    speed = f"{sec_per_step:.2f}s/step" if sec_per_step else "s/step n/a"
                    if imgs_per_sec:
                        speed += f", {imgs_per_sec:.0f} img/s"
                    if "mem_gb" in record:
                        speed += f", mem {record['mem_gb']}G"
                    print(
                        f"[{record['time']}] ep {epoch + 1}/{config['epochs']} "
                        f"{epoch_step}/{steps_per_epoch} "
                        f"({min(100.0, 100.0 * epoch_step / max(steps_per_epoch, 1)):.1f}%) | "
                        f"total {step}/{effective_total} ({record['progress_pct']:.2f}%) | "
                        f"{speed} | up {record['elapsed']}" +
                        (f" | ETA ep {record['eta_epoch']}"
                         if record["eta_epoch"] else "") +
                        (f", total {record['eta_total']}"
                         if record["eta_total"] else ""),
                        flush=True,
                    )
                epoch_step = step - epoch_start_step
                if save_interval and step % save_interval == 0:
                    write_checkpoint(epoch, epoch_step,
                                     epoch_step == steps_per_epoch)
                    last_log_time = time.time()
                    last_log_step = step
                if args.max_steps and step >= args.max_steps:
                    stopped = True
                    break
            epoch_step = step - epoch_start_step
            complete = epoch_step == steps_per_epoch
            if not (save_interval and step % save_interval == 0):
                write_checkpoint(epoch, epoch_step, complete)
            if rank == 0:
                epoch_seconds = time.time() - epoch_started
                print(
                    f"[{datetime.now().isoformat(timespec='seconds')}] "
                    f"epoch {epoch + 1}/{config['epochs']} {'done' if complete else 'paused'}: "
                    f"{step - epoch_start_step} steps in {fmt_duration(epoch_seconds)} "
                    f"(avg {epoch_seconds / max(epoch_step - replay_steps, 1):.2f}s/step) "
                    f"-> last.pt",
                    flush=True,
                )
            if world > 1:
                torch.distributed.barrier()
            if stopped or (args.stop_after_epoch
                           and epoch + 1 >= args.stop_after_epoch):
                break
    finally:
        if world > 1 and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
