"""Atomic step checkpoints and per-rank runtime state for deterministic replay."""

import os
import random
import shutil
from pathlib import Path

import numpy as np
import torch


def capture_runtime(model, device):
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
        "torch": torch.get_rng_state(),
        "cuda":
        torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        # DDP does not synchronize buffers when broadcast_buffers=False.
        "buffers": {
            name: value.detach().cpu().clone()
            for name, value in model.named_buffers()
        },
    }


def restore_runtime(state, model, device):
    random.setstate(state["python"])
    name, keys, position, has_gauss, cached = state["numpy"]
    np.random.set_state(
        (name, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached))
    torch.set_rng_state(state["torch"].cpu())
    if device.type == "cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)
    with torch.no_grad():
        for name, value in model.named_buffers():
            value.copy_(state["buffers"][name])


def data_manifest(dataset):
    """Pin the files used by this run, including globs whose contents may grow."""
    files = getattr(dataset, "file_paths", None)
    if files is None:
        return None
    return {
        "version":
        2,
        "files": [{
            "path": str(Path(p).resolve()),
            "size": Path(p).stat().st_size,
            "mtime_ns": Path(p).stat().st_mtime_ns
        } for p in files],
        "total_rows":
        dataset.total_rows,
        "steps_per_epoch":
        dataset.steps_per_epoch,
    }


def save_checkpoint(output, state, keep=3):
    """Commit a numbered checkpoint, then atomically refresh last.pt.

    last.pt is a hard link when supported, so it does not double disk use.
    Only prune numbered checkpoints after the new last.pt is committed.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"step-{state['step']:09d}.pt"
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)
    latest_temp = output / "last.pt.tmp"
    latest_temp.unlink(missing_ok=True)
    try:
        os.link(path, latest_temp)
    except OSError:
        shutil.copyfile(path, latest_temp)
    os.replace(latest_temp, output / "last.pt")
    if keep > 0:
        checkpoints = sorted(output.glob("step-[0-9]*.pt"),
                             key=lambda p: int(p.stem.split("-")[-1]))
        for old in checkpoints[:-keep]:
            old.unlink()
    return path
