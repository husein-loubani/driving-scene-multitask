"""
Latency: how long one frame takes, from the tensor in memory to the boxes and the road mask.

Timings depend on the machine, so each accelerator keeps its own measurement,
fingerprinted like every other cached result and labeled with the accelerator
that produced it.
"""

from __future__ import annotations

import platform
import re
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from driving_scenes import cache
from driving_scenes.config import LATENCY_DIR, RAW_DIR, TIMING_FRAMES, TIMING_WARMUP
from driving_scenes.dataset import frame_tensor
from driving_scenes.modeling.model import MultiTaskRCNN
from driving_scenes.modeling.predict import device
from driving_scenes.modeling.train import load_model


def synchronize(target: torch.device) -> None:
    """Wait for the accelerator to finish its queued work, so a timer measures the work."""
    if target.type != "cpu":
        torch.accelerator.synchronize()


@torch.no_grad()
def time_per_frame(
    model: MultiTaskRCNN,
    images: list[torch.Tensor],
    warmup: int = TIMING_WARMUP,
) -> pd.Series:
    """
    Milliseconds per frame for one frame at a time, from tensor to boxes and road mask.

    The first `warmup` frames are run untimed, so the accelerator's start-up
    costs stay out of the median.
    """
    target = device()
    model = model.to(target).eval()
    timings = []
    for index, image in enumerate(images):
        image = image.to(target)
        synchronize(target)
        start = time.perf_counter()
        model.predict([image])
        synchronize(target)
        if index >= warmup:
            timings.append(1000 * (time.perf_counter() - start))
    return pd.Series(
        {
            "frames": len(timings),
            "median_ms": float(np.median(timings)),
            "p95_ms": float(np.percentile(timings, 95)),
        }
    )


def timing_images(
    frames: pd.DataFrame, count: int = TIMING_FRAMES, raw_dir: Path = RAW_DIR
) -> list[torch.Tensor]:
    """The first `count` frames as tensors, loaded before any timer starts."""
    return [frame_tensor(file, raw_dir) for file in frames["file"].head(count)]


def accelerator_name() -> str:
    """The model of the accelerator PyTorch computes on, such as "NVIDIA GeForce RTX 3090"."""
    target = device()
    if target.type == "cuda":
        return torch.cuda.get_device_name(target)
    if target.type == "mps":
        # PyTorch does not name Apple GPUs; the chip's name does.
        chip = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        return f"{chip or 'Apple'} GPU"
    return f"CPU ({platform.machine()})"


def latency_key(runs: Mapping[str, Path], frames: pd.DataFrame, accelerator: str) -> str:
    """The fingerprint of one accelerator's timings of these networks on these frames."""
    return cache.fingerprint(
        "latency",
        {name: cache.read_stamp(run) for name, run in runs.items()},
        frames["frame_id"].head(TIMING_FRAMES).to_numpy(),
        accelerator,
        cache.code_digest(__name__),
    )


def latency_path(accelerator: str, directory: Path = LATENCY_DIR) -> Path:
    return directory / (re.sub(r"[^0-9A-Za-z]+", "_", accelerator).strip("_") + ".csv")


def cached_latency(
    runs: Mapping[str, Path],
    frames: pd.DataFrame,
    directory: Path = LATENCY_DIR,
    raw_dir: Path = RAW_DIR,
) -> pd.DataFrame:
    """
    Every network's latency on this machine's accelerator, measured once and kept.

    `runs` maps a network's name to its run. The first `TIMING_FRAMES` frames
    are timed one at a time, and the result is stored under the accelerator's
    name, so a measurement taken on another machine is kept beside this one.
    """
    accelerator = accelerator_name()
    path = latency_path(accelerator, directory)
    key = latency_key(runs, frames, accelerator)
    if cache.is_current(path, key):
        return pd.read_csv(path, index_col="network")
    images = timing_images(frames, TIMING_FRAMES, raw_dir)
    table = pd.DataFrame(
        {name: time_per_frame(load_model(run), images) for name, run in runs.items()}
    ).T.rename_axis("network")
    table.insert(0, "accelerator", accelerator)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path)
    cache.record(path, key)
    return table


def latency_by_accelerator(
    runs: Mapping[str, Path], frames: pd.DataFrame, directory: Path = LATENCY_DIR
) -> pd.DataFrame:
    """
    The stored timings of these networks on these frames, on every accelerator that measured them.

    A stored measurement counts only while its fingerprint matches, so timings
    of other weights, other frames or other timing code are left out.
    """
    tables = []
    for path in sorted(directory.glob("*.csv")):
        table = pd.read_csv(path, index_col="network")
        accelerator = str(table["accelerator"].iloc[0])
        if cache.is_current(path, latency_key(runs, frames, accelerator)):
            tables.append(table)
    if not tables:
        return pd.DataFrame(columns=["accelerator", "frames", "median_ms", "p95_ms"])
    return pd.concat(tables).reset_index().set_index(["accelerator", "network"])
