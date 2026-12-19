"""
Predictions of a finished run on a set of frames, computed once and kept on disk.

Predicting the 4,470 test frames takes minutes on a large GPU and a quarter of
an hour on a laptop's, so a run's predictions are stored with a fingerprint of
the weights, the frames and the code that predicts. What is stored is what
every later analysis needs and no more: the road counts of every frame (true
and false positives and negatives) and every detection with its box, its
confidence and its frame. Any group of frames, a rendering, a size class or a
single frame, can then be scored by `evaluate` without predicting again.

The analyses live in their own module, so rewriting one of them never throws
away the predictions it reads.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from driving_scenes import cache
from driving_scenes.config import (
    BATCH_SIZE,
    CLASSES,
    IGNORE_LABEL,
    LABEL_DIR,
    LOADER_WORKERS,
    RAW_DIR,
    ROAD_CLASS,
    ROAD_THRESHOLD,
)
from driving_scenes.dataset import FrameDataset, collate, load_labels
from driving_scenes.modeling.metrics import road_counts
from driving_scenes.modeling.model import MultiTaskRCNN
from driving_scenes.modeling.train import load_model


def device() -> torch.device:
    """The accelerator PyTorch finds (CUDA, Apple GPU or other), or the CPU."""
    return torch.accelerator.current_accelerator(check_available=True) or torch.device("cpu")


@dataclass
class Predictions:
    """
    Everything a run predicted on a set of frames.

    `tasks` are the heads the network computed. `counts` holds tp, fp, tn, fn
    per frame, or is None for a network without a road head; the detections
    are flat arrays, with `box_frame` giving the row of each detection's frame
    in `frame_ids`.
    """

    tasks: tuple[str, ...]
    frame_ids: np.ndarray
    counts: np.ndarray | None
    boxes: np.ndarray
    scores: np.ndarray
    box_frame: np.ndarray

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {
            "tasks": np.array(self.tasks),
            "frame_ids": self.frame_ids.astype(str),
            "boxes": self.boxes,
            "scores": self.scores,
            "box_frame": self.box_frame,
        }
        if self.counts is not None:
            arrays["counts"] = self.counts
        with open(path, "wb") as handle:
            np.savez_compressed(handle, **arrays)

    @classmethod
    def load(cls, path: Path) -> Predictions:
        with np.load(path) as stored:
            return cls(
                tasks=tuple(str(task) for task in stored["tasks"]),
                frame_ids=stored["frame_ids"],
                counts=stored.get("counts"),
                boxes=stored["boxes"],
                scores=stored["scores"],
                box_frame=stored["box_frame"],
            )

    def subset(self, keep: np.ndarray) -> Predictions:
        """The predictions of the frames where `keep` is true, in their order."""
        rows = np.flatnonzero(keep)
        new_row = np.full(len(self.frame_ids), -1)
        new_row[rows] = np.arange(len(rows))
        chosen = np.isin(self.box_frame, rows)
        return Predictions(
            tasks=self.tasks,
            frame_ids=self.frame_ids[rows],
            counts=None if self.counts is None else self.counts[rows],
            boxes=self.boxes[chosen],
            scores=self.scores[chosen],
            box_frame=new_row[self.box_frame[chosen]],
        )

    def detections(self) -> list[dict[str, torch.Tensor]]:
        """Per frame, the detections in the detector's format."""
        order = np.argsort(self.box_frame, kind="stable")
        bounds = np.searchsorted(self.box_frame[order], np.arange(len(self.frame_ids) + 1))
        result = []
        for start, end in zip(bounds[:-1], bounds[1:], strict=True):
            rows = order[start:end]
            result.append(
                {
                    "boxes": torch.from_numpy(self.boxes[rows].astype(np.float32)),
                    "scores": torch.from_numpy(self.scores[rows].astype(np.float32)),
                    "labels": torch.ones(len(rows), dtype=torch.int64),
                }
            )
        return result


@torch.no_grad()
def predict_frames(
    model: MultiTaskRCNN,
    frames: pd.DataFrame,
    signs: pd.DataFrame,
    raw_dir: Path = RAW_DIR,
    label_dir: Path = LABEL_DIR,
    workers: int = LOADER_WORKERS,
    batch_size: int = BATCH_SIZE,
) -> Predictions:
    """Run the network over the frames in batches and keep its road counts and detections."""
    target = device()
    model = model.to(target).eval()
    data = FrameDataset(frames, signs, raw_dir, label_dir)
    loader = DataLoader(data, batch_size=batch_size, num_workers=workers, collate_fn=collate)
    counts, boxes, scores, box_frame = [], [], [], []
    for images, _, road, rows in loader:
        detections, probability = model.predict([image.to(target) for image in images])
        if probability is not None:
            counts.append(road_counts(probability, road))
        for row, found in zip(rows.tolist(), detections, strict=True):
            boxes.append(found["boxes"].cpu().numpy())
            scores.append(found["scores"].cpu().numpy())
            box_frame.append(np.full(len(found["scores"]), row))
    return Predictions(
        tasks=model.tasks,
        frame_ids=frames["frame_id"].to_numpy(),
        counts=torch.cat(counts).numpy() if counts else None,
        boxes=np.concatenate(boxes).astype(np.float32),
        scores=np.concatenate(scores).astype(np.float32),
        box_frame=np.concatenate(box_frame).astype(np.int64),
    )


def prediction_key(kind: str, run: Path, frames: pd.DataFrame) -> str:
    """
    The fingerprint of something computed by running a finished network over frames.

    It covers the run's own fingerprint, so retrained weights are predicted
    again, the frames, and the code of this module and everything it imports,
    with the thresholds applied while predicting.
    """
    return cache.fingerprint(
        kind, cache.read_stamp(run), frames["frame_id"].to_numpy(), cache.code_digest(__name__)
    )


def cached_predictions(
    run: Path,
    frames: pd.DataFrame,
    signs: pd.DataFrame,
    path: Path,
    raw_dir: Path = RAW_DIR,
    label_dir: Path = LABEL_DIR,
    workers: int = LOADER_WORKERS,
) -> Predictions:
    """
    A run's predictions on the frames, computed once and reloaded while nothing has changed.

    See `prediction_key` for what the fingerprint covers.
    """
    key = prediction_key("predictions", run, frames)
    if cache.is_current(path, key):
        return Predictions.load(path)
    model = load_model(run)
    predictions = predict_frames(model, frames, signs, raw_dir, label_dir, workers)
    predictions.save(path)
    cache.record(path, key)
    del model
    return predictions


@torch.no_grad()
def road_calls_by_class(
    model: MultiTaskRCNN,
    frames: pd.DataFrame,
    signs: pd.DataFrame,
    raw_dir: Path = RAW_DIR,
    label_dir: Path = LABEL_DIR,
    workers: int = LOADER_WORKERS,
) -> pd.DataFrame:
    """
    Every labeled class with its pixels in the frames and how many of them the network calls road.

    The road row counts the road found. Every other row counts false road by
    what the pixels really are, and its `share of false road` says how much of
    all false road that class makes up.
    """
    target = device()
    model = model.to(target).eval()
    loader = DataLoader(
        FrameDataset(frames, signs, raw_dir, label_dir),
        batch_size=BATCH_SIZE,
        num_workers=workers,
        collate_fn=collate,
    )
    frame_ids = frames["frame_id"].tolist()
    totals = torch.zeros(IGNORE_LABEL + 1, dtype=torch.long)
    called = torch.zeros(IGNORE_LABEL + 1, dtype=torch.long)
    for images, _, _, rows in loader:
        _, probability = model.predict([image.to(target) for image in images])
        for road, row in zip((probability >= ROAD_THRESHOLD).cpu(), rows.tolist(), strict=True):
            labels = torch.from_numpy(load_labels(frame_ids[row], label_dir).astype(np.int64))
            totals += torch.bincount(labels.ravel(), minlength=IGNORE_LABEL + 1)
            called += torch.bincount(labels[road], minlength=IGNORE_LABEL + 1)
    table = pd.DataFrame(
        {"pixels": totals[: len(CLASSES)].numpy(), "called road": called[: len(CLASSES)].numpy()},
        index=pd.Index(CLASSES, name="true class"),
    )
    table["share called road"] = table["called road"] / table["pixels"].where(table["pixels"] > 0)
    false_road = table["called road"].drop(ROAD_CLASS)
    table["share of false road"] = false_road / max(false_road.sum(), 1)
    return table


def cached_road_calls(
    run: Path,
    frames: pd.DataFrame,
    signs: pd.DataFrame,
    path: Path,
    raw_dir: Path = RAW_DIR,
    label_dir: Path = LABEL_DIR,
    workers: int = LOADER_WORKERS,
) -> pd.DataFrame:
    """`road_calls_by_class` for a finished run, computed once and reused while nothing changed."""
    key = prediction_key("road calls", run, frames)
    if cache.is_current(path, key):
        return pd.read_csv(path, index_col="true class")
    model = load_model(run)
    table = road_calls_by_class(model, frames, signs, raw_dir, label_dir, workers)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path)
    cache.record(path, key)
    del model
    return table
