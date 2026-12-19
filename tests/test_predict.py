"""Tests for running a finished network over frames and keeping what it predicted."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from driving_scenes import config
from driving_scenes.modeling import predict as predict_module
from driving_scenes.modeling.predict import (
    Predictions,
    cached_predictions,
    cached_road_calls,
    prediction_key,
    road_calls_by_class,
)
from tests.conftest import make_predictions


def test_predictions_survive_a_round_trip_to_disk(tmp_path):
    original = make_predictions()
    original.save(tmp_path / "p.npz")
    loaded = Predictions.load(tmp_path / "p.npz")
    assert loaded.tasks == ("signs", "road")
    for field in ("frame_ids", "counts", "boxes", "scores", "box_frame"):
        np.testing.assert_array_equal(getattr(loaded, field), getattr(original, field))
    signs_only = make_predictions(counts=False)
    signs_only.save(tmp_path / "s.npz")
    assert Predictions.load(tmp_path / "s.npz").counts is None


def test_a_subset_keeps_each_detection_with_its_frame():
    part = make_predictions().subset(np.array([False, True, True]))
    assert part.frame_ids.tolist() == ["b", "c"]
    assert part.counts.tolist() == [[5, 0, 10, 0], [0, 1, 19, 0]]
    assert part.box_frame.tolist() == [0, 0] and part.scores.tolist() == pytest.approx([0.8, 0.3])


def test_detections_are_grouped_per_frame_in_the_detector_format():
    per_frame = make_predictions().detections()
    assert [len(item["boxes"]) for item in per_frame] == [2, 2, 0]
    assert per_frame[0]["labels"].tolist() == [1, 1] and per_frame[2]["boxes"].shape == (0, 4)


def test_predictions_are_computed_once_and_reused(trained, raw_dir, tmp_path, monkeypatch):
    run, frames, signs, label_dir = trained
    path = tmp_path / "predictions" / "run_test.npz"
    first = cached_predictions(run, frames, signs, path, raw_dir, label_dir, workers=0)
    assert first.frame_ids.tolist() == frames["frame_id"].tolist()
    assert first.counts.shape == (len(frames), 4) and first.tasks == ("signs", "road")
    assert (first.counts.sum(axis=1) == frames["width"] * frames["height"] - 6).all()
    calls = []
    monkeypatch.setattr(predict_module, "predict_frames", lambda *args: calls.append(1))
    again = cached_predictions(run, frames, signs, path, raw_dir, label_dir, workers=0)
    assert not calls
    np.testing.assert_array_equal(again.counts, first.counts)


def test_a_change_to_the_prediction_code_or_its_constants_predicts_again(trained, monkeypatch):
    run, frames, _, _ = trained
    before = prediction_key("predictions", run, frames)
    assert prediction_key("predictions", run, frames.head(2)) != before, "other frames"
    threshold = config.ROAD_THRESHOLD
    monkeypatch.setattr(config, "ROAD_THRESHOLD", threshold + 0.1)
    assert prediction_key("predictions", run, frames) != before, "a constant the code reads"
    monkeypatch.setattr(config, "ROAD_THRESHOLD", threshold)
    assert prediction_key("predictions", run, frames) == before


class RoadBelow:
    """A stand-in network that calls every pixel from one row down road."""

    tasks = ("road",)

    def __init__(self, row: int):
        self.row = row

    def to(self, _):
        return self

    def eval(self):
        return self

    def predict(self, images):
        probability = torch.zeros(len(images), *images[0].shape[-2:])
        probability[:, self.row :] = 1.0
        return [], probability


def test_road_calls_are_counted_by_what_the_pixels_really_are(indexed, raw_dir, monkeypatch):
    from tests.conftest import HEIGHT, ROAD_TOP, WIDTH

    monkeypatch.setattr(predict_module, "device", lambda: torch.device("cpu"))
    frames, signs, label_dir = indexed
    world = frames[frames["world"] == "0001"]
    # One row of sky above the road is called road as well; no sign reaches that row.
    network = RoadBelow(ROAD_TOP - 1)
    table = road_calls_by_class(network, world, signs, raw_dir, label_dir, workers=0)
    road = len(world) * (HEIGHT - ROAD_TOP) * WIDTH
    assert table.loc["road", ["pixels", "called road"]].tolist() == [road, road]
    assert table.loc["sky", "called road"] == len(world) * WIDTH
    assert table.loc["sky", "share of false road"] == 1.0
    assert table["called road"].drop(["road", "sky"]).sum() == 0
    assert np.isnan(table.loc["road", "share of false road"])


def test_road_calls_of_a_run_are_computed_once(trained, raw_dir, tmp_path, monkeypatch):
    run, frames, signs, label_dir = trained
    path = tmp_path / "calls.csv"
    first = cached_road_calls(run, frames, signs, path, raw_dir, label_dir, workers=0)
    labeled = (frames["width"] * frames["height"]).sum() - 6 * len(frames)
    assert first["pixels"].sum() == labeled
    calls = []
    monkeypatch.setattr(predict_module, "road_calls_by_class", lambda *args: calls.append(1))
    again = cached_road_calls(run, frames, signs, path, raw_dir, label_dir, workers=0)
    assert not calls
    pd.testing.assert_frame_equal(again, first)
