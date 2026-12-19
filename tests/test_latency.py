"""Tests for the latency measurement and its cache per accelerator."""

from __future__ import annotations

import pandas as pd
import torch

from driving_scenes import cache
from driving_scenes.modeling import latency as latency_module
from driving_scenes.modeling.latency import (
    cached_latency,
    latency_by_accelerator,
    latency_path,
    time_per_frame,
    timing_images,
)
from driving_scenes.modeling.train import load_model


def test_latency_is_timed_one_frame_at_a_time(trained, raw_dir):
    run, frames, _, _ = trained
    images = timing_images(frames, count=4, raw_dir=raw_dir)
    assert len(images) == 4 and images[0].dtype == torch.float32
    timing = time_per_frame(load_model(run), images, warmup=1)
    assert timing["frames"] == 3 and 0 < timing["median_ms"] <= timing["p95_ms"]


def test_each_accelerator_keeps_its_own_timings(trained, raw_dir, tmp_path, monkeypatch):
    run, frames, _, _ = trained
    networks = {"two heads": run}
    monkeypatch.setattr(latency_module, "TIMING_FRAMES", 3)
    calls = []

    def timed(model, images):
        calls.append(len(images))
        return time_per_frame(model, images, warmup=1)

    monkeypatch.setattr(latency_module, "time_per_frame", timed)
    directory = tmp_path / "latency"
    for name in ("GPU one", "GPU two"):
        monkeypatch.setattr(latency_module, "accelerator_name", lambda name=name: name)
        table = cached_latency(networks, frames, directory, raw_dir)
        assert table.loc["two heads", "accelerator"] == name
        cached_latency(networks, frames, directory, raw_dir)
    assert calls == [3, 3], "each machine measures once, then reuses its measurement"
    assert latency_path("GPU one", directory).name == "GPU_one.csv"
    both = latency_by_accelerator(networks, frames, directory)
    assert both.index.tolist() == [("GPU one", "two heads"), ("GPU two", "two heads")]


def test_timings_of_other_weights_are_left_out(trained, raw_dir, tmp_path, monkeypatch):
    run, frames, _, _ = trained
    monkeypatch.setattr(latency_module, "TIMING_FRAMES", 2)
    monkeypatch.setattr(latency_module, "time_per_frame", lambda model, images: _fixed())
    monkeypatch.setattr(latency_module, "accelerator_name", lambda: "GPU one")
    directory = tmp_path / "latency"
    cached_latency({"two heads": run}, frames, directory, raw_dir)
    assert len(latency_by_accelerator({"two heads": run}, frames, directory)) == 1
    cache.record(run, "retrained")
    assert latency_by_accelerator({"two heads": run}, frames, directory).empty


def _fixed() -> pd.Series:
    return pd.Series({"frames": 1.0, "median_ms": 5.0, "p95_ms": 6.0})
