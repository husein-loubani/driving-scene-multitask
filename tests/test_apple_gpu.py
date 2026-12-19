"""Tests for the RoIAlign workaround on the Apple GPU."""

from __future__ import annotations

import pytest
import torch

from driving_scenes.modeling.apple_gpu import (
    roi_align_gradient_error,
    route_roi_align_backward_to_cpu,
)


def test_nothing_is_routed_without_an_apple_gpu(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert route_roi_align_backward_to_cpu() is False


def test_the_gradient_check_is_exact_on_the_cpu():
    assert roi_align_gradient_error("cpu") == 0.0


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_the_routed_gradient_on_the_apple_gpu_equals_the_cpu_one():
    assert route_roi_align_backward_to_cpu() is True
    assert route_roi_align_backward_to_cpu() is True, "a second call changes nothing"
    assert roi_align_gradient_error("mps") < 1e-5
