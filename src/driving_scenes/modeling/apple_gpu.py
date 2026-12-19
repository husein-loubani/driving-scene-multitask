"""
A workaround for torchvision's RoIAlign on the Apple GPU.

With the installed PyTorch 2.13 and torchvision 0.28 on macOS 27, the backward pass of
RoIAlign on the Apple GPU (MPS) returns gradients far from the ones the CPU and CUDA
compute, two orders of magnitude off on a small case, and it takes about a minute for one
batch of proposals. Its forward pass is exact, and every other backward pass the network
uses matches the CPU to float precision. `route_roi_align_backward_to_cpu` sends that one
backward through the CPU and moves the result back, so a network trained on the Apple GPU
learns the gradients it would learn anywhere else, at about a tenth of a second per batch.

The routing changes which processor computes one backward, not what is computed, so like
the choice of GPU it stays out of the cache fingerprints. The tests check that the routed
gradient equals the CPU's.
"""

from __future__ import annotations

import warnings

import torch
from torchvision.ops import roi_align

# Kept alive for the whole session: the replacement kernel lives as long as this library.
_ROUTING: list[torch.library.Library] = []


def _cpu_backward(grad: torch.Tensor, rois: torch.Tensor, *sizes) -> torch.Tensor:
    backward = torch.ops.torchvision._roi_align_backward
    return backward(grad.cpu(), rois.cpu(), *sizes).to(grad.device)


def route_roi_align_backward_to_cpu() -> bool:
    """Compute RoIAlign's backward on the CPU whenever its input is on the Apple GPU."""
    if not torch.backends.mps.is_available():
        return False
    if not _ROUTING:
        library = torch.library.Library("torchvision", "IMPL")
        with warnings.catch_warnings():
            # Replacing the registered kernel is the purpose here, so its notice says nothing.
            warnings.filterwarnings("ignore", message=r"(?s).*Overriding a previously registered")
            library.impl("_roi_align_backward", _cpu_backward, "MPS")
        _ROUTING.append(library)
    return True


def roi_align_gradient_error(device: str = "mps") -> float:
    """
    The largest gap between RoIAlign's gradient on `device` and on the CPU, relative to its size.

    A small fixed case: two feature maps, 64 boxes, the 7 x 7 output and the sampling the
    box head uses.
    """
    generator = torch.Generator().manual_seed(0)
    features = torch.rand(2, 16, 47, 156, generator=generator)
    corners = torch.rand(64, 2, generator=generator) * 500
    images = torch.randint(0, 2, (64, 1), generator=generator).float()
    boxes = torch.cat([images, corners, corners + 30], dim=1)
    gradients = []
    for where in ("cpu", device):
        inputs = features.clone().to(where).requires_grad_(True)
        pooled = roi_align(inputs, boxes.to(where), (7, 7), 0.25, 2, False)
        weights = torch.linspace(0.5, 1.5, pooled.numel()).reshape(pooled.shape).to(where)
        (pooled * weights).sum().backward()
        gradients.append(inputs.grad.cpu())
    reference, measured = gradients
    return float((measured - reference).abs().max() / reference.abs().max())
