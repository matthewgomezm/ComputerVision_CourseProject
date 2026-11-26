"""Model-free residual math from DID's ``reconstruct/recon_metrics.py``.

PROVENANCE: adapted from the official DID code (commit 317b36f). The formulas and
``to_u8_vis`` are lifted from ``recon_metrics.py`` unchanged, and split out here so they
can be unit-tested without a GPU or the model.

All tensors are (N, C, H, W) in the diffusion model's [-1, 1] range.

    x   : input image
    x1  : first reconstruction  x'  = recon(x)
    x2  : second reconstruction x'' = recon(x')

    dire  = |x  - x'|           (first-order residual, Delta(x))
    dire2 = |x' - x''|          (residual of the reconstruction, Delta(x'))
    diff  = dire - dire2        (second-order residual, Delta^2(x))
"""

from typing import Optional, Tuple

import torch


def compute_residuals(
    x: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    abs_d1: bool = True,
    abs_d2: bool = True,
    abs_final: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (dire, dire2, diffrecon) exactly as DID computes them."""
    d1_raw = x - x1
    d2_raw = x1 - x2
    dire = torch.abs(d1_raw) if abs_d1 else d1_raw
    dire2 = torch.abs(d2_raw) if abs_d2 else d2_raw
    diff = dire - dire2
    if abs_final:
        diff = torch.abs(diff)
    return dire, dire2, diff


def fixed_vis_ranges(abs_d1: bool = True, abs_d2: bool = True, abs_final: bool = False):
    """Fixed [min, max] used to map each residual to uint8 (``vis_mode=fixed``).

    D1/D2 live in [0, 2] when abs'd, else [-2, 2]. The difference lives in
    [-2, 2] when both are abs'd, else [-4, 4]; abs_final makes it [0, base].
    """
    d1 = (0.0, 2.0) if abs_d1 else (-2.0, 2.0)
    d2 = (0.0, 2.0) if abs_d2 else (-2.0, 2.0)
    base = 2.0 if (abs_d1 and abs_d2) else 4.0
    diff = (0.0, base) if abs_final else (-base, base)
    return {"dire": d1, "dire2": d2, "diffrecon": diff}


def to_u8_vis(
    t: torch.Tensor, min_val: Optional[float] = None, max_val: Optional[float] = None
) -> torch.Tensor:
    """Map (N, C, H, W) to uint8 (N, H, W, C).

    Fixed mode (min_val and max_val given): linear map of [min_val, max_val] -> [0, 255].
    Adaptive mode: per-sample scaling; symmetric around 0 if the batch has negatives.
    """
    t = t.clone().detach()
    if (min_val is not None) and (max_val is not None):
        denom = max_val - min_val
        if abs(denom) < 1e-8:
            denom = 1e-8
        x01 = (t - min_val) / denom
        x255 = (x01.clamp(0, 1) * 255.0).round().to(torch.uint8)
        return x255.permute(0, 2, 3, 1).contiguous()

    t_min = t.amin(dim=(1, 2, 3), keepdim=True)
    t_max = t.amax(dim=(1, 2, 3), keepdim=True)
    # Note: like the original, this checks for negatives across the whole batch.
    has_neg = (t_min < 0).any()
    if has_neg:
        amax = torch.clamp(torch.maximum(-t_min, t_max), min=1e-8)
        x01 = (t / (2 * amax)) + 0.5
    else:
        x01 = t / torch.clamp(t_max, min=1e-8)
    x255 = (x01.clamp(0, 1) * 255.0).round().to(torch.uint8)
    return x255.permute(0, 2, 3, 1).contiguous()


def image_to_u8(t: torch.Tensor) -> torch.Tensor:
    """[-1, 1] image (N, C, H, W) -> uint8 (N, H, W, C), as DID saves recons."""
    return ((t + 1) * 127.5).clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous()
