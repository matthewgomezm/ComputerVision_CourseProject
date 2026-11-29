"""Model registry. Every model maps (B, 3, 224, 224) -> (B, 1) logits.

    build_model("resnet50", pretrained=True)         official DID baseline
    build_model("hf_resnet", pretrained=True)        ours: high-frequency ResNet (hf_resnet.py)

To add another model, write a builder ``fn(pretrained: bool, init_gain: float) -> nn.Module``
and register it in MODELS.
"""

from typing import Callable, Dict

import torch.nn as nn

from project.models.hf_resnet import build_hf_resnet
from project.models.official import build_resnet50

MODELS: Dict[str, Callable[..., nn.Module]] = {
    "resnet50": build_resnet50,
    "hf_resnet": build_hf_resnet,
}


def build_model(name: str, pretrained: bool = True, init_gain: float = 0.02) -> nn.Module:
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Available: {sorted(MODELS)}")
    return MODELS[name](pretrained=pretrained, init_gain=init_gain)
