"""The official DID baseline: ImageNet-pretrained ResNet-50 with a 1-logit head.

PROVENANCE: official. Calls ``common.utils.get_network`` from the official DID code
(commit 317b36f) unchanged. With isTrain=True it loads ImageNet weights
(resnet50-19c8e357.pth), replaces ``fc`` with Linear(2048, 1) and initializes it N(0, init_gain).
"""

import torch.nn as nn

import project  # noqa: F401  (puts official_did/ on sys.path)
from common.utils import get_network  # official, unmodified


def build_resnet50(pretrained: bool = True, init_gain: float = 0.02) -> nn.Module:
    # isTrain=True: official training-time construction (pretrained backbone + new fc).
    # For loading a checkpoint, pass pretrained=False; the weights get overwritten anyway.
    return get_network("resnet50", isTrain=True, continue_train=False, init_gain=init_gain, pretrained=pretrained)
