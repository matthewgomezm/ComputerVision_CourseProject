import torch.nn as nn

import project  # noqa: F401  (puts official_did/ on sys.path)
from common.utils import get_network  # official, unmodified


def build_resnet50(pretrained: bool = True, init_gain: float = 0.02) -> nn.Module:
    # isTrain=True: official training-time construction (pretrained backbone + new fc).
    # For loading a checkpoint, pass pretrained=False; the weights get overwritten anyway.
    return get_network("resnet50", isTrain=True, continue_train=False, init_gain=init_gain, pretrained=pretrained)
