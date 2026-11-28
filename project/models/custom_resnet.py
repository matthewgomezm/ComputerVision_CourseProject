"""Custom ResNet-50: YOUR editable version of the baseline.

PROVENANCE: starts as a copy of the official DID ResNet-50
(``official_did/common/networks/resnet.py``, commit 317b36f). Unchanged, it is
architecturally identical to the baseline (``tests/test_classifier.py`` checks this).
Every change you make here is your contribution, so results differ from the
baseline only because of what you change.

How to modify
-------------
* Change the blocks, the stem (``conv1``/``maxpool``), the stage layout or the head
  in ``CustomResNet``. ``forward`` must return (B, 1) logits.
* Pretrained ImageNet weights are loaded for every layer whose name AND shape still
  match. Layers you add or reshape start from random init. ``build_resnet50_custom``
  prints how many tensors were loaded or skipped, so you can see what's still pretrained.
* Keep the input at (B, 3, 224, 224): the official loaders crop to 224.
"""

from typing import List, Optional

import torch
import torch.nn as nn
import torch.utils.model_zoo as model_zoo

# Same ImageNet weights as the official baseline.
RESNET50_URL = "https://download.pytorch.org/models/resnet50-19c8e357.pth"


def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


def conv1x1(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample: Optional[nn.Module] = None):
        super().__init__()
        self.conv1 = conv1x1(inplanes, planes)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = conv3x3(planes, planes, stride)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = conv1x1(planes, planes * self.expansion)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return self.relu(out)


class CustomResNet(nn.Module):
    def __init__(self, block=Bottleneck, layers: List[int] = (3, 4, 6, 3), init_gain: float = 0.02):
        super().__init__()
        self.inplanes = 64

        # ---- stem (EDIT HERE: e.g. stride, kernel size, removing maxpool) ----
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # ---- stages (EDIT HERE: depths, widths, strides, new modules) ----
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        # ---- head (EDIT HERE) ----
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, 1)

        # Same init as the official ResNet; the head as in official get_network().
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        nn.init.normal_(self.fc.weight.data, 0.0, init_gain)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * block.expansion
        layers.extend(block(self.inplanes, planes) for _ in range(1, blocks))
        return nn.Sequential(*layers)

    def forward(self, x, *args):  # *args: the official eval code may pass a meta dict
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = torch.flatten(self.avgpool(x), 1)
        return self.fc(x)


def load_matching_weights(model: nn.Module, state_dict: dict, skip_prefixes=("fc.",)):
    """Copy tensors whose name and shape match. Returns (loaded, skipped) name lists."""
    own = model.state_dict()
    loaded, skipped = [], []
    for name, tensor in state_dict.items():
        if name.startswith(skip_prefixes):
            continue
        if name in own and own[name].shape == tensor.shape:
            own[name] = tensor
            loaded.append(name)
        else:
            skipped.append(name)
    model.load_state_dict(own)
    return loaded, skipped


def build_resnet50_custom(pretrained: bool = True, init_gain: float = 0.02) -> nn.Module:
    model = CustomResNet(init_gain=init_gain)
    if pretrained:
        state = model_zoo.load_url(RESNET50_URL)
        loaded, skipped = load_matching_weights(model, state)
        n_own = len([k for k in model.state_dict() if not k.startswith("fc.") and not k.endswith("num_batches_tracked")])
        print(f"[resnet50_custom] pretrained: loaded {len(loaded)}/{n_own} tensors; "
              f"{len(skipped)} ImageNet tensors skipped (name/shape changed)")
        if skipped:
            print("  skipped:", ", ".join(skipped[:10]) + (" ..." if len(skipped) > 10 else ""))
    return model
