"""
Question: diffusion models get the overall picture right but the fine, pixel-level detail
wrong (too smooth, no sensor noise, upsampling patterns). In the Δ / Δ² maps that shows up
as high-frequency texture, not as objects. So does a detector built to look only at
low-level detail match ResNet-50 with about a third of the parameters?

  1. Fixed filter bank first (not learned): Laplacian, Sobel-x and Sobel-y, applied to
     each RGB channel. Their 9 responses are stacked with the 3 input channels, so conv1
     sees 12 channels.
     -> show the network the high-frequency clues explicitly.
  2. No max-pool after the stem: the residual stages run at 2x the resolution
     (layer1 at 112x112 instead of 56x56).
     -> early downsampling averages away pixel-level detail.
  3. No layer4: the deepest, most semantic stage is removed; the head is
     global average pool -> Linear(1024, 1).
     -> object-level features should not matter for this task.
"""

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.model_zoo as model_zoo

RESNET50_URL = "https://download.pytorch.org/models/resnet50-19c8e357.pth"


FILTERS = {
    "laplacian": torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32),
    "sobel_x": torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32),
    "sobel_y": torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32),
}


class FixedFilterBank(nn.Module):
    def __init__(self, in_channels: int = 3):
        super().__init__()
        bank = torch.stack(list(FILTERS.values())).unsqueeze(1)  # (F, 1, 3, 3)
        self.in_channels = in_channels
        self.register_buffer("weight", bank.repeat(in_channels, 1, 1, 1))  # (C*F, 1, 3, 3)
        self.norm = nn.BatchNorm2d(in_channels * len(FILTERS))

    @property
    def out_channels(self) -> int:
        return self.weight.shape[0]

    def forward(self, x):
        return self.norm(F.conv2d(x, self.weight, padding=1, groups=self.in_channels))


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


class HFResNet(nn.Module):
    def __init__(self, block=Bottleneck, layers: List[int] = (3, 4, 6), init_gain: float = 0.02):
        super().__init__()
        self.inplanes = 64

        # (1) fixed classical filter bank; conv1 sees image + filter responses
        self.filters = FixedFilterBank(3)
        self.conv1 = nn.Conv2d(3 + self.filters.out_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        # (2) no max-pool here

        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        # (3) no layer4

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256 * block.expansion, 1)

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

    def forward(self, x, *args):
        x = torch.cat([x, self.filters(x)], dim=1)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer3(self.layer2(self.layer1(x)))
        x = torch.flatten(self.avgpool(x), 1)
        return self.fc(x)


def load_matching_weights(model: nn.Module, state_dict: dict, skip_prefixes=("fc.",)):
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


def build_hf_resnet(pretrained: bool = True, init_gain: float = 0.02) -> nn.Module:
    model = HFResNet(init_gain=init_gain)
    if pretrained:
        state = model_zoo.load_url(RESNET50_URL)
        loaded, skipped = load_matching_weights(model, state, skip_prefixes=("fc.", "layer4.", "conv1."))
        # conv1: ImageNet weights on the 3 image channels, zeros on the filter channels.
        with torch.no_grad():
            model.conv1.weight.zero_()
            model.conv1.weight[:, :3] = state["conv1.weight"]
        loaded.append("conv1.weight")
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[hf_resnet] pretrained: loaded {len(loaded)} ImageNet tensors "
              f"(conv1 partially); layer4 + fc dropped; {n_params / 1e6:.2f}M parameters")
        if skipped:
            print("  unexpected skips:", ", ".join(skipped[:10]))
    return model
