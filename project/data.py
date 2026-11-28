"""Classifier data loading.

PROVENANCE: adapted from the official DID code (commit 317b36f). The dataset,
transforms and DataLoader are the official ``common.datasets.create_dataloader``
and ``common.eval.get_val_cfg``, called unchanged. This file only builds the
config object they expect: the official one lives in ``common/config.py``,
which parses ``sys.argv`` at import time and so can't be imported here.
``OFFICIAL_DEFAULTS`` copies the relevant values from its ``DefaultConfigs``,
and ``tests/test_classifier.py`` checks that they still match.

Official preprocessing:
    train : resize 256 (bilinear) -> RandomCrop 224 -> HFlip -> ToTensor -> ImageNet norm
    val/test: resize 256 -> CenterCrop 224 -> ToTensor -> ImageNet norm
    labels: 'real' -> 0, any other class folder -> 1
"""

import copy
import os
from types import SimpleNamespace

import project  # noqa: F401  (puts official_did/ on sys.path)
from common.datasets import create_dataloader  # official, unmodified
from common.eval import get_val_cfg  # official, unmodified

# Values copied from official common/config.py::DefaultConfigs (data-related subset).
OFFICIAL_DEFAULTS = dict(
    mode="binary",
    class_bal=False,
    batch_size=128,
    loadSize=256,
    cropSize=224,
    num_workers=20,
    serial_batches=False,
    isTrain=True,
    debug_data=False,
    rz_interp=["bilinear"],
    blur_prob=0.0,
    blur_sig=[0.5],
    jpg_prob=0.0,
    jpg_method=["cv2"],
    jpg_qual=[75],
    gray_prob=0.0,
    aug_resize=True,
    aug_crop=True,
    aug_flip=True,
    aug_norm=True,
)


def make_data_cfg(dataset_root: str, datasets, datasets_test, **overrides) -> SimpleNamespace:
    """Config object for the official loaders. ``dataset_root`` holds train/ val/ test/."""
    cfg = dict(OFFICIAL_DEFAULTS)
    cfg.update(dataset_root=dataset_root, datasets=list(datasets), datasets_test=list(datasets_test))
    unknown = set(overrides) - set(cfg)
    if unknown:
        raise ValueError(f"Unknown data option(s): {sorted(unknown)}")
    cfg.update(overrides)
    return SimpleNamespace(**cfg)


def train_loader(cfg: SimpleNamespace):
    """Official training loader over <dataset_root>/train, classes cfg.datasets."""
    train_cfg = copy.deepcopy(cfg)
    train_cfg.dataset_root = os.path.join(cfg.dataset_root, "train")
    return create_dataloader(train_cfg)


def eval_cfg(cfg: SimpleNamespace, split: str, generator=None) -> SimpleNamespace:
    """Official val/test config for <dataset_root>/<split>.

    Classes are 'real' + cfg.datasets_test, or 'real' + [generator] when one generator
    is evaluated on its own (as in official detector/test.py).
    """
    out = get_val_cfg(cfg, split=split, copy=True)
    if generator is not None:
        out.datasets = ["real", generator]
    return out
