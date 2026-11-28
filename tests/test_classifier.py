import os
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
import torchvision.transforms as T
from PIL import Image

import project  # noqa: F401
from project.config import load_config
from project.data import OFFICIAL_DEFAULTS, eval_cfg, make_data_cfg, train_loader
from project.models import build_model
from project.train import Trainer

REPO = project.REPO_ROOT


def _official_default_configs(monkeypatch):
    # official common/config.py parses sys.argv and sets CUDA_VISIBLE_DEVICES at import time
    monkeypatch.setattr(sys, "argv", ["pytest"])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    from common.config import DefaultConfigs

    return DefaultConfigs


def test_data_defaults_match_official_config(monkeypatch):
    official = _official_default_configs(monkeypatch)
    for key, value in OFFICIAL_DEFAULTS.items():
        assert getattr(official, key) == value, key


def test_base_yaml_matches_official_training_defaults(monkeypatch):
    official = _official_default_configs(monkeypatch)
    cfg = load_config(os.path.join(REPO, "configs", "base.yaml"))
    for key in ["optim", "lr", "beta1", "nepoch", "earlystop", "earlystop_epoch", "save_latest_freq",
                "save_epoch_freq", "batch_size", "init_gain", "pretrained", "seed"]:
        assert getattr(cfg, key) == getattr(official, key), key


def test_config_inheritance_and_overrides():
    cfg = load_config(os.path.join(REPO, "configs", "resnet50_custom.yaml"), ["branch=diffrecon", "datasets_test=[adm,sdv1]"])
    assert cfg.model == "resnet50_custom" and cfg.lr == 0.0001
    assert cfg.datasets_test == ["adm", "sdv1"] and cfg.exp_name == "resnet50_custom_diffrecon"
    with pytest.raises(ValueError):
        load_config(os.path.join(REPO, "configs", "resnet50.yaml"), ["not_a_key=1"])


def test_custom_resnet_starts_identical_to_official():
    official = build_model("resnet50", pretrained=False)
    custom = build_model("resnet50_custom", pretrained=False)
    sd_o, sd_c = official.state_dict(), custom.state_dict()
    assert {k: v.shape for k, v in sd_o.items()} == {k: v.shape for k, v in sd_c.items()}
    custom.load_state_dict(sd_o)
    official.eval(), custom.eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        assert torch.allclose(official(x), custom(x), atol=1e-5)
    assert custom(x).shape == (2, 1)


@pytest.fixture
def tiny_features(tmp_path):
    rng = np.random.default_rng(0)
    for split in ("train", "val", "test"):
        for cls, level in (("real", 60), ("adm", 10)):
            d = tmp_path / split / cls
            d.mkdir(parents=True)
            for i in range(8):
                img = rng.normal(level, 10, (256, 300, 3)).clip(0, 255).astype(np.uint8)
                cv2.imwrite(str(d / f"{i}.png"), img)
    return str(tmp_path)


def test_eval_loader_is_official_preprocessing(tiny_features):
    dcfg = make_data_cfg(tiny_features, ["real", "adm"], ["adm"], batch_size=4, num_workers=0)
    vcfg = eval_cfg(dcfg, "test")
    from common.datasets import create_dataloader

    loader = create_dataloader(vcfg)
    imgs, labels = next(iter(loader))
    path = loader.dataset.samples[0][0]
    expected = T.Compose([
        T.Resize(256, interpolation=T.InterpolationMode.BILINEAR), T.CenterCrop(224), T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])(Image.open(path).convert("RGB"))
    assert imgs.shape == (4, 3, 224, 224)
    assert torch.allclose(imgs[0], expected, atol=1e-6)
    assert loader.dataset.class_to_idx == {"real": 0, "adm": 1}


def test_trainer_reduces_loss(tiny_features):
    torch.manual_seed(0)
    dcfg = make_data_cfg(tiny_features, ["real", "adm"], ["adm"], batch_size=8, num_workers=0)
    loader = train_loader(dcfg)
    assert len(loader.dataset) == 16
    cfg = SimpleNamespace(optim="adam", lr=1e-4, beta1=0.9)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainer = Trainer(build_model("resnet50", pretrained=False), cfg, ckpt_dir=tiny_features, device=device)
    losses = [trainer.step(x, y) for _ in range(6) for x, y in loader]
    assert np.mean(losses[-4:]) < np.mean(losses[:4])
    assert trainer.adjust_learning_rate() and abs(trainer.lr - 1e-5) < 1e-12
    path = trainer.save_networks("best")
    assert set(torch.load(path, map_location="cpu")) == {"model", "optimizer", "total_steps"}
