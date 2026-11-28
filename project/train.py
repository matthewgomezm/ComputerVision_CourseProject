"""Train a real-vs-fake classifier on one residual branch (dire = Δ, diffrecon = Δ²).

PROVENANCE: adapted from the official DID ``detector/train.py`` + ``common/trainer.py``
(commit 317b36f). Kept identical:
  * data: official ``create_dataloader`` (train) and ``validate`` (val) — see project/data.py
  * loss BCEWithLogits; Adam(lr, betas=(beta1, 0.999)) or SGD(momentum .9, wd 5e-4)
  * after every epoch: validate, official ``EarlyStopping`` on val ACC (patience, delta -0.001);
    on trigger lr /= 10 and a new EarlyStopping(delta -0.002); stop once lr < 1e-6
  * checkpoints {"model", "optimizer", "total_steps"} as model_epoch_{best,latest,N}.pth
Changed (ours): any model from project.models; YAML config; seeding (the official
seed is never applied); wandb instead of tensorboardX; optional test after training.

    python -m project.train --config configs/resnet50.yaml branch=dire
"""

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import yaml
from tqdm import tqdm

import project  # noqa: F401  (puts official_did/ on sys.path)
from common.earlystop import EarlyStopping  # official, unmodified
from common.eval import validate  # official, unmodified
from project.config import dataset_root, exp_dir, load_config
from project.data import eval_cfg, make_data_cfg, train_loader
from project.models import build_model
from project.wandb_utils import init_run


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Trainer:
    """Same optimizer / LR-drop / checkpoint behavior as the official ``common.trainer.Trainer``,
    but for any model (the official one can only build ResNets)."""

    def __init__(self, model: nn.Module, cfg, ckpt_dir: str, device: torch.device):
        self.model = model.to(device)
        self.device = device
        self.ckpt_dir = ckpt_dir
        self.total_steps = 0
        self.loss_fn = nn.BCEWithLogitsLoss()
        if cfg.optim == "adam":
            self.optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, betas=(cfg.beta1, 0.999))
        elif cfg.optim == "sgd":
            self.optimizer = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=0.9, weight_decay=5e-4)
        else:
            raise ValueError("optim should be [adam, sgd]")

    @property
    def lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]

    def step(self, imgs: torch.Tensor, labels: torch.Tensor) -> float:
        self.total_steps += 1
        output = self.model(imgs.to(self.device))
        loss = self.loss_fn(output.squeeze(1), labels.to(self.device).float())
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def adjust_learning_rate(self, min_lr=1e-6) -> bool:
        for group in self.optimizer.param_groups:
            group["lr"] /= 10.0
            if group["lr"] < min_lr:
                return False
        return True

    def save_networks(self, epoch) -> str:
        # Called by the official EarlyStopping with epoch="best".
        path = os.path.join(self.ckpt_dir, f"model_epoch_{epoch}.pth")
        torch.save(
            {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(), "total_steps": self.total_steps},
            path,
        )
        return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*", help="key=value config overrides")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = exp_dir(cfg)
    ckpt_dir = os.path.join(out_dir, "ckpt")
    os.makedirs(ckpt_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(vars(cfg), f, sort_keys=False)

    root = dataset_root(cfg)
    dcfg = make_data_cfg(root, cfg.datasets, cfg.datasets_val, batch_size=cfg.batch_size, num_workers=cfg.num_workers)
    loader = train_loader(dcfg)
    val_cfg = eval_cfg(dcfg, "val")
    n_train = len(loader.dataset)
    print(f"[train] {cfg.exp_name}: {n_train} train images from {root}/train, classes {cfg.datasets}")

    run = init_run(job_type="train", name=cfg.exp_name, group=cfg.model,
                   config={**vars(cfg), "dataset_root": root, "n_train": n_train})
    run.define_metric("epoch")
    run.define_metric("val/*", step_metric="epoch")

    trainer = Trainer(build_model(cfg.model, pretrained=cfg.pretrained, init_gain=cfg.init_gain), cfg, ckpt_dir, device)
    early_stopping = EarlyStopping(patience=cfg.earlystop_epoch, delta=-0.001, verbose=True)
    best = {"val/ACC": -1.0}
    t0 = time.time()

    for epoch in range(cfg.nepoch):
        trainer.model.train()
        for imgs, labels in tqdm(loader, desc=f"epoch {epoch}", dynamic_ncols=True):
            loss = trainer.step(imgs, labels)
            run.log({"train/loss": loss, "train/lr": trainer.lr, "epoch": epoch}, step=trainer.total_steps)
            if trainer.total_steps % cfg.save_latest_freq == 0:
                trainer.save_networks("latest")
        if epoch % cfg.save_epoch_freq == 0:
            trainer.save_networks("latest")
            trainer.save_networks(epoch)

        # Validation (official validate: threshold 0.5)
        trainer.model.eval()
        val = validate(trainer.model, val_cfg)
        val_log = {f"val/{k}": float(v) for k, v in val.items()}
        print(f"(Val @ epoch {epoch}) " + ", ".join(f"{k}: {v:.4f}" for k, v in val.items()) + f", lr {trainer.lr:g}")
        if val_log["val/ACC"] > best["val/ACC"]:
            best = {**val_log, "best_epoch": epoch}
        run.log({**val_log, "epoch": epoch, "val/lr": trainer.lr}, step=trainer.total_steps)

        if cfg.earlystop:
            early_stopping(val["ACC"], trainer)
            if early_stopping.early_stop:
                if trainer.adjust_learning_rate():
                    print("Learning rate dropped by 10, continue training...")
                    early_stopping = EarlyStopping(patience=cfg.earlystop_epoch, delta=-0.002, verbose=True)
                else:
                    print("Early stopping.")
                    break
    if not cfg.earlystop:
        trainer.save_networks("best")  # official saves 'best' only via early stopping
    trainer.save_networks("latest")

    summary = {**best, "epochs_run": epoch + 1, "total_steps": trainer.total_steps, "train_minutes": (time.time() - t0) / 60}
    run.summary.update(summary)
    with open(os.path.join(out_dir, "train_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[train] done: {json.dumps(summary)}")

    if cfg.test_after_train:
        from project.evaluate import evaluate_checkpoint

        evaluate_checkpoint(cfg, os.path.join(ckpt_dir, "model_epoch_best.pth"), run=run)
    run.finish()


if __name__ == "__main__":
    main()
