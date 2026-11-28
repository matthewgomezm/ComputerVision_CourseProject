"""Test a trained classifier: each generator in datasets_test vs. real, on the test split.

PROVENANCE: adapted from the official DID ``detector/test.py`` (commit 317b36f). Kept
identical: official ``validate`` (threshold 0.5) per generator paired with real, metrics
ACC / AP / AUC / R_ACC (real acc) / F_ACC (fake acc), CSV columns. Added (ours): a "mean"
row over generators, any model from project.models, wandb table.

    python -m project.evaluate --config configs/resnet50.yaml branch=dire datasets_test=[adm,sdv1]
    (checkpoint defaults to runs/<exp_name>/ckpt/model_epoch_best.pth; override with --ckpt)
"""

import argparse
import csv
import os

import numpy as np
import torch

import project  # noqa: F401  (puts official_did/ on sys.path)
from common.eval import validate  # official, unmodified
from project.config import dataset_root, exp_dir, load_config
from project.data import eval_cfg, make_data_cfg
from project.models import build_model

METRIC_KEYS = ["ACC", "AP", "AUC", "R_ACC", "F_ACC"]


def load_model(model_name: str, ckpt_path: str, device=None) -> torch.nn.Module:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_name, pretrained=False)
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def write_csv(path: str, header, rows) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([header, *rows])


def evaluate_checkpoint(cfg, ckpt_path: str, run=None, split: str = "test"):
    """Returns {generator: metrics}; writes runs/<exp>/test/<exp>_<ckpt>.csv; logs to ``run``."""
    model = load_model(cfg.model, ckpt_path)
    root = dataset_root(cfg)
    dcfg = make_data_cfg(root, cfg.datasets, cfg.datasets_test, batch_size=cfg.batch_size, num_workers=cfg.num_workers)
    results = {}
    for gen in cfg.datasets_test:
        res = validate(model, eval_cfg(dcfg, split, generator=gen))
        results[gen] = {k: float(res[k]) for k in METRIC_KEYS}
        print(f"[{split}] {gen}: " + ", ".join(f"{k} {v:.4f}" for k, v in results[gen].items()))
    results["mean"] = {k: float(np.mean([results[g][k] for g in cfg.datasets_test])) for k in METRIC_KEYS}

    ckpt_name = os.path.basename(ckpt_path).replace(".pth", "")
    rows = [[g, *[results[g][k] for k in METRIC_KEYS]] for g in results]
    write_csv(os.path.join(exp_dir(cfg), split, f"{cfg.exp_name}_{ckpt_name}.csv"), ["TestSet", *METRIC_KEYS], rows)

    if run is not None:
        import wandb

        run.log({f"{split}/table": wandb.Table(columns=["TestSet", *METRIC_KEYS], data=rows)})
        run.summary.update({f"{split}/{g}/{k}": v for g, m in results.items() for k, v in m.items()})
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", default=None, help="default: runs/<exp_name>/ckpt/model_epoch_best.pth")
    ap.add_argument("--split", default="test")
    ap.add_argument("overrides", nargs="*", help="key=value config overrides")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    ckpt = args.ckpt or os.path.join(exp_dir(cfg), "ckpt", "model_epoch_best.pth")
    from project.wandb_utils import init_run

    run = init_run(job_type="evaluate", name=f"{cfg.exp_name}/eval", group=cfg.model, config={**vars(cfg), "ckpt": ckpt})
    evaluate_checkpoint(cfg, ckpt, run=run, split=args.split)
    run.finish()


if __name__ == "__main__":
    main()
