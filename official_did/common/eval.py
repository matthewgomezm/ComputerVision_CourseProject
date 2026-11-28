import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from common.datasets import create_dataloader
from common.utils import to_cuda


def _with_real(datasets):
    if datasets is None:
        datasets = []
    if isinstance(datasets, str):
        datasets = datasets.strip()
        if datasets.startswith("[") and datasets.endswith("]"):
            datasets = datasets[1:-1]
        datasets = [item.strip() for item in datasets.split(",") if item.strip()]
    else:
        datasets = [str(item).strip() for item in datasets if str(item).strip()]
    return datasets if any(item.lower() == "real" for item in datasets) else ["real", *datasets]


def get_val_cfg(cfg, split="val", copy=True, root_keys=("dataset_root",)):
    if copy:
        from copy import deepcopy

        val_cfg = deepcopy(cfg)
    else:
        val_cfg = cfg

    for key in root_keys:
        root = getattr(val_cfg, key, "")
        if root:
            setattr(val_cfg, key, os.path.join(root, split))

    val_cfg.datasets = _with_real(cfg.datasets_test)
    val_cfg.isTrain = False
    val_cfg.aug_resize = True
    val_cfg.aug_crop = False
    val_cfg.aug_flip = False
    val_cfg.aug_norm = True
    val_cfg.blur_prob = 0.0
    val_cfg.jpg_prob = 0.0
    val_cfg.rz_interp = ["bilinear"]
    val_cfg.serial_batches = True
    val_cfg.jpg_method = ["pil"]

    if len(val_cfg.blur_sig) == 2:
        b_sig = val_cfg.blur_sig
        val_cfg.blur_sig = [(b_sig[0] + b_sig[1]) / 2]
    if len(val_cfg.jpg_qual) != 1:
        j_qual = val_cfg.jpg_qual
        val_cfg.jpg_qual = [int((j_qual[0] + j_qual[-1]) / 2)]
    return val_cfg


def validate(model: nn.Module, cfg, return_per_sample=False):
    base_loader = create_dataloader(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if return_per_sample:
        base_ds = base_loader.dataset

        class WithRelpathDataset(torch.utils.data.Dataset):
            def __init__(self, base):
                self.base = base
                self.root = getattr(base, "root", cfg.dataset_root)
                self._samples = getattr(base, "samples", None) or getattr(base, "imgs", None)

            def __len__(self):
                return len(self.base)

            def __getitem__(self, idx):
                item = self.base[idx]
                if isinstance(item, (tuple, list)) and len(item) >= 3:
                    img, label, rel = item[0], item[1], str(item[2])
                else:
                    img, label = item
                    if self._samples is None:
                        return img, label
                    abs_path = self._samples[idx][0]
                    rel = os.path.relpath(abs_path, self.root).replace(os.sep, "/")
                return img, label, rel

        loader = DataLoader(
            WithRelpathDataset(base_ds),
            batch_size=base_loader.batch_size,
            shuffle=False,
            num_workers=base_loader.num_workers,
            pin_memory=getattr(base_loader, "pin_memory", False),
            drop_last=False,
        )
    else:
        loader = base_loader

    model.eval()
    y_true_list = []
    y_pred_list = []
    relpaths_all = []

    with torch.no_grad():
        for data in loader:
            if isinstance(data, (list, tuple)) and len(data) == 3:
                imgs, labels, relpaths = data
                meta = None
            else:
                imgs, labels, meta = data if len(data) == 3 else (*data, None)
                relpaths = None

            imgs = to_cuda(imgs, device)
            meta = to_cuda(meta, device)

            try:
                logits = model(imgs, meta)
            except TypeError:
                logits = model(imgs)
            probs = logits.sigmoid().flatten()

            y_true_list.extend(labels.flatten().tolist())
            y_pred_list.extend(probs.tolist())

            if return_per_sample:
                if relpaths is not None:
                    relpaths_all.extend([str(r) for r in relpaths])
                else:
                    relpaths_all.extend(["" for _ in range(len(probs))])

    y_true = np.array(y_true_list)
    y_pred = np.array(y_pred_list)

    if return_per_sample:
        return {
            "relpath": relpaths_all,
            "y_true": y_true,
            "y_pred": y_pred,
        }

    return metrics(y_true, y_pred, thr=0.5, verbose=getattr(cfg, "debug_data", False))


def metrics(y_true, y_pred, thr=0.5, tpr_target=None, verbose=False):
    from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score, roc_curve

    if verbose:
        print(f"[DEBUG] All samples (true label, pred > {thr}, raw pred):")
        print(y_true)
        print(y_pred > thr)

    r_acc = accuracy_score(y_true[y_true == 0], y_pred[y_true == 0] > thr)
    f_acc = accuracy_score(y_true[y_true == 1], y_pred[y_true == 1] > thr)
    acc = accuracy_score(y_true, y_pred > thr)
    ap = average_precision_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_pred)

    results = {
        "ACC": acc,
        "AP": ap,
        "AUC": auc,
        "R_ACC": r_acc,
        "F_ACC": f_acc,
    }

    if tpr_target is not None:
        fpr_at_tpr = float("nan")
        try:
            fpr, tpr, _ = roc_curve(y_true, y_pred)
            if np.max(tpr) >= tpr_target:
                fpr_at_tpr = float(np.interp(tpr_target, tpr, fpr))
        except Exception:
            pass
        results[f"FPR@TPR{int(tpr_target * 100)}"] = fpr_at_tpr

    return results
