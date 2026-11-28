"""DID fused evaluation: combine the Δ (dire) and Δ² (diffrecon) classifiers per image.

PROVENANCE: adapted from the official DID ``fusion/evaluate.py`` (commit 317b36f). Kept
identical: per-sample probabilities from official ``validate(return_per_sample=True)`` on
both feature roots, matched by relative path; ANY = max(p_dire, p_diff) (fake if either
branch says fake), SUP = min (fake only if both do); official ``metrics(thr, tpr_target=0.95)``.
Added (ours): several modes/thresholds in one run, single-branch rows at the same threshold,
a "mean" row, wandb table, per-file CSV with both modes.

Uses runs/<model>_dire and runs/<model>_diffrecon checkpoints by default:
    python -m project.fusion --config configs/resnet50.yaml datasets_test=[adm,sdv1]
"""

import argparse
import csv
import os

import numpy as np

import project  # noqa: F401  (puts official_did/ on sys.path)
from common.eval import metrics, validate  # official, unmodified
from project.config import dataset_root, exp_dir, load_config
from project.data import eval_cfg, make_data_cfg
from project.evaluate import load_model, write_csv

FUSION_FN = {"ANY": np.maximum, "SUP": np.minimum}
KEYS = ["ACC", "AP", "AUC", "R_ACC", "F_ACC", "FPR@TPR95"]


def per_sample_scores(model, cfg, branch: str, gen: str, split: str):
    root = dataset_root(cfg, branch)
    dcfg = make_data_cfg(root, cfg.datasets, cfg.datasets_test, batch_size=cfg.batch_size, num_workers=cfg.num_workers)
    res = validate(model, eval_cfg(dcfg, split, generator=gen), return_per_sample=True)
    return {rel: (int(t), float(p)) for rel, t, p in zip(res["relpath"], res["y_true"], res["y_pred"]) if rel}


def run_fusion(cfg, ckpt_dire: str, ckpt_diff: str, run=None, split: str = "test"):
    model_dire = load_model(cfg.model, ckpt_dire)
    model_diff = load_model(cfg.model, ckpt_diff)
    out_dir = os.path.join(exp_dir(cfg, f"{cfg.model}_fusion"), split)
    rows, per_gen = [], {}

    for gen in cfg.datasets_test:
        s_dire = per_sample_scores(model_dire, cfg, "dire", gen, split)
        s_diff = per_sample_scores(model_diff, cfg, "diffrecon", gen, split)
        keys = sorted(k for k in set(s_dire) & set(s_diff) if s_dire[k][0] == s_diff[k][0])
        if not keys:
            raise RuntimeError(f"No matching samples between dire/ and diffrecon/ for '{gen}'")
        y = np.array([s_dire[k][0] for k in keys])
        p_dire = np.array([s_dire[k][1] for k in keys])
        p_diff = np.array([s_diff[k][1] for k in keys])

        scores = {"DIRE": p_dire, "DIFF": p_diff, **{m: FUSION_FN[m](p_dire, p_diff) for m in cfg.fusion_modes}}
        for thr in cfg.fusion_thresholds:
            for mode, s in scores.items():
                m = metrics(y, s, thr, tpr_target=0.95)
                rows.append([gen, mode, thr, *[float(m[k]) for k in KEYS]])
                per_gen.setdefault((mode, thr), []).append(rows[-1])
                print(f"[{mode:4s} thr={thr}] {gen}: ACC {m['ACC']:.4f}  AP {m['AP']:.4f}  R_ACC {m['R_ACC']:.4f}  F_ACC {m['F_ACC']:.4f}")

        perfile = os.path.join(out_dir, "perfile", f"{gen}.csv")
        os.makedirs(os.path.dirname(perfile), exist_ok=True)
        with open(perfile, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["key", "y_true", "p_dire", "p_diff"])
            w.writerows([k, int(t), a, b] for k, t, a, b in zip(keys, y, p_dire, p_diff))

    for (mode, thr), gen_rows in per_gen.items():
        rows.append(["mean", mode, thr, *np.nanmean([r[3:] for r in gen_rows], axis=0).tolist()])

    header = ["TestSet", "mode", "threshold", *KEYS]
    write_csv(os.path.join(out_dir, f"{cfg.model}_fusion.csv"), header, rows)
    if run is not None:
        import wandb

        run.log({f"{split}/fusion_table": wandb.Table(columns=header, data=rows)})
        run.summary.update({f"{split}/mean/{r[1]}@{r[2]}/ACC": r[3] for r in rows if r[0] == "mean"})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt_dire", default=None, help="default: runs/<model>_dire/ckpt/model_epoch_best.pth")
    ap.add_argument("--ckpt_diff", default=None, help="default: runs/<model>_diffrecon/ckpt/model_epoch_best.pth")
    ap.add_argument("--split", default="test")
    ap.add_argument("overrides", nargs="*", help="key=value config overrides")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    best = "ckpt/model_epoch_best.pth"
    ckpt_dire = args.ckpt_dire or os.path.join(exp_dir(cfg, f"{cfg.model}_dire"), best)
    ckpt_diff = args.ckpt_diff or os.path.join(exp_dir(cfg, f"{cfg.model}_diffrecon"), best)
    from project.wandb_utils import init_run

    run = init_run(job_type="fusion", name=f"{cfg.model}_fusion", group=cfg.model,
                   config={**vars(cfg), "ckpt_dire": ckpt_dire, "ckpt_diff": ckpt_diff})
    run_fusion(cfg, ckpt_dire, ckpt_diff, run=run, split=args.split)
    run.finish()


if __name__ == "__main__":
    main()
