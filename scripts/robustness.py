import argparse
import csv
import os
import sys
from multiprocessing import Pool

import cv2

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))
import project  # noqa: F401  (puts official_did/ on sys.path)
from project.config import load_config, resolve
from project.fusion import run_fusion

SETTINGS = ["clean", "jpeg75", "jpeg50", "blur1", "blur2", "noise5", "resize0.5"]
MODELS = ["resnet50", "hf_resnet"]
BRANCHES = ["dire", "diffrecon"]
CLASSES = ["real", "adm"]
MODES = ["DIRE", "DIFF", "ANY", "SUP"]
KEYS = ["ACC", "AP", "AUC", "R_ACC", "F_ACC"]


def stems(subset_dir):
    return {c: [os.path.splitext(l.strip())[0] for l in open(os.path.join(subset_dir, f"subset_{c}.txt")) if l.strip()]
            for c in CLASSES}


def _to_jpeg(job):
    src, dst = job
    if not os.path.exists(dst):
        cv2.imwrite(dst, cv2.imread(src), [cv2.IMWRITE_JPEG_QUALITY, 95])  # cv2 default, as for the real maps


def build_matched(setting, subset, matched_root, clean_root, robust_root):
    """Fill <matched_root>/<setting>/<branch>/test/<class>/<stem>.jpg. Returns False if maps are missing."""
    jobs = []
    for b in BRANCHES:
        for c in CLASSES:
            out = os.path.join(matched_root, setting, b, "test", c)
            os.makedirs(out, exist_ok=True)
            for s in subset[c]:
                dst = os.path.join(out, s + ".jpg")
                if setting == "clean":  # already JPEG q95 in the format-matched tree
                    src = os.path.join(clean_root, b, "test", c, s + ".jpg")
                    if not os.path.exists(src):
                        return False
                    if not os.path.lexists(dst):
                        os.symlink(os.path.abspath(src), dst)
                else:
                    src = os.path.join(robust_root, setting, b, "test", c, s + ".png")
                    if not os.path.exists(src):
                        return False
                    jobs.append((src, dst))
    with Pool(16) as p:
        p.map(_to_jpeg, jobs, chunksize=32)
    return True


GROUPS = [("Clean", ["clean"]), ("JPEG", ["jpeg75", "jpeg50"]), ("Blur", ["blur1", "blur2"]),
          ("Noise", ["noise5"]), ("Resize", ["resize0.5"])]
TICKS = {"clean": "none", "jpeg75": "q75", "jpeg50": "q50", "blur1": "σ=1", "blur2": "σ=2",
         "noise5": "σ=5", "resize0.5": "½ → 1"}
MODEL_STYLE = {"resnet50": ("ResNet-50", "#2a78d6"), "hf_resnet": ("HF-ResNet (ours)", "#eb6834")}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def _positions(rows):
    """x position per setting, with a gap between damage groups."""
    xs, groups, x = {}, [], 0.0
    for name, members in GROUPS:
        present = [s for s in members if any(r["setting"] == s for r in rows)]
        if not present:
            continue
        start = x
        for s in present:
            xs[s] = x
            x += 1
        groups.append((name, start, x - 1))
        x += 0.6
    return xs, groups


def _axes_style(ax, xs, groups, ylabel):
    ax.set_facecolor(SURFACE)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, length=0, labelsize=10)
    ax.set_xticks(list(xs.values()), [TICKS[s] for s in xs])
    for name, a, b in groups:  # damage-type label under its ticks
        ax.text((a + b) / 2, -0.13, name, transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=11, fontweight="bold", color=INK)
    ax.set_ylabel(ylabel, color=INK2, fontsize=10)


def _val(rows, setting, model, mode, key):
    return next(r[key] for r in rows if r["setting"] == setting and r["model"] == model and r["mode"] == mode)


def plot(rows, path):
    """Two slide figures: AUC per branch (robustness.png) and real/fake accuracy (robustness_errors.png)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": SURFACE})
    xs, groups = _positions(rows)
    w = 0.38

    # 1) AUC: does the score still rank fakes above reals?
    panels = [("DIRE", "Δ (DIRE)"), ("DIFF", "Δ² (DiffRecon)"), ("ANY", "Fusion (ANY)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, (mode, title) in zip(axes, panels):
        for i, (m, (label, col)) in enumerate(MODEL_STYLE.items()):
            off = (i - 0.5) * (w + 0.03)
            for s, x in xs.items():
                ax.bar(x + off, _val(rows, s, m, mode, "AUC"), w, color=col, label=label if s == "clean" else None)
        ax.axhline(0.5, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
        ax.set_ylim(0.2, 1.0)
        ax.set_title(title, color=INK, fontsize=12, loc="left")
        _axes_style(ax, xs, groups, "AUC" if ax is axes[0] else "")
    axes[-1].text(1.0, 0.5, " chance", transform=axes[-1].get_yaxis_transform(), color=INK2, fontsize=9, va="center")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False, fontsize=10)
    fig.suptitle("Detection AUC under image damage (500 real + 500 fake)", x=0.01, ha="left", fontsize=14, color=INK)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    fig.savefig(path, dpi=200)
    plt.close(fig)

    # 2) Which class absorbs the errors? Real vs fake accuracy for the ANY fusion.
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, (m, (label, col)) in zip(axes, MODEL_STYLE.items()):
        for s, x in xs.items():
            ax.bar(x - (w + 0.03) / 2, _val(rows, s, m, "ANY", "R_ACC"), w, color=col,
                   label="real images" if s == "clean" else None)
            ax.bar(x + (w + 0.03) / 2, _val(rows, s, m, "ANY", "F_ACC"), w, color=SURFACE, edgecolor=col,
                   hatch="////", linewidth=1.2, label="fake images" if s == "clean" else None)
        ax.set_ylim(0, 1.0)
        ax.set_title(label, color=INK, fontsize=12, loc="left")
        ax.legend(loc="lower left", bbox_to_anchor=(0.55, 1.0), ncol=2, frameon=False, fontsize=10)
        _axes_style(ax, xs, groups, "Accuracy (thr 0.5)" if ax is axes[0] else "")
    fig.suptitle("Fusion (ANY) accuracy per class: JPEG/blur/resize hide fakes, noise flags reals",
                 x=0.01, ha="left", fontsize=14, color=INK)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    fig.savefig(path.replace(".png", "_errors.png"), dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subset_dir", default="data/robust")
    ap.add_argument("--robust_root", default="features/robust")
    ap.add_argument("--clean_root", default="features/lsun_bedroom_jpegmatched")
    ap.add_argument("--matched_root", default="features/robust_matched")
    ap.add_argument("--ckpt_root", default="runs/jpegmatched")
    ap.add_argument("--out", default="runs/jpegmatched/robustness")
    ap.add_argument("--no_wandb", action="store_true")
    ap.add_argument("--plot_only", action="store_true", help="redraw figures from <out>/robustness.csv")
    args = ap.parse_args()

    if args.plot_only:
        out = resolve(args.out)
        rows = [{**r, **{k: float(r[k]) for k in KEYS}} for r in csv.DictReader(open(os.path.join(out, "robustness.csv")))]
        plot(rows, os.path.join(out, "robustness.png"))
        print(f"[robustness] redrew figures in {out}")
        return

    subset = stems(resolve(args.subset_dir))
    out = resolve(args.out)
    os.makedirs(out, exist_ok=True)
    rows = []
    for setting in SETTINGS:
        if not build_matched(setting, subset, resolve(args.matched_root), resolve(args.clean_root), resolve(args.robust_root)):
            print(f"[robustness] {setting}: maps not complete yet, skipped")
            continue
        for m in MODELS:
            cfg = load_config(resolve(f"configs/{m}.yaml"), [
                f"feature_root={os.path.join(resolve(args.matched_root), setting)}",
                f"runs_root={os.path.join(out, setting)}",
            ])
            ck = {b: os.path.join(resolve(args.ckpt_root), f"{m}_{b}", "ckpt", "model_epoch_best.pth") for b in BRANCHES}
            print(f"=== {setting} / {m}")
            for r in run_fusion(cfg, ck["dire"], ck["diffrecon"]):
                gen, mode, thr, *vals = r
                if gen != "mean" and thr == 0.5 and mode in MODES:
                    rows.append({"setting": setting, "model": m, "mode": mode, **dict(zip(KEYS, vals[:len(KEYS)]))})

    csv_path, png_path = os.path.join(out, "robustness.csv"), os.path.join(out, "robustness.png")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["setting", "model", "mode", *KEYS])
        w.writeheader()
        w.writerows(rows)
    plot(rows, png_path)
    print(f"[robustness] wrote {csv_path} and {png_path}")

    if not args.no_wandb:
        import wandb

        from project.wandb_utils import init_run

        run = init_run(job_type="robustness", name="robustness", group="robustness",
                       config={"settings": sorted({r["setting"] for r in rows}), "n_per_class": len(subset["real"])})
        cols = ["setting", "model", "mode", *KEYS]
        run.log({"robustness/table": wandb.Table(columns=cols, data=[[r[c] for c in cols] for r in rows]),
                 "robustness/plot": wandb.Image(png_path)})
        run.finish()


if __name__ == "__main__":
    main()
