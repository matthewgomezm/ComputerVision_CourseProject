"""Build a seeded random subset of a DATA_ROOT split as file symlinks (no copying).

Reconstruction costs ~3 s/img on one RTX 6000 Ada, so the full 80k LSUN-Bedroom train
split (~70 h) is subsampled. Output names are basenames, so features of the subset land
in the same FEATURE_ROOT tree as a full run would.

Usage:
    python scripts/make_subset.py --src data/lsun_bedroom --dst data/lsun_bedroom_10k \
        --split train --classes real,adm --n 10000 --seed 0
"""

import argparse
import os
import random

IMG_EXTS = (".png", ".jpg", ".jpeg", ".gif")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="source DATA_ROOT (<split>/<class>/*)")
    ap.add_argument("--dst", required=True, help="output DATA_ROOT")
    ap.add_argument("--split", default="train")
    ap.add_argument("--classes", default="real,adm")
    ap.add_argument("--n", type=int, required=True, help="images per class")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    for cls in [c.strip() for c in args.classes.split(",") if c.strip()]:
        src_dir = os.path.join(args.src, args.split, cls)
        files = sorted(f for f in os.listdir(src_dir) if f.lower().endswith(IMG_EXTS))
        if len(files) < args.n:
            raise SystemExit(f"{src_dir}: only {len(files)} images, need {args.n}")
        pick = sorted(random.Random(f"{args.seed}-{cls}").sample(files, args.n))
        dst_dir = os.path.join(args.dst, args.split, cls)
        os.makedirs(dst_dir, exist_ok=True)
        for f in pick:
            link = os.path.join(dst_dir, f)
            if not os.path.lexists(link):
                os.symlink(os.path.realpath(os.path.join(src_dir, f)), link)
        with open(os.path.join(args.dst, f"{args.split}_{cls}_files.txt"), "w") as fh:
            fh.write("\n".join(pick) + "\n")
        print(f"{args.split}/{cls}: {args.n} of {len(files)} -> {dst_dir}")


if __name__ == "__main__":
    main()
