"""Arrange the DiffusionForensics release (DIRE repo) into DID's DATA_ROOT layout.

DIRE ships images as  <src>/<split>/<subset>/<class>/*.png
                e.g.  DiffusionForensics/images/train/lsun_bedroom/real/
DID expects           <dst>/<split>/<class>/*

This creates directory symlinks (no copying) and prints per-folder counts.

Usage:
    python scripts/prepare_diffusionforensics.py \
        --src /path/to/DiffusionForensics/images --subset lsun_bedroom --dst data/lsun_bedroom
"""

import argparse
import os
import sys

IMG_EXTS = (".png", ".jpg", ".jpeg", ".gif")  # what the official DID loader (official_did/) reads
SPLITS = ("train", "val", "test")


def count_images(d: str) -> int:
    return sum(1 for _, _, fs in os.walk(d, followlinks=True) for f in fs if f.lower().endswith(IMG_EXTS))


def find_subset_dir(src: str, split: str, subset: str):
    for cand in (os.path.join(src, split, subset), os.path.join(src, subset, split)):
        if os.path.isdir(cand):
            return cand
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="DiffusionForensics images root")
    ap.add_argument("--subset", default="lsun_bedroom", help="lsun_bedroom | imagenet | celebahq")
    ap.add_argument("--dst", required=True, help="output DATA_ROOT")
    ap.add_argument("--classes", default="", help="comma list to keep (default: all found)")
    args = ap.parse_args()

    keep = {c.strip() for c in args.classes.split(",") if c.strip()}
    found_any = False
    for split in SPLITS:
        subset_dir = find_subset_dir(args.src, split, args.subset)
        if subset_dir is None:
            print(f"[warn] no {split}/{args.subset} under {args.src}")
            continue
        for cls in sorted(os.listdir(subset_dir)):
            src_cls = os.path.join(subset_dir, cls)
            if not os.path.isdir(src_cls) or (keep and cls not in keep):
                continue
            dst_cls = os.path.join(args.dst, split, cls)
            os.makedirs(os.path.dirname(dst_cls), exist_ok=True)
            if os.path.islink(dst_cls):
                os.unlink(dst_cls)
            elif os.path.exists(dst_cls):
                print(f"[skip] {dst_cls} exists and is not a symlink")
                continue
            os.symlink(os.path.abspath(src_cls), dst_cls)
            found_any = True
            print(f"{split:5s} {cls:20s} {count_images(dst_cls):7d}  -> {src_cls}")

    if not found_any:
        sys.exit(f"No class folders linked; check --src/--subset (looked for <split>/{args.subset}/<class>).")


if __name__ == "__main__":
    main()
