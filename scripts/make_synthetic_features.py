"""Make a small synthetic feature set for testing the classifier code without real data.

Writes <out>/{dire,diffrecon}/{train,val,test}/{real,<gens>}/*.png (256x256), laid out like
real extracted features. Following DIRE's observation that real images reconstruct worse,
"real" maps get brighter residual noise than the fakes. The task is easy on purpose,
so a working pipeline should reach near-perfect accuracy within a few epochs.

    python scripts/make_synthetic_features.py --out /tmp/synth --n 64
"""

import argparse
import os

import cv2
import numpy as np


def make_map(rng, real: bool, branch: str) -> np.ndarray:
    level = (40 if real else 15) if branch == "dire" else (150 if real else 128)
    spread = 20 if branch == "dire" else 10
    img = rng.normal(level, spread, (256, 256, 3))
    return img.clip(0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=64, help="images per class per split")
    ap.add_argument("--test_gens", default="adm,sdv1")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    gens = {"train": ["real", "adm"], "val": ["real", "adm"], "test": ["real", *args.test_gens.split(",")]}
    for split, classes in gens.items():
        for cls in classes:
            for i in range(args.n):
                name = f"{cls}_{i:04d}.png"
                for branch in ("dire", "diffrecon"):
                    d = os.path.join(args.out, branch, split, cls)
                    os.makedirs(d, exist_ok=True)
                    cv2.imwrite(os.path.join(d, name), make_map(rng, cls == "real", branch))
    print(f"synthetic features: {args.out}/{{dire,diffrecon}}/{{train,val,test}}/...")


if __name__ == "__main__":
    main()
