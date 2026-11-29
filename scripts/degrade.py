import argparse
import io
import os
import random

import numpy as np
from PIL import Image, ImageFilter

IMG_EXTS = (".png", ".jpg", ".jpeg")


def jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def blur(img: Image.Image, sigma: float) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius=sigma))


def noise(img: Image.Image, sigma: float, rng: np.random.Generator) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32) + rng.normal(0.0, sigma, (img.height, img.width, 3))
    return Image.fromarray(np.clip(np.round(arr), 0, 255).astype(np.uint8))


def resize(img: Image.Image, scale: float) -> Image.Image:
    small = img.resize((round(img.width * scale), round(img.height * scale)), Image.BICUBIC)
    return small.resize(img.size, Image.BICUBIC)


SETTINGS = {
    "jpeg75": lambda im, rng: jpeg(im, 75),
    "jpeg50": lambda im, rng: jpeg(im, 50),
    "blur1": lambda im, rng: blur(im, 1.0),
    "blur2": lambda im, rng: blur(im, 2.0),
    "noise5": lambda im, rng: noise(im, 5.0, rng),
    "resize0.5": lambda im, rng: resize(im, 0.5),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="test split dir with <class>/ subfolders")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--classes", default="real,adm")
    ap.add_argument("--n", type=int, default=500, help="images per class")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--settings", default=",".join(SETTINGS))
    args = ap.parse_args()

    settings = args.settings.split(",")
    for cls in args.classes.split(","):
        files = sorted(f for f in os.listdir(os.path.join(args.src, cls)) if f.lower().endswith(IMG_EXTS))
        chosen = sorted(random.Random(args.seed).sample(files, args.n))
        os.makedirs(args.dst, exist_ok=True)
        with open(os.path.join(args.dst, f"subset_{cls}.txt"), "w") as f:
            f.write("\n".join(chosen) + "\n")
        for name in settings:
            out = os.path.join(args.dst, name, "test", cls)
            os.makedirs(out, exist_ok=True)
            for i, fn in enumerate(chosen):
                rng = np.random.default_rng([args.seed, i])  # same noise per image across runs
                img = Image.open(os.path.join(args.src, cls, fn)).convert("RGB")
                SETTINGS[name](img, rng).save(os.path.join(out, os.path.splitext(fn)[0] + ".png"))
            print(f"{name}/{cls}: {len(chosen)} images")


if __name__ == "__main__":
    main()
