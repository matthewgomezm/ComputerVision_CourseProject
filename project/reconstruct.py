"""Compute DID reconstruction errors for one directory of images.

PROVENANCE: adapted from the official DID code. Clean rewrite of
``reconstruct/recon_metrics.py`` (github.com/Qixinyi1122-lucky/DID, commit 317b36f) with the
same preprocessing, model, call order and residual math:

    1) DDIM inversion      x   -> x_T
    2) DDIM sampling       x_T -> x'          (first reconstruction)
    3) DDIM inversion      x'  -> x'_T
    4) DDIM sampling       x'_T -> x''        (second reconstruction)
    5) dire      = |x - x'|                   Delta(x)
       dire2     = |x' - x''|                 Delta(x')
       diffrecon = dire - dire2               Delta^2(x)

Differences from the original are operational only: single-process (no
torch.distributed), runs under ``torch.no_grad()``, skips images whose outputs
already exist (resumable), no ``.npy`` dumps, English comments, wandb logging
(our addition). Verified byte-identical to the original on a smoke test.

Example:
    python -m project.reconstruct --images_dir data/lsun_bedroom/test/real \
        --output_root features/lsun_bedroom --split_class test/real \
        --model_path models/lsun_bedroom.pt  (+ model flags, see scripts/extract_features.sh)
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

# Official DID code lives in <repo>/official_did/ (unmodified). Its modules import
# themselves as ``guided_diffusion``, so that folder goes on sys.path.
_OFFICIAL_DID = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "official_did")
sys.path.insert(0, os.path.abspath(_OFFICIAL_DID))

from guided_diffusion import dist_util  # noqa: E402  (official DID, unmodified)
from guided_diffusion.image_datasets import ImageDataset_for_reverse, _list_image_files_recursively  # noqa: E402
from guided_diffusion.script_util import (  # noqa: E402
    NUM_CLASSES,
    add_dict_to_argparser,
    args_to_dict,
    create_model_and_diffusion,
    model_and_diffusion_defaults,
)

from project.residuals import compute_residuals, fixed_vis_ranges, image_to_u8, to_u8_vis  # noqa: E402
from project.wandb_utils import init_run  # noqa: E402

OUTPUT_KINDS = ("recons", "recons2", "dire", "dire2", "diffrecon")


def reshape_image(imgs: torch.Tensor, image_size: int) -> torch.Tensor:
    """Ensure (N, 3, image_size, image_size); identical to the original helper."""
    if len(imgs.shape) == 3:
        imgs = imgs.unsqueeze(0)
    if imgs.shape[2] != imgs.shape[3]:
        imgs = transforms.CenterCrop(image_size)(imgs)
    if imgs.shape[2] != image_size:
        imgs = F.interpolate(imgs, size=(image_size, image_size), mode="bicubic")
    return imgs


def resolve_output_dirs(args) -> dict:
    """Map each output kind to its directory.

    With ``--output_root R --split_class S`` the layout is ``R/<kind>/S`` (e.g.
    ``features/lsun/dire/train/real``), which is what the detector's ImageFolder
    loader expects as ``dataset_root = R/<kind>``.
    """
    dirs = {}
    for kind in OUTPUT_KINDS:
        explicit = getattr(args, f"{kind}_dir")
        if explicit:
            dirs[kind] = explicit
        elif args.output_root:
            dirs[kind] = os.path.join(args.output_root, kind, args.split_class)
        else:
            raise ValueError(f"Set --output_root or --{kind}_dir")
    if not args.save_recons:
        dirs.pop("recons")
        dirs.pop("recons2")
    return dirs


def output_name(path: str, args) -> str:
    """Relative output filename for an input path (basename, optional parent subfolder)."""
    fn = os.path.basename(path)
    if args.force_png:
        fn = os.path.splitext(fn)[0] + ".png"
    if args.has_subfolder:
        fn = os.path.join(path.split("/")[-2], fn)
    return fn


def save_rgb(path: str, arr_hwc_u8: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not cv2.imwrite(path, cv2.cvtColor(arr_hwc_u8, cv2.COLOR_RGB2BGR)):
        raise IOError(f"cv2.imwrite failed for {path}")


def build_loader(args, files):
    # Same dataset class and DataLoader settings as load_data_for_reverse(deterministic=True),
    # but over an explicit (possibly resume-filtered) file list.
    dataset = ImageDataset_for_reverse(
        args.image_size, files, classes=None, shard=0, num_shards=1, random_crop=False, random_flip=False
    )
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=1, drop_last=False)


def sample_panels(x_u8, outputs, paths, max_n=4):
    """wandb images: per sample, [x | x' | x'' | dire | diffrecon] side by side."""
    import wandb

    kinds = [k for k in ("recons", "recons2", "dire", "diffrecon") if k in outputs]
    panels = []
    for i in range(min(max_n, len(paths))):
        row = np.concatenate([x_u8[i]] + [outputs[k][i] for k in kinds], axis=1)
        panels.append(wandb.Image(row, caption=f"{os.path.basename(paths[i])}: x | " + " | ".join(kinds)))
    return panels


@torch.no_grad()
def main():
    args = create_argparser().parse_args()
    out_dirs = resolve_output_dirs(args)
    for d in out_dirs.values():
        os.makedirs(d, exist_ok=True)

    all_files = _list_image_files_recursively(args.images_dir)
    if args.num_samples > 0:
        all_files = all_files[: args.num_samples]
    todo = [p for p in all_files if not os.path.exists(os.path.join(out_dirs["diffrecon"], output_name(p, args)))]
    print(f"[reconstruct] {args.images_dir}: {len(all_files)} images, {len(all_files) - len(todo)} already done, {len(todo)} to do")
    if not todo:
        return

    run = init_run(
        job_type="reconstruct",
        name=args.split_class or os.path.basename(os.path.normpath(args.images_dir)),
        group=args.wandb_group or (os.path.basename(os.path.normpath(args.output_root)) if args.output_root else None),
        config={**vars(args), "n_images_total": len(all_files), "n_images_todo": len(todo)},
    )

    if args.vis_mode == "fixed":
        ranges = fixed_vis_ranges(args.abs_d1, args.abs_d2, args.abs_final_diff)
    else:
        ranges = {k: (None, None) for k in ("dire", "dire2", "diffrecon")}

    # --- model: architecture from code, weights from the .pt checkpoint ---
    device = dist_util.dev()
    model, diffusion = create_model_and_diffusion(**args_to_dict(args, model_and_diffusion_defaults().keys()))
    model.load_state_dict(dist_util.load_state_dict(args.model_path, map_location="cpu"))
    model.to(device)
    if args.use_fp16:
        model.convert_to_fp16()
    model.eval()

    reverse_fn = diffusion.ddim_reverse_sample_loop
    sample_fn = diffusion.ddim_sample_loop if args.use_ddim else diffusion.p_sample_loop
    loop_kwargs = dict(clip_denoised=args.clip_denoised, device=device, real_step=args.real_step)

    def reconstruct(x, model_kwargs):
        latent = reverse_fn(model, x.shape, noise=x, model_kwargs=model_kwargs, **loop_kwargs)
        return sample_fn(model, x.shape, noise=latent, model_kwargs=model_kwargs, **loop_kwargs)

    start = time.perf_counter()
    done = 0
    pbar = tqdm(total=len(todo), desc="recon", unit="img")
    for batch_idx, (imgs, _, paths) in enumerate(build_loader(args, todo)):
        batch_start = time.perf_counter()
        imgs = reshape_image(imgs.to(device), args.image_size)
        model_kwargs = {}
        if args.class_cond:
            model_kwargs["y"] = torch.randint(0, NUM_CLASSES, (imgs.shape[0],), device=device)

        recons = reconstruct(imgs, model_kwargs)     # x'
        recons2 = reconstruct(recons, model_kwargs)  # x''
        dire, dire2, diff = compute_residuals(imgs, recons, recons2, args.abs_d1, args.abs_d2, args.abs_final_diff)

        outputs = {
            "dire": to_u8_vis(dire, *ranges["dire"]),
            "dire2": to_u8_vis(dire2, *ranges["dire2"]),
            "diffrecon": to_u8_vis(diff, *ranges["diffrecon"]),
        }
        if args.save_recons:
            outputs["recons"] = image_to_u8(recons)
            outputs["recons2"] = image_to_u8(recons2)
        outputs = {k: v.cpu().numpy() for k, v in outputs.items()}

        for i, path in enumerate(paths):
            name = output_name(path, args)
            # diffrecon last: its existence marks the image as complete for resume.
            for kind in ("recons", "recons2", "dire", "dire2", "diffrecon"):
                if kind in outputs:
                    save_rgb(os.path.join(out_dirs[kind], name), outputs[kind][i])
        pbar.update(len(paths))

        # --- wandb: throughput + residual statistics (in [-1,1] units) per batch ---
        done += len(paths)
        batch_time = time.perf_counter() - batch_start
        log = {
            "images_done": done,
            "progress": done / len(todo),
            "sec_per_img": batch_time / len(paths),
            "dire/mean": dire.mean().item(),
            "dire/p99": torch.quantile(dire.float().flatten()[:: max(1, dire.numel() // 1_000_000)], 0.99).item(),
            "dire2/mean": dire2.mean().item(),
            "diffrecon/mean": diff.mean().item(),
            "diffrecon/abs_mean": diff.abs().mean().item(),
            "diffrecon/frac_neg": (diff < 0).float().mean().item(),
        }
        if batch_idx == 0 or (args.wandb_image_every > 0 and batch_idx % args.wandb_image_every == 0):
            log["samples"] = sample_panels(image_to_u8(imgs).cpu().numpy(), outputs, paths)
        run.log(log, step=batch_idx)
    pbar.close()
    elapsed = time.perf_counter() - start
    print(f"[reconstruct] done: {len(todo)} images in {elapsed:.1f}s ({elapsed / len(todo):.3f}s/img)")
    run.summary.update({"images_done": done, "total_sec": elapsed, "avg_sec_per_img": elapsed / max(1, done)})
    run.finish()


def create_argparser():
    defaults = dict(
        images_dir="",
        output_root="",
        split_class="",  # e.g. "train/real"; subpath under <output_root>/<kind>/
        recons_dir="",
        recons2_dir="",
        dire_dir="",
        dire2_dir="",
        diffrecon_dir="",
        model_path="",
        clip_denoised=True,
        num_samples=-1,  # -1: all images in images_dir
        batch_size=16,
        use_ddim=False,
        real_step=0,
        has_subfolder=False,
        abs_d1=True,
        abs_d2=True,
        abs_final_diff=False,
        vis_mode="adaptive",  # paper runs use "fixed"
        save_recons=True,
        force_png=False,  # original keeps the input extension (JPEG inputs -> JPEG maps)
        wandb_group="",  # default: basename of output_root (one group per feature set)
        wandb_image_every=50,  # log sample panels every N batches (0: first batch only)
    )
    defaults.update(model_and_diffusion_defaults())
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_dict_to_argparser(parser, defaults)
    return parser


if __name__ == "__main__":
    main()
