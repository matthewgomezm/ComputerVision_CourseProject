import os
from io import BytesIO
from random import choice, random

import cv2
import numpy as np
import torch
import torch.utils.data
import torchvision.datasets as datasets
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from PIL import Image, ImageFile
from scipy.ndimage import gaussian_filter
from torch.utils.data.sampler import WeightedRandomSampler
from torchvision.datasets import ImageFolder

ImageFile.LOAD_TRUNCATED_IMAGES = True


def dataset_folder(root: str, cfg):
    if cfg.mode == "binary":
        return binary_dataset(root, cfg)
    if cfg.mode == "filename":
        return FileNameDataset(root, cfg)
    raise ValueError("cfg.mode needs to be binary or filename.")


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            value = value[1:-1]
        return [item.strip() for item in value.split(",") if item.strip()]
    return [str(item).strip() for item in value if str(item).strip()]


def _requested_binary_classes(cfg):
    classes = _as_list(getattr(cfg, "datasets", []))
    if classes and not any(cls.lower() == "real" for cls in classes):
        classes = ["real", *classes]
    return classes


def _filter_imagefolder_classes(dataset, requested_classes, root):
    if not requested_classes:
        return dataset

    class_lookup = {name.lower(): name for name in dataset.classes}
    missing = [name for name in requested_classes if name.lower() not in class_lookup]
    if missing:
        available = ", ".join(dataset.classes)
        raise FileNotFoundError(
            f"Requested dataset class(es) not found under {root}: {missing}. Available classes: [{available}]"
        )

    selected_names = [class_lookup[name.lower()] for name in requested_classes]
    selected_indices = {dataset.class_to_idx[name] for name in selected_names}
    selected_samples = [(path, label) for path, label in dataset.samples if label in selected_indices]
    if not selected_samples:
        raise FileNotFoundError(f"No images found for requested classes {selected_names} under {root}.")

    dataset.samples = selected_samples
    dataset.imgs = selected_samples
    dataset.targets = [label for _, label in selected_samples]
    return dataset


def _remap_binary_targets(dataset):
    real_idx = None
    for cls, idx in dataset.class_to_idx.items():
        if cls.lower() == "real":
            real_idx = idx
            break
    if real_idx is None:
        raise FileNotFoundError("Binary mode requires a 'real' class directory.")

    selected_original_labels = {label for _, label in dataset.samples}
    non_real_names = [
        cls for cls, idx in dataset.class_to_idx.items() if idx in selected_original_labels and cls.lower() != "real"
    ]
    other_name = non_real_names[0] if len(non_real_names) == 1 else "other"

    new_samples = [(path, 0 if label == real_idx else 1) for path, label in dataset.samples]
    dataset.samples = new_samples
    dataset.imgs = new_samples
    dataset.targets = [label for _, label in new_samples]
    dataset.class_to_idx = {"real": 0, other_name: 1}
    dataset.classes = ["real", other_name]
    return dataset


def _log_dataset_summary(dataset):
    total = len(dataset.samples)
    show_n = 5
    head_samples = dataset.samples[:show_n]
    tail_samples = dataset.samples[-show_n:] if total > show_n else []

    print("\n[DEBUG] Dataset Summary:")
    print("Root:", getattr(dataset, "root", ""))
    print("Classes:", dataset.classes)
    print("Class mapping:", dataset.class_to_idx)
    print("Example samples (first 5 and last 5):")

    for i, (path, label) in enumerate(head_samples):
        print(f"  [HEAD {i}] {os.path.basename(path)} -> {label}")

    if tail_samples:
        print("  ...")
        for i, (path, label) in enumerate(tail_samples, start=total - len(tail_samples)):
            print(f"  [TAIL {i}] {os.path.basename(path)} -> {label}")

    print(f"Total samples: {total}\n")


def binary_dataset(root: str, cfg):
    identity_transform = transforms.Lambda(lambda img: img)

    if cfg.isTrain or cfg.aug_resize:
        rz_func = transforms.Lambda(lambda img: custom_resize(img, cfg))
    else:
        rz_func = identity_transform

    if cfg.isTrain:
        crop_func = transforms.RandomCrop(cfg.cropSize)
    else:
        # Eval/Test must be deterministic and fixed-size
        crop_func = transforms.CenterCrop(cfg.cropSize)

    if cfg.isTrain and cfg.aug_flip:
        flip_func = transforms.RandomHorizontalFlip()
    else:
        flip_func = identity_transform

    dataset = datasets.ImageFolder(
        root,
        transforms.Compose(
            [
                rz_func,
                transforms.Lambda(lambda img: blur_jpg_augment(img, cfg)),
                crop_func,
                flip_func,
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                if cfg.aug_norm
                else identity_transform,
            ]
        )
    )

    requested_classes = _requested_binary_classes(cfg)
    dataset = _filter_imagefolder_classes(dataset, requested_classes, root)
    dataset = _remap_binary_targets(dataset)
    if getattr(cfg, "debug_data", False):
        _log_dataset_summary(dataset)

    return dataset


class FileNameDataset(datasets.ImageFolder):
    def name(self):
        return 'FileNameDataset'

    def __init__(self, opt, root):
        self.opt = opt
        super().__init__(root)

    def __getitem__(self, index):
        # Loading sample
        path, target = self.samples[index]
        return path


def blur_jpg_augment(img: Image.Image, cfg):
    img: np.ndarray = np.array(img)
    if cfg.isTrain:
        if random() < cfg.blur_prob:
            sig = sample_continuous(cfg.blur_sig)
            gaussian_blur(img, sig)

        if random() < cfg.jpg_prob:
            method = sample_discrete(cfg.jpg_method)
            qual = sample_discrete(cfg.jpg_qual)
            img = jpeg_from_key(img, qual, method)

    return Image.fromarray(img)


def sample_continuous(s: list):
    if len(s) == 1:
        return s[0]
    if len(s) == 2:
        rg = s[1] - s[0]
        return random() * rg + s[0]
    raise ValueError("Length of iterable s should be 1 or 2.")


def sample_discrete(s: list):
    return s[0] if len(s) == 1 else choice(s)


def gaussian_blur(img: np.ndarray, sigma: float):
    # Work in float to avoid uint8 wrap/rounding artifacts
    tmp = img.astype(np.float32, copy=True)
    gaussian_filter(tmp[:, :, 0], output=tmp[:, :, 0], sigma=sigma)
    gaussian_filter(tmp[:, :, 1], output=tmp[:, :, 1], sigma=sigma)
    gaussian_filter(tmp[:, :, 2], output=tmp[:, :, 2], sigma=sigma)
    np.clip(tmp, 0, 255, out=tmp)
    img[:, :, :] = tmp.astype(np.uint8)


def cv2_jpg(img: np.ndarray, compress_val: int) -> np.ndarray:
    img_cv2 = img[:, :, ::-1]
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), compress_val]
    result, encimg = cv2.imencode(".jpg", img_cv2, encode_param)
    if not result:
        raise RuntimeError("cv2.imencode failed during JPEG augmentation.")
    decimg = cv2.imdecode(encimg, 1)
    return decimg[:, :, ::-1]


def pil_jpg(img: np.ndarray, compress_val: int):
    out = BytesIO()
    img = Image.fromarray(img)
    img.save(out, format="jpeg", quality=compress_val)
    img = Image.open(out)
    # load from memory before ByteIO closes
    img = np.array(img)
    out.close()
    return img


jpeg_dict = {"cv2": cv2_jpg, "pil": pil_jpg}


def jpeg_from_key(img: np.ndarray, compress_val: int, key: str) -> np.ndarray:
    method = jpeg_dict[key]
    return method(img, compress_val)


rz_dict = {'bilinear': Image.BILINEAR,
           'bicubic': Image.BICUBIC,
           'lanczos': Image.LANCZOS,
           'nearest': Image.NEAREST}
def custom_resize(img: Image.Image, cfg) -> Image.Image:
    # Deterministic interpolation for eval; sampling only during training
    interp = sample_discrete(cfg.rz_interp) if cfg.isTrain else cfg.rz_interp[0]
    return TF.resize(img, cfg.loadSize, interpolation=rz_dict.get(interp, Image.BILINEAR))


# def get_dataset(cfg: CONFIGCLASS):
#     dset_lst = []
#     for dataset in cfg.datasets:
#         root = os.path.join(cfg.dataset_root, dataset)
#         dset = dataset_folder(root, cfg)
#         dset_lst.append(dset)
#     return torch.utils.data.ConcatDataset(dset_lst)

def get_dataset(cfg):
    if cfg.mode == "binary":
        root = cfg.dataset_root
        return dataset_folder(root, cfg)

    # 其它模式（如 filename）保持原逻辑
    dset_lst = []
    for dataset in cfg.datasets:
        root = os.path.join(cfg.dataset_root, dataset)
        dset = dataset_folder(root, cfg)
        dset_lst.append(dset)
    return torch.utils.data.ConcatDataset(dset_lst)


def get_bal_sampler(dataset):
    # Support both ConcatDataset and single ImageFolder
    if isinstance(dataset, torch.utils.data.ConcatDataset):
        datasets_list = dataset.datasets
    else:
        datasets_list = [dataset]

    targets = []
    for d in datasets_list:
        if hasattr(d, "targets"):
            targets.extend(d.targets)
        elif hasattr(d, "samples"):
            # torchvision ImageFolder has .samples as list of (path, class_index)
            targets.extend([cls for _, cls in d.samples])
        else:
            raise AttributeError("Dataset does not expose 'targets' or 'samples' needed for class-balanced sampling.")

    ratio = np.bincount(targets)
    w = 1.0 / torch.tensor(ratio, dtype=torch.float)
    sample_weights = w[targets]
    return WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights))


def create_dataloader(cfg):
    shuffle = not cfg.serial_batches if (cfg.isTrain and not cfg.class_bal) else False
    # 打乱顺序---如果是训练模式 (cfg.isTrain=True) 且不使用类别均衡采样（not cfg.class_bal）
    dataset = get_dataset(cfg)

    sampler = get_bal_sampler(dataset) if cfg.class_bal else None

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=int(cfg.num_workers),
    )
