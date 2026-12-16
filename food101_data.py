"""Reads the Food-101 split lists and prepare images for classification."""

import hashlib
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset


CLASSES = (
    "apple_pie",
    "cheesecake",
    "chocolate_cake",
    "cup_cakes",
    "donuts",
    "french_toast",
    "fried_rice",
    "hamburger",
    "hot_dog",
    "ice_cream",
    "lasagna",
    "macarons",
    "omelette",
    "pancakes",
    "pizza",
    "ramen",
    "sashimi",
    "spaghetti_bolognese",
    "sushi",
    "waffles",
)
IMAGE_SIZE = 160
VALIDATION_FRACTION = 0.20
IMAGE_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGE_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def resolve_data_root(data_root):
    """Find the folder that directly contains images/ and meta/."""
    data_root = Path(data_root).expanduser().resolve()
    candidates = (
        data_root,
        data_root / "food-101",
        data_root / "food-101" / "food-101",
    )
    for candidate in candidates:
        if (
            (candidate / "images").is_dir()
            and (candidate / "meta" / "train.txt").is_file()
            and (candidate / "meta" / "test.txt").is_file()
        ):
            return candidate
    raise FileNotFoundError(
        f"No extracted Food-101 dataset found at {data_root}. "
        "Set --data-root to the folder with images/, meta/train.txt, and "
        "meta/test.txt. If you see an archive inside the download, extract it first."
    )


def read_manifest(data_root, split):
    """Group the selected JPEG paths by class in a consistent order."""
    manifest = data_root / "meta" / f"{split}.txt"
    class_paths = {name: [] for name in CLASSES}
    for line in manifest.read_text(encoding="utf-8-sig").splitlines():
        identifier = line.strip()
        if not identifier:
            continue
        class_name, separator, image_id = identifier.partition("/")
        if class_name not in class_paths:
            continue
        if (
            not separator
            or not image_id
            or image_id in {".", ".."}
            or any(mark in image_id for mark in ("/", "\\", ":"))
        ):
            raise ValueError(f"Invalid image entry in {manifest}: {identifier!r}")
        filename = data_root / "images" / class_name / f"{image_id}.jpg"
        class_paths[class_name].append(filename)

    for class_name, paths in class_paths.items():
        if not paths:
            raise ValueError(f"{manifest} has no images for {class_name!r}.")
        if len(set(paths)) != len(paths):
            raise ValueError(f"{manifest} lists a {class_name!r} image more than once.")
        paths.sort()
    return class_paths


def image_hash(path):
    """Hash the original file bytes to identify exact copies."""
    try:
        return hashlib.sha256(path.read_bytes()).digest()
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Image listed in Food-101 metadata is missing: {path}. "
            "Check that the entire images folder was extracted."
        ) from error


def make_splits(data_root, seed):
    """Keep the official test split and sample validation from official training."""
    data_root = resolve_data_root(data_root)
    official_train = read_manifest(data_root, "train")
    official_test = read_manifest(data_root, "test")
    rng = random.Random(seed)
    splits = {"train": [], "val": [], "test": []}

    print("Reading image hashes to check for exact copies...", flush=True)
    seen_hashes = {
        image_hash(path) for paths in official_test.values() for path in paths
    }
    removed = 0
    for label, class_name in enumerate(CLASSES):
        unique_paths = []
        for path in official_train[class_name]:
            digest = image_hash(path)
            if digest in seen_hashes:
                removed += 1
                continue
            seen_hashes.add(digest)
            unique_paths.append(path)

        if len(unique_paths) < 2:
            raise ValueError(
                f"{class_name!r} has fewer than two distinct training images "
                "after removing exact copies."
            )
        rng.shuffle(unique_paths)
        validation_count = min(
            len(unique_paths) - 1,
            max(1, round(len(unique_paths) * VALIDATION_FRACTION)),
        )
        splits["val"].extend((path, label) for path in unique_paths[:validation_count])
        splits["train"].extend((path, label) for path in unique_paths[validation_count:])
        splits["test"].extend((path, label) for path in official_test[class_name])

    print(f"Removed {removed:,} exact copies from the official training pool.", flush=True)
    return splits


class FoodDataset(Dataset):
    """Load RGB tensors, labels, and image paths from one prepared split."""

    def __init__(self, samples, augment=False):
        self.samples = samples
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
        image = ImageOps.fit(
            image, (IMAGE_SIZE, IMAGE_SIZE), method=Image.Resampling.BILINEAR
        )
        if self.augment:
            if random.random() < 0.5:
                image = ImageOps.mirror(image)
            image = image.rotate(
                random.uniform(-10, 10),
                resample=Image.Resampling.BILINEAR,
                fillcolor=(124, 116, 104),
            )
        pixels = np.array(image, dtype=np.uint8)
        tensor = torch.from_numpy(pixels).permute(2, 0, 1).contiguous()
        tensor = tensor.to(torch.float32).div_(255).sub_(IMAGE_MEAN).div_(IMAGE_STD)
        return tensor, label, str(path)
