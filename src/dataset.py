"""
dataset.py - Xử lý dữ liệu, transforms và DataLoader.

Module này cung cấp:
  - Các hàm tạo data transforms (augmentation cho train, chuẩn hóa cho val/test).
  - Hàm tạo datasets bằng ImageFolder.
  - Hàm chia train/validation (stratified, val KHÔNG bị augmentation).
  - Hàm tạo DataLoaders cho train, validation và test.
  - Hàm hiển thị mẫu ảnh và thống kê phân bố class.

Thay đổi so với bản cũ:
  - [Sửa lỗi] Tập validation dùng test transform (bản cũ bị augmentation
    vì random_split dùng chung transform của tập train).
  - [Cải tiến] Chia train/val theo tỉ lệ từng class (stratified).
  - [Cải tiến] show_sample_images lấy ảnh ngẫu nhiên từ đủ các class.
"""

import os
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from src import config

VALID_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.ppm', '.bmp', '.pgm', '.tif', '.tiff', '.webp')


# ==============================================================================
# DATA TRANSFORMS
# ==============================================================================

def get_train_transforms():
    """
    Pipeline transforms cho tập huấn luyện (có Data Augmentation):
      Resize 224 → RandomHorizontalFlip → RandomRotation ±15° → ColorJitter
      → ToTensor → Normalize (ImageNet)
    """
    return transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ])


def get_test_transforms():
    """
    Pipeline transforms cho tập validation / test: chỉ Resize + Normalize,
    KHÔNG augmentation → kết quả đánh giá ổn định, lặp lại được.
    """
    return transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ])


# ==============================================================================
# DATASET CREATION
# ==============================================================================

def count_images(directory):
    """Đếm số file ảnh hợp lệ trong một thư mục (đệ quy)."""
    if not os.path.exists(directory):
        return 0
    total = 0
    for _, _, files in os.walk(directory):
        total += sum(1 for f in files if f.lower().endswith(VALID_EXTENSIONS))
    return total


def create_datasets(train_dir=None, test_dir=None):
    """
    Tạo datasets từ thư mục ảnh bằng ImageFolder.

    ImageFolder gán nhãn theo tên thư mục con (thứ tự alphabet):
      cheetah -> 0, leopard -> 1, lion -> 2, tiger -> 3

    Returns:
        tuple: (train_dataset, test_dataset)
            train_dataset dùng train transform (có augmentation).
            test_dataset  dùng test transform.
    """
    if train_dir is None:
        train_dir = config.TRAIN_DIR
    if test_dir is None:
        test_dir = config.TEST_DIR

    train_count = count_images(train_dir)
    test_count = count_images(test_dir)

    if train_count == 0 or test_count == 0:
        missing_parts = []
        if train_count == 0:
            missing_parts.append(f"train ('{train_dir}') có {train_count} ảnh")
        if test_count == 0:
            missing_parts.append(f"test ('{test_dir}') có {test_count} ảnh")
        raise FileNotFoundError(
            f"Không tìm thấy file ảnh hợp lệ trong thư mục: {', '.join(missing_parts)}!\n"
            f"Vui lòng đặt dataset theo cấu trúc:\n"
            f"  train/{{cheetah,leopard,lion,tiger}}/\n"
            f"  test/{{cheetah,leopard,lion,tiger}}/\n"
            f"(ngay trong thư mục project, hoặc trong data/)."
        )

    train_dataset = datasets.ImageFolder(root=train_dir, transform=get_train_transforms())
    test_dataset = datasets.ImageFolder(root=test_dir, transform=get_test_transforms())

    if train_dataset.classes != config.CLASS_NAMES:
        raise ValueError(
            f"Tên class trong thư mục train {train_dataset.classes} "
            f"không khớp config.CLASS_NAMES {config.CLASS_NAMES}"
        )

    print(f"[Dataset] Train dataset: {len(train_dataset)} images")
    print(f"[Dataset] Test dataset : {len(test_dataset)} images")
    print(f"[Dataset] Classes      : {train_dataset.classes}")
    print(f"[Dataset] Class-to-idx : {train_dataset.class_to_idx}")

    return train_dataset, test_dataset


def split_train_val(train_dataset, val_ratio=None, seed=None):
    """
    Chia tập train thành train và validation.

    - Chia theo tỉ lệ từng class (stratified) với seed cố định.
    - Phần TRAIN giữ train transform (có augmentation).
    - Phần VALIDATION dùng một ImageFolder riêng với TEST transform
      (không augmentation) — đây là chỗ sửa lỗi so với bản cũ.

    Args:
        train_dataset (ImageFolder): Dataset train gốc.
        val_ratio (float): Tỉ lệ validation. Default: config.VAL_RATIO (0.2)
        seed (int): Seed. Default: config.SEED

    Returns:
        tuple: (train_subset, val_subset) đều là torch.utils.data.Subset
    """
    if val_ratio is None:
        val_ratio = config.VAL_RATIO
    if seed is None:
        seed = config.SEED

    indices = np.arange(len(train_dataset))
    targets = np.array(train_dataset.targets)

    train_idx, val_idx = train_test_split(
        indices,
        test_size=val_ratio,
        stratify=targets,
        random_state=seed,
    )

    # Dataset riêng cho validation: cùng thư mục, cùng thứ tự file, nhưng test transform
    val_source = datasets.ImageFolder(root=train_dataset.root, transform=get_test_transforms())

    train_subset = Subset(train_dataset, sorted(train_idx.tolist()))
    val_subset = Subset(val_source, sorted(val_idx.tolist()))

    print(f"[Split]   Train subset : {len(train_subset)} images (có augmentation)")
    print(f"[Split]   Val subset   : {len(val_subset)} images (không augmentation)")

    return train_subset, val_subset


# ==============================================================================
# DATALOADER CREATION
# ==============================================================================

def create_dataloaders(train_dataset, val_dataset, test_dataset, batch_size=None):
    """
    Tạo DataLoaders cho train, validation, và test.

    Returns:
        dict: {"train": ..., "val": ..., "test": ...}
    """
    if batch_size is None:
        batch_size = config.BATCH_SIZE

    pin = torch.cuda.is_available()
    common = dict(batch_size=batch_size, num_workers=config.NUM_WORKERS, pin_memory=pin)

    train_loader = DataLoader(train_dataset, shuffle=True, **common)
    val_loader = DataLoader(val_dataset, shuffle=False, **common)
    test_loader = DataLoader(test_dataset, shuffle=False, **common)

    print(f"\n[DataLoader] Batch size     : {batch_size}")
    print(f"[DataLoader] Train batches  : {len(train_loader)}")
    print(f"[DataLoader] Val batches    : {len(val_loader)}")
    print(f"[DataLoader] Test batches   : {len(test_loader)}")

    return {"train": train_loader, "val": val_loader, "test": test_loader}


def prepare_data(batch_size=None):
    """
    Hàm gộp: tạo dataset → chia train/val → tạo DataLoader.

    Returns:
        tuple: (dataloaders, train_dataset, test_dataset, train_subset, val_subset)
    """
    train_dataset, test_dataset = create_datasets()
    train_subset, val_subset = split_train_val(train_dataset)
    dataloaders = create_dataloaders(train_subset, val_subset, test_dataset, batch_size)
    return dataloaders, train_dataset, test_dataset, train_subset, val_subset


# ==============================================================================
# VISUALIZE SAMPLES
# ==============================================================================

def denormalize(image_tensor):
    """Tensor [3,H,W] đã Normalize → numpy [H,W,3] trong [0,1] để hiển thị."""
    mean = np.array(config.IMAGENET_MEAN)
    std = np.array(config.IMAGENET_STD)
    img = image_tensor.numpy().transpose((1, 2, 0))
    return np.clip(img * std + mean, 0, 1)


def show_sample_images(dataset, class_names=None, num_images=8, save_path=None, seed=None):
    """
    Hiển thị ảnh mẫu ngẫu nhiên (chia đều cho các class) từ dataset.
    """
    if class_names is None:
        class_names = config.CLASS_NAMES
    if seed is None:
        seed = config.SEED

    targets = get_targets(dataset)
    rng = random.Random(seed)
    per_class = max(1, num_images // len(class_names))
    picks = []
    for c in range(len(class_names)):
        idx = [i for i, t in enumerate(targets) if t == c]
        picks += rng.sample(idx, min(per_class, len(idx)))
    picks = picks[:num_images]

    cols = max(1, len(picks) // 2)
    fig, axes = plt.subplots(2, cols, figsize=(4 * cols, 8))
    axes = np.array(axes).flatten()

    for ax, i in zip(axes, picks):
        image, label = dataset[i]
        ax.imshow(denormalize(image))
        ax.set_title(class_names[label], fontsize=12, fontweight="bold")
        ax.axis("off")

    plt.suptitle("Sample Images from Dataset", fontsize=16, fontweight="bold")
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Visualize] Sample images saved to: {save_path}")

    plt.show()


def get_targets(dataset):
    """Lấy danh sách nhãn từ ImageFolder hoặc Subset."""
    if hasattr(dataset, "targets"):
        return list(dataset.targets)
    if hasattr(dataset, "dataset") and hasattr(dataset, "indices"):
        base = get_targets(dataset.dataset)
        return [base[i] for i in dataset.indices]
    raise ValueError("Cannot extract targets from this dataset type.")


def get_class_distribution(dataset, verbose=True):
    """
    Thống kê số ảnh mỗi class.

    Returns:
        dict: {class_name: count}
    """
    targets = get_targets(dataset)
    distribution = {name: int(targets.count(i)) for i, name in enumerate(config.CLASS_NAMES)}

    if verbose:
        print("\n[Distribution] Class distribution:")
        for name, count in distribution.items():
            print(f"  {name:>10}: {count} images")

    return distribution


if __name__ == "__main__":
    print("Testing dataset module...")
    print("\nTrain Transforms:")
    print(get_train_transforms())
    print("\nTest Transforms:")
    print(get_test_transforms())
