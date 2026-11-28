"""
utils.py - Hàm tiện ích cho dự án.

Module này cung cấp:
  - set_seed: Đặt random seed cho reproducibility.
  - count_parameters: Đếm số lượng parameters.
  - save_checkpoint / load_checkpoint: Lưu và tải checkpoint mô hình.
  - plot_training_history: Vẽ biểu đồ Loss và Accuracy.
  - plot_confusion_matrix: Vẽ Confusion Matrix.
  - save_history / load_history: Lưu và đọc lịch sử train ra file JSON.

Thay đổi so với bản cũ:
  - [Sửa lỗi] save_checkpoint nhận tham số model_name (bản cũ luôn lấy
    config.MODEL_NAME nên checkpoint VGG16/DenseNet121 bị ghi "resnet50").
  - [Cải tiến] Lưu history ra JSON để notebook khác đọc lại được.
"""

import json

import os
import random

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix

from src import config


# ==============================================================================
# RANDOM SEED
# ==============================================================================

def set_seed(seed=None):
    """
    Đặt random seed cho tất cả thư viện để đảm bảo kết quả có thể tái tạo.

    Args:
        seed (int, optional): Giá trị seed. Default: config.SEED
    """
    if seed is None:
        seed = config.SEED

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print(f"[Seed] Random seed set to: {seed}")


# ==============================================================================
# ĐẾM PARAMETERS
# ==============================================================================

def count_parameters(model):
    """
    Đếm và in số lượng parameters của mô hình.

    Args:
        model (nn.Module): Model cần đếm.

    Returns:
        dict: {"total": int, "trainable": int, "frozen": int}
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable

    print(f"\n[Parameters]")
    print(f"  Total     : {total:>12,}")
    print(f"  Trainable : {trainable:>12,}")
    print(f"  Frozen    : {frozen:>12,}")

    return {"total": total, "trainable": trainable, "frozen": frozen}


# ==============================================================================
# SAVE / LOAD CHECKPOINT
# ==============================================================================

def save_checkpoint(model, optimizer, epoch, val_acc, path=None, model_name=None, freeze=None):
    """
    Lưu checkpoint mô hình bao gồm trọng số, optimizer state, epoch và accuracy.

    Args:
        model (nn.Module): Model cần lưu.
        optimizer: Optimizer hiện tại.
        epoch (int): Epoch hiện tại.
        val_acc (float): Validation accuracy.
        path (str, optional): Đường dẫn file. Default: config.BEST_MODEL_PATH
        model_name (str, optional): Tên kiến trúc. Default: config.MODEL_NAME
        freeze (bool, optional): True = Feature Extraction, False = Fine-tuning
    """
    if path is None:
        path = config.BEST_MODEL_PATH
    if model_name is None:
        model_name = config.MODEL_NAME

    # Đảm bảo thư mục tồn tại
    os.makedirs(os.path.dirname(path), exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "val_acc": val_acc,
        "model_name": model_name,
        "freeze": freeze,
        "num_classes": config.NUM_CLASSES,
        "class_names": config.CLASS_NAMES,
    }

    torch.save(checkpoint, path)
    print(f"[Checkpoint] Model saved to: {path} (Epoch {epoch}, Val Acc: {val_acc:.4f})")


def load_checkpoint(model, optimizer=None, path=None):
    """
    Tải checkpoint mô hình.

    Args:
        model (nn.Module): Model cần load trọng số vào.
        optimizer (optional): Optimizer cần load state vào.
        path (str, optional): Đường dẫn file. Default: config.BEST_MODEL_PATH

    Returns:
        dict: Thông tin checkpoint (epoch, val_acc, ...).
    """
    if path is None:
        path = config.BEST_MODEL_PATH

    if not os.path.exists(path):
        print(f"[Checkpoint] WARNING: No checkpoint found at: {path}")
        return None

    checkpoint = torch.load(path, map_location=config.DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    epoch = checkpoint.get("epoch", -1)
    val_acc = checkpoint.get("val_acc", 0.0)

    print(f"[Checkpoint] Model loaded from: {path} (Epoch {epoch}, Val Acc: {val_acc:.4f})")
    return checkpoint


# ==============================================================================
# VẼ BIỂU ĐỒ TRAINING HISTORY
# ==============================================================================

def plot_training_history(history, save_path=None, title=None):
    """
    Vẽ biểu đồ Loss và Accuracy theo từng epoch cho cả train và validation.

    Args:
        history (dict): Dictionary chứa lịch sử training.
            {
                "train_loss": [float], "val_loss": [float],
                "train_acc": [float], "val_acc": [float]
            }
        save_path (str, optional): Đường dẫn lưu hình. Nếu None thì chỉ hiển thị.
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # --- Loss Plot ---
    ax1.plot(epochs, history["train_loss"], "b-o", label="Train Loss", markersize=4)
    ax1.plot(epochs, history["val_loss"], "r-o", label="Val Loss", markersize=4)
    ax1.set_title("Loss over Epochs", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # --- Accuracy Plot ---
    ax2.plot(epochs, history["train_acc"], "b-o", label="Train Accuracy", markersize=4)
    ax2.plot(epochs, history["val_acc"], "r-o", label="Val Accuracy", markersize=4)
    ax2.set_title("Accuracy over Epochs", fontsize=14, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Đánh dấu epoch tốt nhất (val acc cao nhất)
    best_epoch = int(np.argmax(history["val_acc"])) + 1
    ax2.axvline(best_epoch, color="gray", linestyle="--", alpha=0.6)
    ax2.annotate(f"best: epoch {best_epoch}\n{max(history['val_acc']):.2f}%",
                 xy=(best_epoch, max(history["val_acc"])),
                 xytext=(5, -30), textcoords="offset points", fontsize=9)

    if title:
        fig.suptitle(title, fontsize=15, fontweight="bold")
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Plot] Training history saved to: {save_path}")

    plt.show()


# ==============================================================================
# VẼ CONFUSION MATRIX
# ==============================================================================

def plot_confusion_matrix(y_true, y_pred, class_names=None, save_path=None, title="Confusion Matrix"):
    """
    Vẽ Confusion Matrix dạng heatmap.

    Args:
        y_true (list): Nhãn thực tế.
        y_pred (list): Nhãn dự đoán.
        class_names (list, optional): Tên các classes. Default: config.CLASS_NAMES
        save_path (str, optional): Đường dẫn lưu hình.
    """
    if class_names is None:
        class_names = config.CLASS_NAMES

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        linewidths=0.5,
        linecolor="gray",
    )

    ax.set_title(title, fontsize=16, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Plot] Confusion matrix saved to: {save_path}")

    plt.show()


# ==============================================================================
# LƯU / ĐỌC HISTORY
# ==============================================================================

def save_history(history, name, directory=None):
    """Lưu history (dict) ra outputs/histories/<name>.json"""
    if directory is None:
        directory = config.HISTORY_DIR
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    print(f"[History] Saved to: {path}")
    return path


def load_history(name, directory=None):
    """Đọc history từ outputs/histories/<name>.json; trả None nếu chưa có."""
    if directory is None:
        directory = config.HISTORY_DIR
    path = os.path.join(directory, f"{name}.json")
    if not os.path.exists(path):
        print(f"[History] WARNING: Not found: {path}")
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ==============================================================================
# ENSURE DIRECTORIES EXIST
# ==============================================================================

def ensure_dirs():
    """Tạo các thư mục cần thiết nếu chưa tồn tại."""
    dirs = [
        config.MODELS_DIR,
        config.OUTPUTS_DIR,
        config.TENSORBOARD_LOG_DIR,
        config.HISTORY_DIR,
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print("[Setup] All output directories are ready.")


if __name__ == "__main__":
    print("Testing utils module...")
    set_seed()
    ensure_dirs()
