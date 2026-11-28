"""
evaluate.py - Đánh giá mô hình trên tập test.

Module này cung cấp:
  - Hàm evaluate: Đánh giá mô hình trên tập test, tính Accuracy tổng thể.
  - Hàm generate_report: Tạo Classification Report chi tiết (Precision, Recall, F1).
  - Hàm full_evaluation: Pipeline đánh giá hoàn chỉnh.
  - Hàm load_trained_model: Tạo model đúng kiến trúc và nạp checkpoint.

Thay đổi so với bản cũ:
  - [Cải tiến] full_evaluation nhận tên thí nghiệm để lưu confusion matrix
    riêng cho từng model, trả thêm per-class metrics và confusion matrix.
  - [Cải tiến] Thêm load_trained_model() dùng chung cho notebook, main.py, predict.py.
"""

import os

import torch
import numpy as np
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from src import config
from src.model import get_model
from src.utils import plot_confusion_matrix, load_checkpoint


# ==============================================================================
# ĐÁNH GIÁ TRÊN TẬP TEST
# ==============================================================================

def load_trained_model(model_name, freeze, path=None, device=None):
    """
    Tạo model đúng kiến trúc (không tải weights ImageNet) rồi nạp checkpoint.

    Returns:
        tuple: (model, checkpoint_dict) — checkpoint_dict là None nếu không có file.
    """
    if path is None:
        path = config.checkpoint_path(model_name, freeze)
    model = get_model(model_name, num_classes=config.NUM_CLASSES, freeze=freeze, weights=None)
    ckpt = load_checkpoint(model, path=path)
    if device is not None:
        model = model.to(device)
    model.eval()
    return model, ckpt


def evaluate(model, dataloader, device=None):
    """
    Đánh giá mô hình trên tập test.

    Chạy inference trên toàn bộ tập test, thu thập predictions và true labels.

    Args:
        model (nn.Module): Model đã được huấn luyện.
        dataloader (DataLoader): DataLoader cho tập test.
        device: Thiết bị tính toán. Default: config.DEVICE

    Returns:
        tuple: (all_true_labels, all_predictions, overall_accuracy)
    """
    if device is None:
        device = config.DEVICE

    model.eval()  # Chuyển sang chế độ evaluation
    model = model.to(device)

    all_preds = []
    all_labels = []

    print("\n" + "=" * 60)
    print("  ĐÁNH GIÁ MÔ HÌNH TRÊN TẬP TEST")
    print("=" * 60)

    with torch.no_grad():
        pbar = tqdm(dataloader, desc="  Evaluating", ncols=100)

        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Tính accuracy tổng thể
    overall_acc = accuracy_score(all_labels, all_preds) * 100.0

    print(f"\n  Overall Test Accuracy: {overall_acc:.2f}%")

    return all_labels, all_preds, overall_acc


# ==============================================================================
# BÁO CÁO CHI TIẾT (CLASSIFICATION REPORT)
# ==============================================================================

def generate_report(y_true, y_pred, class_names=None):
    """
    Tạo Classification Report chi tiết bao gồm Precision, Recall, F1-score.

    Args:
        y_true (list): Nhãn thực tế.
        y_pred (list): Nhãn dự đoán.
        class_names (list, optional): Tên các classes. Default: config.CLASS_NAMES

    Returns:
        str: Classification report dạng text.
    """
    if class_names is None:
        class_names = config.CLASS_NAMES

    report = classification_report(
        y_true, y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    print("\n" + "=" * 60)
    print("  CLASSIFICATION REPORT")
    print("=" * 60)
    print(report)

    # In Confusion Matrix dạng số
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    print("  CONFUSION MATRIX (Numeric):")
    print(f"  {'':>10}", end="")
    for name in class_names:
        print(f"{name:>10}", end="")
    print()
    for i, name in enumerate(class_names):
        print(f"  {name:>10}", end="")
        for j in range(len(class_names)):
            print(f"{cm[i][j]:>10}", end="")
        print()
    print()

    return report


# ==============================================================================
# PIPELINE ĐÁNH GIÁ HOÀN CHỈNH
# ==============================================================================

def full_evaluation(model, test_loader, class_names=None, save_dir=None, name=None):
    """
    Pipeline đánh giá hoàn chỉnh:
      1. Chạy inference trên tập test
      2. In Classification Report
      3. Vẽ và lưu Confusion Matrix

    Args:
        model (nn.Module): Model đã huấn luyện.
        test_loader (DataLoader): DataLoader cho tập test.
        class_names (list, optional): Tên classes. Default: config.CLASS_NAMES
        save_dir (str, optional): Thư mục lưu kết quả. Default: config.OUTPUTS_DIR
        name (str, optional): Tên thí nghiệm, ví dụ "resnet50_ft".
            Hình được lưu thành cm_<name>.png. Không có name → confusion_matrix.png

    Returns:
        dict: Kết quả đánh giá {"accuracy": float, "report": str}
    """
    if class_names is None:
        class_names = config.CLASS_NAMES
    if save_dir is None:
        save_dir = config.OUTPUTS_DIR

    # Bước 1: Đánh giá trên tập test
    y_true, y_pred, overall_acc = evaluate(model, test_loader)

    # Bước 2: Tạo báo cáo chi tiết
    report = generate_report(y_true, y_pred, class_names)

    # Bước 3: Vẽ Confusion Matrix
    fname = f"cm_{name}.png" if name else "confusion_matrix.png"
    cm_save_path = os.path.join(save_dir, fname)
    title = f"Confusion Matrix — {name}" if name else "Confusion Matrix"
    plot_confusion_matrix(y_true, y_pred, class_names, save_path=cm_save_path, title=title)

    labels = list(range(len(class_names)))
    report_dict = classification_report(
        y_true, y_pred, labels=labels, target_names=class_names,
        output_dict=True, zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    print("=" * 60)
    print(f"  ĐÁNH GIÁ HOÀN TẤT")
    print(f"  Overall Accuracy  : {overall_acc:.2f}%")
    print(f"  Confusion Matrix  : {cm_save_path}")
    print("=" * 60)

    return {
        "name": name,
        "accuracy": overall_acc,
        "report": report,
        "report_dict": report_dict,
        "confusion_matrix": cm,
        "y_true": [int(v) for v in y_true],
        "y_pred": [int(v) for v in y_pred],
    }


if __name__ == "__main__":
    print("evaluate.py - Module đánh giá mô hình.")
    print("Sử dụng main.py --mode eval để chạy đánh giá đầy đủ.")
