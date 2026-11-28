"""
metrics.py - Các hàm tính chỉ số đánh giá model pretrained trên dataset:
Loss (cross-entropy), Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix.

Accuracy / Precision / Recall / F1 tính bằng thư viện Hugging Face `evaluate`
(tự chuyển sang scikit-learn nếu không tải được, kết quả giống hệt).

Vì sau khi bỏ trùng lặp, dữ liệu bị lệch (~33% positive / ~67% negative), nên
Accuracy dễ gây ảo tưởng: đoán toàn bộ là "negative" cũng đã được ~67%.
Do đó báo cáo thêm F1-macro (trung bình F1 của 2 lớp, coi 2 lớp quan trọng như nhau).
"""

import warnings
from functools import lru_cache
from typing import Dict, Optional, Sequence

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_fscore_support, roc_auc_score)

from .config import CLASS_NAMES

LABEL_IDS = list(range(len(CLASS_NAMES)))


def softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    logits = logits - logits.max(axis=-1, keepdims=True)  # tránh tràn số
    exp = np.exp(logits)
    return exp / exp.sum(axis=-1, keepdims=True)


@lru_cache(maxsize=1)
def load_hf_metrics():
    """
    Tải các metric của thư viện Hugging Face `evaluate`.
    Lần đầu cần mạng để tải script metric từ Hugging Face Hub, sau đó dùng cache.
    Nếu không tải được (mất mạng) thì trả về None và dùng scikit-learn thay thế:
    `evaluate` cũng tính bằng scikit-learn bên trong nên kết quả giống hệt.
    """
    try:
        import evaluate
        return {name: evaluate.load(name) for name in ["accuracy", "precision", "recall", "f1"]}
    except Exception as e:  # noqa: BLE001
        warnings.warn(f"Không tải được metric từ thư viện evaluate ({type(e).__name__}: {e}). "
                      "Dùng scikit-learn thay thế, kết quả không đổi.")
        return None


def metrics_backend() -> str:
    return "evaluate" if load_hf_metrics() else "scikit-learn"


def compute_classification_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, float]:
    """Các chỉ số tổng hợp + F1 riêng từng lớp, tính bằng thư viện `evaluate`."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    hf = load_hf_metrics()

    if hf is not None:
        kw = dict(predictions=y_pred, references=y_true)
        metrics = {
            "accuracy": hf["accuracy"].compute(**kw)["accuracy"],
            "precision_macro": hf["precision"].compute(**kw, average="macro",
                                                       zero_division=0)["precision"],
            "recall_macro": hf["recall"].compute(**kw, average="macro", zero_division=0)["recall"],
            "f1_macro": hf["f1"].compute(**kw, average="macro")["f1"],
            "f1_weighted": hf["f1"].compute(**kw, average="weighted")["f1"],
        }
        per_class_f1 = hf["f1"].compute(**kw, average=None, labels=LABEL_IDS)["f1"]
    else:
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0)
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision_macro": precision,
            "recall_macro": recall,
            "f1_macro": f1,
            "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        }
        per_class_f1 = f1_score(y_true, y_pred, average=None, labels=LABEL_IDS, zero_division=0)

    for name, value in zip(CLASS_NAMES, np.atleast_1d(per_class_f1)):
        metrics[f"f1_{name}"] = value
    return {k: float(v) for k, v in metrics.items()}


def cross_entropy_loss(y_true: Sequence[int], y_prob: np.ndarray) -> float:
    """
    Loss trung bình (cross-entropy / log loss) = -mean(log p(nhãn đúng)).
    Model càng tự tin vào nhãn đúng thì loss càng nhỏ; đoán sai mà rất tự tin thì loss lớn.
    """
    y_true = np.asarray(y_true).astype(int)
    p = np.clip(np.asarray(y_prob)[np.arange(len(y_true)), y_true], 1e-12, 1.0)
    return float(-np.log(p).mean())


def detailed_report(y_true: Sequence[int], y_pred: Sequence[int],
                    y_prob: Optional[np.ndarray] = None) -> Dict:
    """Báo cáo đầy đủ: loss, chỉ số, classification report, confusion matrix, ROC-AUC."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(range(len(CLASS_NAMES)))
    report = {
        "metrics": compute_classification_metrics(y_true, y_pred),
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, target_names=CLASS_NAMES,
            output_dict=True, zero_division=0),
        "classification_report_text": classification_report(
            y_true, y_pred, labels=labels, target_names=CLASS_NAMES, digits=4, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "n_samples": int(len(y_true)),
    }
    if y_prob is not None:
        report["metrics"] = {"loss": cross_entropy_loss(y_true, y_prob), **report["metrics"]}
        if len(np.unique(y_true)) == 2:
            # Xác suất của nhãn 1 ("negative"); AUC 2 lớp đối xứng nên chọn lớp nào cũng được
            report["metrics"]["roc_auc"] = float(roc_auc_score(y_true, np.asarray(y_prob)[:, 1]))
    return report
