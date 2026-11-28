"""
src - Code của Lab 3A (Exercise 1: Sentiment Analysis with Hugging Face).

    config.py   : đường dẫn, các model pretrained trên Hugging Face Hub, ánh xạ nhãn
    utils.py    : hàm tiện ích (file, thư mục, log, seed, thiết bị)
    dataset.py  : load CSV bằng datasets, làm sạch tweet, bỏ trùng lặp, lấy mẫu
    model.py    : pipeline, tokenize câu, lớp PretrainedSentimentModel dự đoán theo batch
    metrics.py  : Loss, Accuracy, Precision, Recall, F1 (thư viện evaluate), ROC-AUC
    evaluate.py : chạy các model pretrained trên dataset, bảng loss/accuracy, biểu đồ

Bài này KHÔNG train model: mọi model đều dùng nguyên trọng số pretrained.
"""

from .config import CLASS_NAMES, DEFAULT_MODEL, ID2LABEL, LABEL2ID, PRETRAINED_MODELS, Config

__version__ = "1.0.0"
__all__ = ["Config", "ID2LABEL", "LABEL2ID", "CLASS_NAMES", "DEFAULT_MODEL", "PRETRAINED_MODELS"]
