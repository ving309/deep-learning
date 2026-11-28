"""
model.py - Dùng model phân tích cảm xúc PRETRAINED trên Hugging Face Hub (Exercise 1).

  - load_pipeline()            : cách nhanh nhất, pipeline("sentiment-analysis")   (bước 2, 4)
  - tokenize_sentence()        : xem tokenizer cắt một câu thành token / id ra sao (bước 3)
  - PretrainedSentimentModel   : tự làm từng bước tokenizer -> model -> softmax, chạy theo
                                 batch trên cả dataset và đổi nhãn của model về nhãn của
                                 dataset (0 = positive, 1 = negative)
"""

import warnings
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .config import DEFAULT_MODEL, ID2LABEL, LABEL2ID
from .dataset import clean_text
from .utils import chunked, get_device


# ----------------------------------------------------------------------------
# Bước 2 + 4: pipeline
# ----------------------------------------------------------------------------
def load_pipeline(model_name: str = DEFAULT_MODEL):
    """
    pipeline("sentiment-analysis") gói sẵn 3 việc: tokenize -> chạy model -> softmax + chọn nhãn.
    Lần đầu sẽ tải model từ Hugging Face Hub (cần mạng), sau đó dùng bản cache trên máy.
    """
    from transformers import pipeline

    device = 0 if torch.cuda.is_available() else -1   # 0 = GPU đầu tiên, -1 = CPU
    return pipeline("sentiment-analysis", model=model_name, device=device)


# ----------------------------------------------------------------------------
# Bước 3: tokenize một câu
# ----------------------------------------------------------------------------
def tokenize_sentence(tokenizer, sentence: str) -> pd.DataFrame:
    """Bảng token / input_id / attention_mask của một câu (có cả token đặc biệt)."""
    enc = tokenizer(sentence)
    return pd.DataFrame({
        "token": tokenizer.convert_ids_to_tokens(enc["input_ids"]),
        "input_id": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
    })


# ----------------------------------------------------------------------------
# Đổi nhãn của model -> nhãn của dataset
# ----------------------------------------------------------------------------
def map_model_labels(id2label: Dict[int, str]) -> Dict[str, Optional[int]]:
    """
    Tìm cột nào của model là positive / negative / neutral dựa vào tên nhãn.
    SST-2 và SiEBERT: {0: NEGATIVE, 1: POSITIVE}; Twitter-RoBERTa: {0: negative, 1: neutral, 2: positive}.
    Model chỉ ghi LABEL_0, LABEL_1... thì theo quy ước phổ biến (0 = negative, cuối = positive).
    """
    index = {"positive": None, "negative": None, "neutral": None}
    for i, name in id2label.items():
        n = str(name).lower()
        if n.startswith("pos"):
            index["positive"] = i
        elif n.startswith("neg"):
            index["negative"] = i
        elif n.startswith("neu"):
            index["neutral"] = i
    if index["positive"] is None or index["negative"] is None:
        ids = sorted(id2label)
        warnings.warn(f"Không đọc được tên nhãn {id2label}; dùng quy ước 0 = negative, "
                      f"{ids[-1]} = positive" + (", 1 = neutral" if len(ids) == 3 else ""))
        index = {"negative": ids[0], "positive": ids[-1],
                 "neutral": ids[1] if len(ids) == 3 else None}
    return index


class PretrainedSentimentModel:
    """
    Ví dụ:
        m = PretrainedSentimentModel("distilbert/distilbert-base-uncased-finetuned-sst-2-english")
        m.predict(["I love this!", "worst day ever"])
    """

    def __init__(self, model_name: str = DEFAULT_MODEL, device: Optional[str] = None,
                 max_length: int = 128):
        self.model_name = model_name
        self.device = torch.device(device) if device else get_device()
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device).eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        self.label_index = map_model_labels(self.id2label)

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def predict_proba(self, texts: Union[str, List[str]], batch_size: int = 64,
                      clean: bool = True) -> np.ndarray:
        """
        Xác suất theo ĐÚNG các nhãn của model (n_câu x số_nhãn_model).
        Câu được sắp theo độ dài trước khi chia batch để đỡ phải padding nhiều -> nhanh hơn,
        rồi trả lại đúng thứ tự ban đầu.
        """
        if isinstance(texts, str):
            texts = [texts]
        texts = [clean_text(t) if clean else str(t) for t in texts]
        order = np.argsort([len(t) for t in texts], kind="stable")
        use_amp = self.device.type == "cuda"
        probs = np.zeros((len(texts), len(self.id2label)), dtype=np.float32)
        for idx in chunked(list(order), batch_size):
            batch = [texts[i] for i in idx]
            enc = self.tokenizer(batch, truncation=True, max_length=self.max_length,
                                 padding=True, return_tensors="pt").to(self.device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = self.model(**enc).logits
            probs[idx] = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        return probs

    def to_dataset_proba(self, probs: np.ndarray):
        """
        Đổi xác suất của model thành xác suất 2 lớp của dataset (cột 0 = positive, 1 = negative).
        Model 3 nhãn: bỏ phần neutral rồi chuẩn hóa lại p(pos) + p(neg) = 1.
        Trả về (binary_probs, neutral_probs).
        """
        p_pos = probs[:, self.label_index["positive"]]
        p_neg = probs[:, self.label_index["negative"]]
        total = np.clip(p_pos + p_neg, 1e-12, None)
        binary = np.zeros((len(probs), 2), dtype=np.float32)
        binary[:, LABEL2ID["positive"]] = p_pos / total
        binary[:, LABEL2ID["negative"]] = p_neg / total
        neutral = (probs[:, self.label_index["neutral"]] if self.label_index["neutral"] is not None
                   else np.zeros(len(probs), dtype=np.float32))
        return binary, neutral

    def predict(self, texts: Union[str, List[str]], batch_size: int = 64) -> List[dict]:
        """Kết quả dễ đọc cho từng câu: nhãn gốc của model + nhãn quy về dataset + xác suất."""
        if isinstance(texts, str):
            texts = [texts]
        probs = self.predict_proba(texts, batch_size=batch_size)
        binary, neutral = self.to_dataset_proba(probs)
        rows = []
        for text, p, b, neu in zip(texts, probs, binary, neutral):
            pred = int(b.argmax())
            row = {"text": text,
                   "model_label": self.id2label[int(p.argmax())],
                   "label": ID2LABEL[pred],
                   "confidence": float(b[pred]),
                   "prob_positive": float(b[LABEL2ID["positive"]]),
                   "prob_negative": float(b[LABEL2ID["negative"]])}
            if self.label_index["neutral"] is not None:
                row["prob_neutral_raw"] = float(neu)
            rows.append(row)
        return rows
