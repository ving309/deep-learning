# `src/model.py` – Wrapper Mô hình & Suy luận (Model Abstraction Layer)

🔗 **Liên kết:** [README](../README.md) | [chapter_3A](chapter_3A_sentiment_analysis.md) | [file_guide](file_guide.md) | [config](config.md) | [dataset](dataset.md) | [metrics](metrics.md) | [evaluate](evaluate.md)

---

## 1. Vai trò trong hệ thống

`model.py` đóng vai trò **Model Abstraction Layer** – tầng trừu tượng hóa toàn bộ logic tương tác với các model ngôn ngữ từ Hugging Face Hub. Module này cung cấp 2 cấp độ API:

| Cấp độ | Hàm/Lớp | Dùng khi nào |
|---|---|---|
| **Cao** (dễ dùng) | `load_pipeline()` | Demo nhanh 1 câu (Exercise 1 bước 2, 4) |
| **Thấp** (linh hoạt) | `PretrainedSentimentModel` | Đánh giá hàng loạt trên dataset |

---

## 2. Cơ sở lý thuyết – Kiến trúc Transformer Encoder

### 2.1 Luồng dữ liệu qua model

Cả 3 model dùng trong dự án đều thuộc kiến trúc **Transformer Encoder-only** với cơ chế Scaled Dot-Product Attention:

```
Câu đầu vào: "I love this new phone, but the battery life is a bit disappointing."
                                    ↓ Tokenizer
Token IDs: [101, 1045, 2293, 2023, 2047, 3042, 1010, 2021, 1996, 6046, 2166, 2003,
            1037, 2978, 15640, 1012, 102]
Tokens:    [CLS,  i,   love, this,  new, phone,  ,,  but,  the, battery, life,  is,
              a,  bit, disappointing,  .,  SEP]
                                    ↓ Embedding Layer (Token + Position)
Vector đầu vào X ∈ ℝ^(17 × 768)
                                    ↓ N Transformer Blocks (6/12/24 lớp)
Vector ẩn H ∈ ℝ^(17 × 768) — mỗi token có ngữ cảnh của cả câu
                                    ↓ Lấy vector [CLS] (vị trí 0)
h_CLS ∈ ℝ^768 — đại diện ngữ nghĩa toàn câu
                                    ↓ Linear Classifier (768 → C classes)
Logits z ∈ ℝ^C (C=2 hoặc C=3 tùy model)
                                    ↓ Softmax
Xác suất p ∈ (0,1)^C — phân phối xác suất qua các lớp
```

### 2.2 Cơ chế Self-Attention

Mỗi Transformer Block tính toán attention score giữa các cặp token:

$$Q = XW_Q, \quad K = XW_K, \quad V = XW_V$$

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

Trong đó $\sqrt{d_k}$ chuẩn hóa để tránh gradient vanishing khi chiều $d_k$ lớn.

**Multi-Head Attention** chạy $h$ đầu song song trên các không gian con khác nhau rồi ghép lại:

$$\text{MultiHead}(Q,K,V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h) W_O$$

### 2.3 Hàm Softmax chuyển Logits → Xác suất

$$p_i = \frac{e^{z_i}}{\sum_{j=1}^C e^{z_j}} \quad \forall i \in \{1, \ldots, C\}$$

Đảm bảo $\sum_i p_i = 1$ và $p_i \in (0, 1)$. Model thực hiện softmax trên logits để thu được phân phối xác suất qua các nhãn.

**Trick ổn định số học** (numerical stability): trừ max trước khi tính exp:
$$p_i = \frac{e^{z_i - z_{\max}}}{\sum_j e^{z_j - z_{\max}}}$$

---

## 3. Hàm `load_pipeline()` – API cấp cao (Exercise 1 bước 2, 4)

### 3.1 `pipeline()` là gì?

`transformers.pipeline()` là **abstraction cao nhất** của Hugging Face — nó tự động:
1. Tải tokenizer và model weights từ Hub (hoặc cache)
2. Tokenize văn bản đầu vào
3. Chạy forward pass qua model
4. Áp dụng softmax + chọn nhãn có xác suất cao nhất

### 3.2 Code

```python
from transformers import pipeline
import torch

def load_pipeline(model_name: str = DEFAULT_MODEL):
    """
    Tạo pipeline sentiment-analysis.
    - device=0  → dùng GPU đầu tiên (CUDA)
    - device=-1 → dùng CPU
    Lần đầu tải model từ Hub (~270MB cho DistilBERT), sau đó dùng cache.
    """
    device = 0 if torch.cuda.is_available() else -1
    return pipeline("sentiment-analysis", model=model_name, device=device)
```

### 3.3 Cách dùng (Exercise 1 bước 4)

```python
# Bước 2: Tải model
clf = load_pipeline("distilbert/distilbert-base-uncased-finetuned-sst-2-english")

# Bước 4: Dự đoán 1 câu
sentence = "I love this new phone, but the battery life is a bit disappointing."
result = clf(sentence)[0]
# → {'label': 'NEGATIVE', 'score': 0.9994}

# Lấy xác suất tất cả nhãn
all_scores = clf(sentence, top_k=None)
# → [{'label': 'NEGATIVE', 'score': 0.9994},
#    {'label': 'POSITIVE', 'score': 0.0006}]
```

**Lưu ý:** `pipeline()` trả về nhãn của model (`NEGATIVE`/`POSITIVE`) khác với quy ước của dataset (`negative`/`positive`). Bước ánh xạ được thực hiện trong `PretrainedSentimentModel`.

---

## 4. Hàm `tokenize_sentence()` – Bước 3 Exercise 1

### 4.1 Mục đích

Trực quan hóa quá trình tokenization: câu văn bản bình thường được chia nhỏ thành các **subword token**, mỗi token có một `input_id` số nguyên và `attention_mask`.

### 4.2 Code

```python
import pandas as pd

def tokenize_sentence(tokenizer, sentence: str) -> pd.DataFrame:
    """
    Trả về DataFrame bảng token / input_id / attention_mask.
    Bao gồm cả token đặc biệt: [CLS] ở đầu, [SEP] ở cuối (BERT)
    hoặc <s> ở đầu, </s> ở cuối (RoBERTa).
    """
    enc = tokenizer(sentence)
    return pd.DataFrame({
        "token":          tokenizer.convert_ids_to_tokens(enc["input_ids"]),
        "input_id":       enc["input_ids"],
        "attention_mask": enc["attention_mask"],
    })
```

### 4.3 Kết quả với câu mẫu

```
Câu: "I love this new phone, but the battery life is a bit disappointing."
Tokenizer: DistilBERT (WordPiece, 30,522 tokens)

| # | token          | input_id | attention_mask |
|---|----------------|----------|----------------|
| 0 | [CLS]          | 101      | 1              |
| 1 | i              | 1045     | 1              |
| 2 | love           | 2293     | 1              |
| 3 | this           | 2023     | 1              |
| 4 | new            | 2047     | 1              |
| 5 | phone          | 3042     | 1              |
| 6 | ,              | 1010     | 1              |
| 7 | but            | 2021     | 1              |
| 8 | the            | 1996     | 1              |
| 9 | battery        | 6046     | 1              |
|10 | life           | 2166     | 1              |
|11 | is             | 2003     | 1              |
|12 | a              | 1037     | 1              |
|13 | bit            | 2978     | 1              |
|14 | disappointing  | 15640    | 1              |
|15 | .              | 1012     | 1              |
|16 | [SEP]          | 102      | 1              |

Tổng: 17 token (gồm 2 token đặc biệt)
```

**`attention_mask = 1`** có nghĩa model sẽ chú ý đến token này; `0` nghĩa là token padding (không chú ý).

---

## 5. Hàm `map_model_labels()` – Ánh xạ nhãn

### 5.1 Vấn đề không tương thích không gian nhãn

Tập dữ liệu dùng quy ước `{0: "positive", 1: "negative"}`, nhưng mỗi model có quy ước riêng:

| Model | `model.config.id2label` | Vấn đề |
|---|---|---|
| DistilBERT-SST2 | `{0: "NEGATIVE", 1: "POSITIVE"}` | Thứ tự đảo ngược, in hoa |
| SiEBERT | `{0: "NEGATIVE", 1: "POSITIVE"}` | Thứ tự đảo ngược, in hoa |
| Twitter-RoBERTa | `{0: "negative", 1: "neutral", 2: "positive"}` | 3 lớp, có "neutral" |

Nếu không ánh xạ, dùng thẳng `argmax()` sẽ cho kết quả sai hoàn toàn.

### 5.2 Thuật toán ánh xạ tự động

```
Đầu vào: id2label = {0: "NEGATIVE", 1: "POSITIVE"}  (ví dụ DistilBERT)
│
├─ Với mỗi (id, name) trong id2label:
│   ├─ name.lower().startswith("pos") → index["positive"] = id
│   ├─ name.lower().startswith("neg") → index["negative"] = id
│   └─ name.lower().startswith("neu") → index["neutral"]  = id
│
└─ Kết quả: {"positive": 1, "negative": 0, "neutral": None}
              ↑ Vị trí cột của p_positive trong ma trận probs
```

Ví dụ với Twitter-RoBERTa (`{0: "negative", 1: "neutral", 2: "positive"}`):
```
→ {"positive": 2, "negative": 0, "neutral": 1}
```

### 5.3 Code

```python
import warnings
from typing import Dict, Optional

def map_model_labels(id2label: Dict[int, str]) -> Dict[str, Optional[int]]:
    """
    Tìm vị trí cột tương ứng với positive/negative/neutral trong ma trận probs.
    Fallback: nếu không đọc được tên nhãn, dùng quy ước 0=neg, cuối=pos.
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

    # Fallback nếu không parse được tên nhãn
    if index["positive"] is None or index["negative"] is None:
        ids = sorted(id2label)
        warnings.warn(f"Không đọc được tên nhãn {id2label}; dùng quy ước 0=neg, {ids[-1]}=pos")
        index = {
            "negative": ids[0],
            "positive": ids[-1],
            "neutral": ids[1] if len(ids) == 3 else None
        }
    return index
```

---

## 6. Lớp `PretrainedSentimentModel` – API cấp thấp

### 6.1 Thiết kế tổng thể

```python
class PretrainedSentimentModel:
    def __init__(self, model_name, device=None, max_length=128):
        # Tải tokenizer và model weights
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device).eval()  # chế độ inference, tắt dropout
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        self.label_index = map_model_labels(self.id2label)  # ánh xạ nhãn

    def predict_proba(self, texts, batch_size=64, clean=True) -> np.ndarray
    def to_dataset_proba(self, probs) -> (np.ndarray, np.ndarray)
    def predict(self, texts, batch_size=64) -> List[dict]
```

### 6.2 `predict_proba()` – Suy luận theo batch

#### Thuật toán sắp xếp theo độ dài (Length-Sorted Batching)

**Vấn đề với padding:** Khi gộp câu ngắn và dài vào một batch, tokenizer phải thêm padding vào câu ngắn cho đủ độ dài câu dài nhất. Điều này lãng phí tính toán.

**Giải pháp:** Sắp xếp câu theo độ dài tăng dần trước khi chia batch, nhờ đó mỗi batch chứa các câu có độ dài gần nhau → padding tối thiểu.

```
Trước sắp xếp: [câu dài 80 token, câu ngắn 10 token, câu ngắn 12 token]
→ Batch padding đến 80: [80, 80, 80] = 240 token thực tế

Sau sắp xếp:  [câu ngắn 10 token, câu ngắn 12 token, câu dài 80 token]
→ Batch 1 [10, 12]: padding đến 12 = 24 token
→ Batch 2 [80]:     không cần padding = 80 token
→ Tổng: 104 token (giảm 57% so với trên)
```

#### Code `predict_proba()`

```python
@torch.no_grad()
def predict_proba(self, texts, batch_size=64, clean=True) -> np.ndarray:
    """
    Trả về ma trận xác suất shape (n_câu, n_lớp_model).
    - Câu được sắp theo độ dài để giảm padding.
    - Dùng Mixed Precision FP16 trên GPU để tăng tốc 2x.
    - Trả lại đúng thứ tự ban đầu sau khi tính xong.
    """
    if isinstance(texts, str):
        texts = [texts]

    # Tùy chọn làm sạch văn bản
    texts = [clean_text(t) if clean else str(t) for t in texts]

    # Sắp xếp theo độ dài: order[i] = chỉ số câu thứ i trong tập sắp xếp
    order = np.argsort([len(t) for t in texts], kind="stable")
    use_amp = self.device.type == "cuda"  # AMP chỉ hoạt động trên CUDA

    probs = np.zeros((len(texts), len(self.id2label)), dtype=np.float32)

    for idx in chunked(list(order), batch_size):
        batch = [texts[i] for i in idx]

        # Tokenize batch: truncation, padding, return PyTorch tensors
        enc = self.tokenizer(
            batch,
            truncation=True,
            max_length=self.max_length,
            padding=True,           # padding đến câu dài nhất trong batch
            return_tensors="pt"
        ).to(self.device)

        # Forward pass với Automatic Mixed Precision (FP16) trên GPU
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = self.model(**enc).logits  # shape: (batch, n_classes)

        # Softmax: logits → xác suất; .float() để tránh tràn số FP16
        probs[idx] = torch.softmax(logits.float(), dim=-1).cpu().numpy()

    return probs
    # Vì idx chứa đúng chỉ số gốc, probs[i] là xác suất của câu thứ i ban đầu
```

**`@torch.no_grad()`:** Decorator tắt hoàn toàn tính toán gradient trong block. Giảm 30-40% bộ nhớ GPU và tăng tốc suy luận vì không cần lưu activation để backprop.

**`torch.autocast("cuda", dtype=torch.float16, enabled=use_amp)`:** Automatic Mixed Precision (AMP) — PyTorch tự động chọn dùng FP16 (nhanh hơn 2x, ít bộ nhớ hơn 2x) hay FP32 cho từng phép tính để đảm bảo độ chính xác số học. `.float()` sau logits để tránh lỗi tràn số khi tính softmax ở FP16.

### 6.3 `to_dataset_proba()` – Tái chuẩn hóa xác suất

#### Lý thuyết – Vấn đề với Twitter-RoBERTa (3 lớp)

Twitter-RoBERTa xuất ra 3 xác suất: $p(\text{neg}),\ p(\text{neu}),\ p(\text{pos})$ với $\sum = 1$.

Tập dữ liệu chỉ có 2 nhãn (positive, negative). Để so sánh fair, cần **bỏ $p(\text{neutral})$ và chuẩn hóa lại**:

$$p'(\text{pos}) = \frac{p(\text{pos})}{p(\text{pos}) + p(\text{neg})}, \quad p'(\text{neg}) = \frac{p(\text{neg})}{p(\text{pos}) + p(\text{neg})}$$

Đảm bảo $p'(\text{pos}) + p'(\text{neg}) = 1$.

**Ví dụ minh họa:**
```
Twitter-RoBERTa cho câu "I love it!":
  p(negative) = 0.05,  p(neutral) = 0.15,  p(positive) = 0.80

Trước chuẩn hóa: tổng pos+neg = 0.85 ≠ 1
Sau chuẩn hóa:   p'(pos) = 0.80/0.85 ≈ 0.941
                 p'(neg) = 0.05/0.85 ≈ 0.059
```

#### Code

```python
def to_dataset_proba(self, probs: np.ndarray):
    """
    Chuyển xác suất nội tại của model → xác suất 2 lớp theo quy ước dataset.
    Trả về: (binary_probs shape (n,2), neutral_probs shape (n,)).
    """
    # Lấy cột xác suất positive và negative từ ma trận probs
    p_pos = probs[:, self.label_index["positive"]]
    p_neg = probs[:, self.label_index["negative"]]

    # Chuẩn hóa: bỏ neutral, ép pos+neg = 1
    total = np.clip(p_pos + p_neg, 1e-12, None)  # clip tránh chia 0
    binary = np.zeros((len(probs), 2), dtype=np.float32)
    binary[:, LABEL2ID["positive"]] = p_pos / total  # cột 0
    binary[:, LABEL2ID["negative"]] = p_neg / total  # cột 1

    # Lấy xác suất neutral (None nếu model 2 lớp)
    neutral = (
        probs[:, self.label_index["neutral"]]
        if self.label_index["neutral"] is not None
        else np.zeros(len(probs), dtype=np.float32)
    )
    return binary, neutral
```

### 6.4 `predict()` – Kết quả dễ đọc

```python
def predict(self, texts, batch_size=64) -> List[dict]:
    """
    Kết quả đầy đủ cho từng câu dưới dạng dict.
    Dùng cho chế độ 'python main.py --mode predict'.
    """
    if isinstance(texts, str):
        texts = [texts]
    probs = self.predict_proba(texts, batch_size=batch_size)
    binary, neutral = self.to_dataset_proba(probs)
    rows = []
    for text, p, b, neu in zip(texts, probs, binary, neutral):
        pred = int(b.argmax())  # 0=positive, 1=negative
        row = {
            "text":          text,
            "model_label":   self.id2label[int(p.argmax())],  # nhãn gốc của model
            "label":         ID2LABEL[pred],                   # nhãn quy về dataset
            "confidence":    float(b[pred]),                   # xác suất nhãn được chọn
            "prob_positive": float(b[LABEL2ID["positive"]]),
            "prob_negative": float(b[LABEL2ID["negative"]]),
        }
        if self.label_index["neutral"] is not None:
            row["prob_neutral_raw"] = float(neu)
        rows.append(row)
    return rows
```

**Ví dụ output:**
```python
model.predict(["I love this!", "worst day ever"])
# →
[
  {
    "text": "I love this!",
    "model_label": "POSITIVE",   # nhãn gốc của DistilBERT
    "label": "positive",          # quy về nhãn dataset
    "confidence": 0.9988,
    "prob_positive": 0.9988,
    "prob_negative": 0.0012
  },
  {
    "text": "worst day ever",
    "model_label": "NEGATIVE",
    "label": "negative",
    "confidence": 0.9997,
    "prob_positive": 0.0003,
    "prob_negative": 0.9997
  }
]
```

---

## 7. So sánh 3 model: Luồng tính toán

### DistilBERT-SST2 (`{0: "NEGATIVE", 1: "POSITIVE"}`)

```
probs[:,0] = P(NEGATIVE),  probs[:,1] = P(POSITIVE)
label_index = {"negative": 0, "positive": 1, "neutral": None}

to_dataset_proba:
  p_pos = probs[:, 1]      ← cột 1
  p_neg = probs[:, 0]      ← cột 0
  total = p_pos + p_neg = 1 (đã là phân phối 2 lớp, không cần chuẩn hóa)
  binary[:, 0] = p_pos     ← LABEL2ID["positive"] = 0
  binary[:, 1] = p_neg     ← LABEL2ID["negative"] = 1
```

### Twitter-RoBERTa (`{0: "negative", 1: "neutral", 2: "positive"}`)

```
probs[:,0] = P(neg), probs[:,1] = P(neu), probs[:,2] = P(pos)
label_index = {"negative": 0, "neutral": 1, "positive": 2}

to_dataset_proba:
  p_pos = probs[:, 2]      ← cột 2
  p_neg = probs[:, 0]      ← cột 0
  total = p_pos + p_neg    (< 1 vì còn p_neu, cần chuẩn hóa)
  binary[:, 0] = p_pos / total
  binary[:, 1] = p_neg / total
  neutral = probs[:, 1]    ← lưu riêng để báo cáo
```

---

## 8. Tóm tắt API

| Hàm/Lớp | Chữ ký | Dùng khi nào |
|---|---|---|
| `load_pipeline(model_name)` | `str → Pipeline` | Demo nhanh, Exercise 1 bước 2+4 |
| `tokenize_sentence(tokenizer, sentence)` | `Tokenizer, str → pd.DataFrame` | Hiển thị tokens, Exercise 1 bước 3 |
| `map_model_labels(id2label)` | `dict → dict` | Ánh xạ vị trí cột nhãn trong probs |
| `PretrainedSentimentModel.__init__` | `model_name, device, max_length` | Khởi tạo model cho batch inference |
| `.predict_proba(texts, batch_size)` | `List[str] → np.ndarray (n,C)` | Xác suất thô theo nhãn của model |
| `.to_dataset_proba(probs)` | `np.ndarray → (np.ndarray, np.ndarray)` | Chuẩn hóa về 2 lớp của dataset |
| `.predict(texts, batch_size)` | `List[str] → List[dict]` | Kết quả dễ đọc, in ra console |
