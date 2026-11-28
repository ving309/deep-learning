# `src/metrics.py` – Đo lường Hiệu năng & Hàm Tổn thất

🔗 **Liên kết:** [README](../README.md) | [chapter_3A](chapter_3A_sentiment_analysis.md) | [file_guide](file_guide.md) | [config](config.md) | [dataset](dataset.md) | [model](model.md) | [evaluate](evaluate.md)

---

## 1. Vai trò trong hệ thống

`metrics.py` cung cấp **tầng đo lường (Metrics Layer)**: tính toán tất cả các chỉ số đánh giá hiệu năng model sau khi `model.py` cho ra kết quả dự đoán. Đây là nơi duy nhất trong codebase chịu trách nhiệm tính Loss, Accuracy, Precision, Recall, F1, ROC-AUC, và Confusion Matrix.

---

## 2. Lý do cần nhiều chỉ số đánh giá

Sau khi làm sạch, tập dữ liệu có phân bố lệch: **33.1% positive / 66.8% negative (tỉ lệ ≈ 1:2)**.

**Nghịch lý Accuracy (Accuracy Paradox):** Một model ngây thơ luôn đoán "negative" đạt ngay 66.8% Accuracy mà không học được gì. Con số này gây ảo tưởng hiệu năng cao.

Do đó, hệ thống sử dụng bộ 6 chỉ số bổ trợ nhau:

| Chỉ số | Phát hiện gì | Yếu điểm |
|---|---|---|
| **Loss (Cross-Entropy)** | Chất lượng xác suất (calibration) | — |
| **Accuracy** | Tỉ lệ đúng tổng thể | Bị lừa bởi dữ liệu lệch |
| **Precision (macro)** | Độ chính xác dự đoán | Không phát hiện bỏ sót |
| **Recall (macro)** | Mức độ phủ, không bỏ sót | Không phát hiện đoán sai |
| **F1-macro** | Cân bằng giữa Precision & Recall | — |
| **ROC-AUC** | Khả năng phân biệt 2 lớp, bất biến ngưỡng | Khó giải thích trực quan |

---

## 3. Hàm `softmax()` – Chuyển Logits thành Xác suất

### 3.1 Lý thuyết

Hàm softmax chuyển vector điểm số (logits) $z \in \mathbb{R}^C$ thành phân phối xác suất $p \in (0,1)^C$ với $\sum_i p_i = 1$:

$$p_i = \frac{e^{z_i}}{\sum_{j=1}^{C} e^{z_j}}$$

**Vấn đề tràn số:** Khi logits rất lớn (ví dụ $z = [1000, 2000]$), $e^{2000}$ sẽ vượt giới hạn float64 → `inf`. Giải pháp: trừ $z_{\max}$ trước khi tính (kết quả softmax không đổi):

$$p_i = \frac{e^{z_i - z_{\max}}}{\sum_{j=1}^{C} e^{z_j - z_{\max}}}$$

**Chứng minh tính đúng đắn:**
$$\frac{e^{z_i - c}}{\sum_j e^{z_j - c}} = \frac{e^{z_i} \cdot e^{-c}}{\sum_j e^{z_j} \cdot e^{-c}} = \frac{e^{z_i}}{\sum_j e^{z_j}} \quad \forall c$$

### 3.2 Code

```python
import numpy as np

def softmax(logits: np.ndarray) -> np.ndarray:
    """
    Hàm softmax ổn định số học.
    Dùng trong notebook để demo bước logits → xác suất tường minh.
    (model.py dùng torch.softmax trên GPU để tốc độ cao hơn.)
    """
    logits = np.asarray(logits, dtype=np.float64)
    logits = logits - logits.max(axis=-1, keepdims=True)  # trick ổn định
    exp = np.exp(logits)
    return exp / exp.sum(axis=-1, keepdims=True)
```

**Ví dụ:**
```python
softmax(np.array([4.1291, -3.3747]))  # logits thực tế của DistilBERT với câu mẫu
# → array([0.9994, 0.0006])
# → NEGATIVE với confidence 99.94%
```

---

## 4. Hàm `cross_entropy_loss()` – Mất mát Cross-Entropy

### 4.1 Lý thuyết

Cross-Entropy Loss (Log Loss) đo lường **chất lượng hiệu chỉnh xác suất (probability calibration)** của model. Nó không chỉ quan tâm đến việc đoán đúng hay sai, mà phạt nặng những dự đoán sai nhưng có độ tự tin cao.

Công thức tổng quát cho bài toán $C$ lớp:

$$\mathcal{L}_{CE} = -\frac{1}{N} \sum_{i=1}^{N} \sum_{c=1}^{C} y_{i,c} \log(p_{i,c})$$

Với bài toán nhị phân ($C=2$), do $y_{i,c}$ là one-hot (chỉ 1 lớp đúng), rút gọn thành:

$$\mathcal{L}_{CE} = -\frac{1}{N} \sum_{i=1}^{N} \log\!\bigl(p_i^{(y_i)}\bigr)$$

Trong đó $p_i^{(y_i)}$ là xác suất model gán cho **nhãn đúng** của mẫu thứ $i$.

### 4.2 Phân tích ý nghĩa Loss

| Trường hợp | Xác suất nhãn đúng | Loss đóng góp |
|---|---|---|
| Đoán đúng, rất tự tin | $p = 0.999$ | $-\log(0.999) \approx 0.001$ (rất thấp) |
| Đoán đúng, phân vân | $p = 0.6$ | $-\log(0.6) \approx 0.511$ |
| Đoán sai, phân vân | $p = 0.4$ | $-\log(0.4) \approx 0.916$ |
| Đoán sai, rất tự tin | $p = 0.001$ | $-\log(0.001) \approx 6.908$ (rất cao) |

**Kết luận từ kết quả thực nghiệm:**
- Twitter-RoBERTa: Loss = 0.7457 → xác suất nhãn đúng trung bình ≈ $e^{-0.7457} \approx 47.4\%$ (model khá phân vân)
- DistilBERT-SST2: Loss = 1.1806 → xác suất nhãn đúng trung bình ≈ $e^{-1.1806} \approx 30.7\%$ (ít tự tin hơn)
- SiEBERT: Loss = 1.4847 → xác suất nhãn đúng trung bình ≈ $e^{-1.4847} \approx 22.6\%$ (kém hiệu chỉnh nhất)

Mặc dù SiEBERT lớn nhất (355M tham số), nó kém hiệu chỉnh nhất trên tập dữ liệu tweet vì được fine-tune trên các miền dữ liệu khác (không phải tweet).

### 4.3 Code

```python
def cross_entropy_loss(y_true: Sequence[int], y_prob: np.ndarray) -> float:
    """
    Cross-entropy trung bình = -mean(log p(nhãn đúng)).

    Args:
        y_true: nhãn thật, shape (n,), giá trị ∈ {0, 1}
        y_prob: xác suất 2 lớp theo quy ước dataset, shape (n, 2)
                cột 0 = p(positive), cột 1 = p(negative)

    Returns:
        float: loss trung bình (> 0, càng thấp càng tốt)
    """
    y_true = np.asarray(y_true).astype(int)

    # Lấy xác suất tại cột đúng với nhãn thật của từng mẫu
    # np.arange(n) = [0, 1, 2, ..., n-1]  → chỉ số dòng
    # y_true       = [1, 0, 1, ..., 0]    → chỉ số cột (nhãn đúng)
    p = np.asarray(y_prob)[np.arange(len(y_true)), y_true]

    # Clip tránh log(0) = -∞ (xảy ra khi model cực kỳ chắc chắn sai)
    p = np.clip(p, 1e-12, 1.0)

    return float(-np.log(p).mean())
```

**Ví dụ minh họa:**
```python
y_true = np.array([0, 1, 0])      # positive, negative, positive
y_prob = np.array([
    [0.9, 0.1],   # dự đoán: 90% positive  → đúng
    [0.3, 0.7],   # dự đoán: 70% negative  → đúng
    [0.2, 0.8],   # dự đoán: 80% negative  → SAI (thật là positive)
])

# p tại nhãn đúng:
# mẫu 0: y_true=0 → p=y_prob[0,0]=0.9
# mẫu 1: y_true=1 → p=y_prob[1,1]=0.7
# mẫu 2: y_true=0 → p=y_prob[2,0]=0.2

loss = -(log(0.9) + log(0.7) + log(0.2)) / 3
     = -((-0.105) + (-0.357) + (-1.609)) / 3
     = 0.690
```

---

## 5. Hàm `compute_classification_metrics()` – Accuracy, Precision, Recall, F1

### 5.1 Lý thuyết – Ma trận nhầm lẫn (Confusion Matrix)

Với 2 lớp (positive=0, negative=1), ma trận nhầm lẫn 2×2:

$$\begin{pmatrix} TP & FN \\ FP & TN \end{pmatrix}$$

| | Dự đoán Positive | Dự đoán Negative |
|---|---|---|
| **Thật Positive** | TP (True Positive) | FN (False Negative) |
| **Thật Negative** | FP (False Positive) | TN (True Negative) |

### 5.2 Accuracy

$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN} = \frac{\text{đoán đúng}}{\text{tổng mẫu}}$$

**Khi nào Accuracy không đáng tin?** Khi dữ liệu lệch: với 33.1% positive / 66.8% negative, model luôn đoán "negative" đạt 66.8% Accuracy mà không học gì.

### 5.3 Precision và Recall

Với lớp positive:
$$\text{Precision}_{\text{pos}} = \frac{TP}{TP + FP} \quad \text{(trong số các câu được đoán là positive, bao nhiêu % đúng?)}$$

$$\text{Recall}_{\text{pos}} = \frac{TP}{TP + FN} \quad \text{(trong số các câu thực sự positive, bao nhiêu % được phát hiện?)}$$

**Đánh đổi Precision-Recall:** Khi tăng ngưỡng quyết định (threshold), Precision tăng nhưng Recall giảm và ngược lại.

### 5.4 F1-Score và F1-Macro

**F1-Score** là trung bình điều hòa (harmonic mean) của Precision và Recall — phạt nặng khi một trong hai thấp:

$$F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

**F1-Macro** lấy trung bình F1 của từng lớp, coi mỗi lớp quan trọng như nhau:

$$F_1^{\text{macro}} = \frac{F_1^{\text{positive}} + F_1^{\text{negative}}}{2}$$

Lợi ích: Không bị lệch bởi lớp đa số (negative). Muốn F1-macro cao, model phải giỏi cả 2 lớp.

**Ví dụ so sánh:**
```
Model A (luôn đoán negative):
  F1_positive = 0.000  (không phát hiện được câu positive nào)
  F1_negative = 0.801
  F1_macro    = 0.400  ← thấp, bóc trần sự thật

Model B (Twitter-RoBERTa thực tế):
  F1_positive = 0.6908
  F1_negative = 0.7924
  F1_macro    = 0.7416 ← cao hơn nhiều
```

### 5.5 Code

```python
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from functools import lru_cache

@lru_cache(maxsize=1)
def load_hf_metrics():
    """
    Tải metrics từ thư viện Hugging Face `evaluate`.
    Cache bằng @lru_cache để chỉ load 1 lần dù gọi nhiều lần.
    Fallback sang scikit-learn nếu mất mạng (kết quả giống hệt).
    """
    try:
        import evaluate
        return {name: evaluate.load(name) for name in ["accuracy", "precision", "recall", "f1"]}
    except Exception as e:
        warnings.warn(f"Không tải được metric ({type(e).__name__}). Dùng scikit-learn thay thế.")
        return None


def compute_classification_metrics(y_true, y_pred) -> Dict[str, float]:
    """
    Tính tất cả chỉ số phân loại: accuracy, precision/recall/f1 macro & weighted,
    và F1 riêng từng lớp (f1_positive, f1_negative).
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    hf = load_hf_metrics()

    if hf is not None:
        # Dùng thư viện Hugging Face `evaluate`
        kw = dict(predictions=y_pred, references=y_true)
        metrics = {
            "accuracy":         hf["accuracy"].compute(**kw)["accuracy"],
            "precision_macro":  hf["precision"].compute(**kw, average="macro",
                                                        zero_division=0)["precision"],
            "recall_macro":     hf["recall"].compute(**kw, average="macro",
                                                     zero_division=0)["recall"],
            "f1_macro":         hf["f1"].compute(**kw, average="macro")["f1"],
            "f1_weighted":      hf["f1"].compute(**kw, average="weighted")["f1"],
        }
        # F1 riêng từng lớp: [f1_positive, f1_negative]
        per_class_f1 = hf["f1"].compute(**kw, average=None, labels=LABEL_IDS)["f1"]
    else:
        # Fallback: scikit-learn (kết quả giống hệt)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0)
        metrics = {
            "accuracy":        accuracy_score(y_true, y_pred),
            "precision_macro": precision,
            "recall_macro":    recall,
            "f1_macro":        f1,
            "f1_weighted":     f1_score(y_true, y_pred, average="weighted", zero_division=0),
        }
        per_class_f1 = f1_score(y_true, y_pred, average=None, labels=LABEL_IDS, zero_division=0)

    # Thêm F1 từng lớp: "f1_positive", "f1_negative"
    for name, value in zip(CLASS_NAMES, np.atleast_1d(per_class_f1)):
        metrics[f"f1_{name}"] = value

    return {k: float(v) for k, v in metrics.items()}
```

---

## 6. ROC-AUC – Diện tích dưới đường cong ROC

### 6.1 Lý thuyết

**Đường cong ROC** (Receiver Operating Characteristic) biểu diễn mối quan hệ giữa:
- **True Positive Rate (TPR / Recall)**: $\frac{TP}{TP+FN}$
- **False Positive Rate (FPR)**: $\frac{FP}{FP+TN}$

khi quét ngưỡng quyết định $\tau$ từ 0 đến 1. Mỗi giá trị $\tau$ cho 1 điểm (FPR, TPR) trên đồ thị.

**AUC (Area Under Curve)** là tích phân diện tích dưới đường ROC. Ý nghĩa xác suất:

$$\text{AUC} = P\!\left(p_{\text{neg}}(x_{\text{neg}}) > p_{\text{neg}}(x_{\text{pos}})\right)$$

*"Xác suất model gán điểm số cao hơn cho một mẫu negative ngẫu nhiên so với một mẫu positive ngẫu nhiên."*

| AUC | Ý nghĩa |
|---|---|
| 1.0 | Model phân biệt hoàn hảo |
| 0.9+ | Rất tốt |
| 0.8–0.9 | Tốt |
| 0.7–0.8 | Chấp nhận được |
| 0.5 | Đoán ngẫu nhiên (random) |
| < 0.5 | Tệ hơn ngẫu nhiên |

**Ưu điểm của AUC:** Bất biến với sự mất cân bằng nhãn và với phép biến đổi đơn điệu của xác suất (chỉ cần thứ tự đúng, không cần giá trị chính xác).

### 6.2 Kết quả thực nghiệm

```
AUC Twitter-RoBERTa = 0.8535  → tốt nhất (domain-specific)
AUC SiEBERT        = 0.8210  → tốt
AUC DistilBERT-SST2 = 0.7897  → chấp nhận được (domain mismatch: phim→tweet)
```

### 6.3 Code tính AUC trong `detailed_report()`

```python
from sklearn.metrics import roc_auc_score

# Tính AUC cho bài toán 2 lớp
# Dùng xác suất cột 1 (negative) làm "điểm số dương"
# (Quy ước: label=1 là "negative" = lớp dương trong ROC)
roc_auc = float(roc_auc_score(y_true, np.asarray(y_prob)[:, 1]))
```

**Lưu ý:** AUC 2 lớp đối xứng — dùng cột 0 hay cột 1 cho kết quả như nhau. Dùng cột 1 (`negative`) theo quy ước phổ biến.

---

## 7. Hàm `detailed_report()` – Báo cáo đầy đủ

### 7.1 Mục đích

Tổng hợp tất cả chỉ số và cấu trúc báo cáo hoàn chỉnh cho 1 model.

### 7.2 Code

```python
from sklearn.metrics import classification_report, confusion_matrix

def detailed_report(y_true, y_pred, y_prob=None) -> Dict:
    """
    Báo cáo đầy đủ: loss, chỉ số, classification report, confusion matrix, ROC-AUC.

    Returns:
        dict với các key:
          "metrics"            : dict tất cả chỉ số số học
          "classification_report" : dict chi tiết theo lớp (từ sklearn)
          "classification_report_text" : string dạng bảng in đẹp
          "confusion_matrix"   : list 2D (Python native, để ghi JSON)
          "n_samples"          : số mẫu
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(range(len(CLASS_NAMES)))  # [0, 1]

    report = {
        "metrics": compute_classification_metrics(y_true, y_pred),

        # Dict chi tiết theo lớp: precision, recall, f1 của từng class
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, target_names=CLASS_NAMES,
            output_dict=True, zero_division=0
        ),
        # String bảng in đẹp cho file .txt
        "classification_report_text": classification_report(
            y_true, y_pred, labels=labels, target_names=CLASS_NAMES,
            digits=4, zero_division=0
        ),
        # Ma trận nhầm lẫn dạng list Python (để serialize JSON)
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "n_samples": int(len(y_true)),
    }

    if y_prob is not None:
        # Thêm Loss và AUC (cần y_prob)
        report["metrics"] = {
            "loss": cross_entropy_loss(y_true, y_prob),  # thêm đầu
            **report["metrics"]
        }
        if len(np.unique(y_true)) == 2:
            report["metrics"]["roc_auc"] = float(roc_auc_score(y_true, np.asarray(y_prob)[:, 1]))

    return report
```

### 7.3 Ví dụ output `detailed_report()`

```
{
  "metrics": {
    "loss":             0.7457,
    "accuracy":         0.7516,
    "precision_macro":  0.7429,
    "recall_macro":     0.7732,
    "f1_macro":         0.7416,
    "f1_weighted":      0.7587,
    "f1_positive":      0.6908,
    "f1_negative":      0.7924,
    "roc_auc":          0.8535
  },
  "classification_report": {
    "positive": {"precision": 0.5881, "recall": 0.8371, "f1-score": 0.6908, "support": 36735},
    "negative": {"precision": 0.8977, "recall": 0.7092, "f1-score": 0.7924, "support": 74076},
    ...
  },
  "confusion_matrix": [[30736, 5999], [21548, 52528]],
  "n_samples": 110811
}
```

---

## 8. Hiệu năng thực nghiệm 3 model

| Model | Loss | Accuracy | Prec(macro) | Recall(macro) | F1-macro | F1-pos | F1-neg | AUC |
|---|---|---|---|---|---|---|---|---|
| DistilBERT-SST2 | 1.1806 | 0.7454 | 0.7120 | 0.7054 | 0.7084 | **0.6044** | **0.8123** | 0.7897 |
| **Twitter-RoBERTa** | **0.7457** | **0.7516** | **0.7429** | **0.7732** | **0.7416** | **0.6908** | 0.7924 | **0.8535** |
| SiEBERT | 1.4847 | 0.7359 | 0.7241 | 0.7512 | 0.7240 | 0.6667 | 0.7813 | 0.8210 |

**Phân tích:**
- **Twitter-RoBERTa thắng toàn diện**: Loss thấp nhất, Accuracy cao nhất, F1-macro cao nhất, AUC cao nhất → minh chứng cho tầm quan trọng của **domain-specific pretraining** (58M tweets).
- **DistilBERT-SST2 bỏ sót 41% câu positive** (Recall_pos ≈ 58.7%, F1_pos = 0.6044): model được fine-tune trên bình luận phim (SST-2), ngôn ngữ tweet rất khác → domain mismatch.
- **SiEBERT (lớn nhất) không thắng**: 355M tham số fine-tune đa miền không bù được thiếu hụt dữ liệu tweet trong training.

---

## 9. Tóm tắt hàm

| Hàm | Đầu vào | Đầu ra | Mô tả |
|---|---|---|---|
| `softmax(logits)` | `np.ndarray` | `np.ndarray` | Softmax ổn định số học (demo/notebook) |
| `load_hf_metrics()` | — | `dict` hoặc `None` | Load metrics HF, cache bằng `@lru_cache` |
| `metrics_backend()` | — | `str` | "evaluate" hoặc "scikit-learn" |
| `compute_classification_metrics(y_true, y_pred)` | `Sequence[int] × 2` | `dict[str, float]` | Accuracy, Precision, Recall, F1 macro/weighted/per-class |
| `cross_entropy_loss(y_true, y_prob)` | `Sequence[int], np.ndarray` | `float` | Cross-entropy trung bình |
| `detailed_report(y_true, y_pred, y_prob)` | `...` | `dict` | Báo cáo đầy đủ: metrics + classification report + confusion matrix + AUC |
