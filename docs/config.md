# `src/config.py` – Cấu hình Tập trung (Single Source of Truth)

🔗 **Liên kết:** [README](../README.md) | [chapter_3A](chapter_3A_sentiment_analysis.md) | [file_guide](file_guide.md) | [dataset](dataset.md) | [model](model.md) | [metrics](metrics.md) | [evaluate](evaluate.md)

---

## 1. Vai trò & Triết lý thiết kế

`config.py` đóng vai trò **Single Source of Truth (Nguồn sự thật duy nhất)** cho toàn bộ dự án. Toàn bộ đường dẫn, tên cột, ánh xạ nhãn, danh sách model, và siêu tham số chạy được tập trung tại một nơi duy nhất. Khi cần thay đổi (ví dụ thêm model mới, đổi batch size), chỉ cần sửa ở đây, không phải tìm kiếm trong toàn bộ codebase.

```
sentiment_analysis_project/
├── src/
│   └── config.py       ← file này
├── data/
├── notebooks/
└── outputs/
```

---

## 2. Đường dẫn hệ thống

### 2.1 Lý thuyết – Đường dẫn tương đối vs tuyệt đối

Trong lập trình Python, có hai cách xác định đường dẫn file:
- **Đường dẫn tuyệt đối** (`C:\Users\voanh\...`): phụ thuộc máy, bị hỏng khi di chuyển thư mục.
- **Đường dẫn tương đối động**: dùng vị trí của file Python hiện tại làm gốc, chạy ở đâu cũng đúng.

Dự án dùng cách 2: `Path(__file__).resolve().parents[1]` tính từ vị trí của `config.py` ngược lên 1 cấp để lấy thư mục gốc `sentiment_analysis_project/`.

```
config.py nằm tại: .../sentiment_analysis_project/src/config.py
Path(__file__).resolve()          → .../sentiment_analysis_project/src/config.py
              .parents[0]         → .../sentiment_analysis_project/src/
              .parents[1]         → .../sentiment_analysis_project/   ← PROJECT_ROOT
```

### 2.2 Code khai báo đường dẫn

```python
from pathlib import Path

# Thư mục gốc của project (tính tự động, không hardcode)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR      = PROJECT_ROOT / "data"
DATA_PATH     = DATA_DIR / "sentiment_research_dataset.csv"

OUTPUT_DIR    = PROJECT_ROOT / "outputs"
FIGURE_DIR    = OUTPUT_DIR / "figures"       # biểu đồ PNG
PREDICTION_DIR = OUTPUT_DIR / "predictions"  # CSV dự đoán từng câu
LOG_DIR       = OUTPUT_DIR / "logs"          # nhật ký chạy
```

**Lợi ích thực tế:** Dự án có thể chạy từ bất kỳ thư mục nào, kể cả khi sao chép sang máy khác, mà không cần sửa đường dẫn.

---

## 3. Ánh xạ nhãn (Label Mapping)

### 3.1 Vấn đề: nhãn của dataset không có tài liệu

File CSV gốc từ Kaggle chỉ ghi số nguyên `0` và `1` mà không có tài liệu giải thích. Cần xác định xem nhãn nào là "positive" và nhãn nào là "negative".

### 3.2 Thuật toán xác thực nhãn bằng từ khóa cảm xúc

Phương pháp dùng để xác nhận ý nghĩa nhãn trong notebook EDA (`01_eda_walkthrough.ipynb`):

```
Cho tập từ khóa K = {"sad", "hate", "love", "awesome", ...}
Với mỗi từ khóa k trong K:
    đếm % câu chứa k có nhãn 0 vs nhãn 1
Kết quả:
    "sad"     → 97.5% nhãn 1   ⟹ nhãn 1 = negative
    "hate"    → 95.1% nhãn 1   ⟹ nhãn 1 = negative
    "love"    → 94.3% nhãn 0   ⟹ nhãn 0 = positive
    "awesome" → 96.8% nhãn 0   ⟹ nhãn 0 = positive
```

Kết luận chính thức:
$$\text{ID2LABEL} = \{0: \text{"positive"},\ 1: \text{"negative"}\}$$

### 3.3 Code khai báo nhãn

```python
TEXT_COL  = "Text"       # tên cột văn bản trong file CSV
LABEL_COL = "label"      # tên cột nhãn trong file CSV

# Ánh xạ ID → tên nhãn (đã xác thực bằng EDA)
ID2LABEL   = {0: "positive", 1: "negative"}

# Ánh xạ ngược: tên → ID
LABEL2ID   = {"positive": 0, "negative": 1}

# Danh sách tên nhãn theo thứ tự ID: ["positive", "negative"]
CLASS_NAMES = [ID2LABEL[i] for i in sorted(ID2LABEL)]
```

**Lưu ý quan trọng:** Ánh xạ này khác với ánh xạ nội tại của các model:
- **DistilBERT-SST2 và SiEBERT** dùng: `{0: "NEGATIVE", 1: "POSITIVE"}` (đảo ngược!)
- **Twitter-RoBERTa** dùng: `{0: "negative", 1: "neutral", 2: "positive"}` (3 lớp!)

Do đó module `model.py` phải thực hiện bước ánh xạ lại nhãn — xem chi tiết trong [model.md](model.md).

---

## 4. Danh sách model pretrained

### 4.1 Lý thuyết – Vì sao chọn 3 model này?

Ba model được chọn cố tình đại diện cho 3 trường phái thiết kế khác nhau để so sánh toàn diện:

| Trường phái | Model | Lý do chọn |
|---|---|---|
| **Tốc độ** (nhỏ gọn) | DistilBERT-SST2 | Mô hình nén, 66M tham số, nhanh nhất |
| **Phù hợp miền dữ liệu** | Twitter-RoBERTa | Pretrain trực tiếp trên 58M tweet |
| **Dung lượng** (lớn nhất) | SiEBERT | RoBERTa-large, fine-tune đa miền |

### 4.2 Code khai báo model

```python
DEFAULT_MODEL = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

PRETRAINED_MODELS = [
    {
        "name": "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        "short": "DistilBERT-SST2",
        "about": "DistilBERT 66M tham số, fine-tune trên SST-2 (bình luận phim), 2 nhãn",
    },
    {
        "name": "cardiffnlp/twitter-roberta-base-sentiment-latest",
        "short": "Twitter-RoBERTa",
        "about": "RoBERTa-base 125M tham số, pretrain trên tweet, 3 nhãn (có neutral)",
    },
    {
        "name": "siebert/sentiment-roberta-large-english",
        "short": "SiEBERT",
        "about": "RoBERTa-large 355M tham số, fine-tune trên 15 bộ dữ liệu cảm xúc, 2 nhãn",
    },
]

SAMPLE_SENTENCE = "I love this new phone, but the battery life is a bit disappointing."
```

### 4.3 Hàm `short_name()` – Tên rút gọn

```python
def short_name(model_name: str) -> str:
    """Chuyển tên Hub ID dài sang tên ngắn để đặt tên file và in bảng."""
    for m in PRETRAINED_MODELS:
        if m["name"] == model_name:
            return m["short"]
    # Fallback: lấy phần cuối của đường dẫn Hub
    return str(model_name).rstrip("/").split("/")[-1]
```

**Ví dụ:**
```
short_name("distilbert/distilbert-base-uncased-finetuned-sst-2-english")
→ "DistilBERT-SST2"

# Dùng để đặt tên file:
# outputs/predictions/DistilBERT-SST2.csv
# outputs/figures/confusion_matrix_DistilBERT-SST2.png
```

---

## 5. Lớp `Config` – Tham số chạy

### 5.1 Lý thuyết – Python `@dataclass`

`@dataclass` là decorator của Python tự động sinh phương thức `__init__`, `__repr__`, `__eq__` từ danh sách trường dữ liệu. Giúp định nghĩa cấu trúc tham số ngắn gọn hơn so với lớp thông thường.

```python
# Không dùng dataclass: phải viết thủ công __init__
class Config:
    def __init__(self, batch_size=64, max_length=128, ...):
        self.batch_size = batch_size
        ...

# Dùng dataclass: ngắn gọn hơn nhiều
@dataclass
class Config:
    batch_size: int = 64
    max_length: int = 128
    ...
```

### 5.2 Code lớp Config

```python
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional

@dataclass
class Config:
    # Danh sách model Hub ID cần đánh giá (mặc định = cả 3 model)
    models: List[str] = field(default_factory=lambda: [m["name"] for m in PRETRAINED_MODELS])

    # Câu mẫu cho demo 4 bước Exercise 1
    sample_sentence: str = SAMPLE_SENTENCE

    # Số câu xử lý trong 1 lần forward pass qua GPU
    batch_size: int = 64

    # Độ dài tối đa (token) – tweet ngắn, 128 là đủ (kiểm tra ở notebook 02)
    max_length: int = 128

    # None = chạy toàn bộ dataset; đặt số nguyên để lấy mẫu
    sample_size: Optional[int] = None

    # Nếu không có GPU, tự động lấy mẫu này câu cho kịp
    cpu_sample_size: int = 20000

    seed: int = 42  # seed cho hàm lấy mẫu stratified

    # Đường dẫn (kế thừa từ các hằng số ở trên)
    data_path: Path = DATA_PATH
    output_dir: Path = OUTPUT_DIR
    figure_dir: Path = FIGURE_DIR
    prediction_dir: Path = PREDICTION_DIR
    log_dir: Path = LOG_DIR

    def to_dict(self) -> dict:
        """Chuyển Config thành dict thuần Python (Path → str) để ghi JSON."""
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(self).items()}
```

### 5.3 Giải thích tham số quan trọng

**`batch_size = 64`**

Batch size là số câu được nạp vào GPU trong một lần. Giá trị 64 được chọn dựa trên:
- RTX 4050 Laptop có 6 GB VRAM
- DistilBERT và Twitter-RoBERTa (~500MB mỗi model) → còn ~5.5 GB để chứa activations
- Tốc độ thực nghiệm: 740 câu/giây (DistilBERT), 543 câu/giây (Twitter-RoBERTa)

Nếu gặp lỗi `CUDA out of memory`, giảm xuống: `python main.py --batch_size 16`

**`max_length = 128`**

Phân tích token length của dataset trong notebook 02 cho thấy:
- Phân vị 95% (P95) của độ dài tweet ≈ 60 token
- Phân vị 99% (P99) ≈ 90 token
- Chọn 128 để đảm bảo không cắt bỏ nội dung quan trọng của 99.9% câu

**`cpu_sample_size = 20_000`**

Tốc độ DistilBERT trên CPU ≈ 30 câu/giây → 110,811 câu × 3 model ≈ **90 phút**. Lấy mẫu 20,000 câu giảm xuống còn ≈ 30 phút và vẫn đủ ý nghĩa thống kê.

**`seed = 42`**

Seed cố định để đảm bảo tính tái lập (reproducibility): chạy nhiều lần sẽ lấy ra cùng một tập mẫu stratified.

---

## 6. Cách dùng Config trong các module khác

```python
# Trong main.py
from src.config import Config

cfg = Config()           # dùng mặc định
cfg.batch_size = 32      # ghi đè một tham số

# Ghi đè từ CLI
if args.batch_size:
    cfg.batch_size = args.batch_size
if args.models:
    cfg.models = args.models

# Truyền cfg vào các hàm khác
evaluate_all(cfg, logger, sample_size=5000)
```

```python
# Trong evaluate.py – đọc tham số từ Config
probs = model.predict_proba(texts, batch_size=cfg.batch_size)
df, stats = prepare_eval_data(cfg, sample_size=sample_size)
out.to_csv(cfg.prediction_dir / f"{name}.csv", ...)
```

---

## 7. Tóm tắt các hằng số & thực thể

| Định danh | Kiểu | Giá trị / Mô tả |
|---|---|---|
| `PROJECT_ROOT` | `Path` | Thư mục gốc `sentiment_analysis_project/`, tính tự động |
| `DATA_PATH` | `Path` | `data/sentiment_research_dataset.csv` |
| `OUTPUT_DIR` | `Path` | `outputs/` – thư mục cha chứa mọi kết quả |
| `FIGURE_DIR` | `Path` | `outputs/figures/` – biểu đồ PNG |
| `PREDICTION_DIR` | `Path` | `outputs/predictions/` – CSV dự đoán |
| `LOG_DIR` | `Path` | `outputs/logs/` – nhật ký |
| `TEXT_COL` | `str` | `"Text"` – tên cột văn bản trong CSV |
| `LABEL_COL` | `str` | `"label"` – tên cột nhãn trong CSV |
| `ID2LABEL` | `dict` | `{0: "positive", 1: "negative"}` |
| `LABEL2ID` | `dict` | `{"positive": 0, "negative": 1}` |
| `CLASS_NAMES` | `list` | `["positive", "negative"]` |
| `DEFAULT_MODEL` | `str` | Hub ID của DistilBERT-SST2 |
| `PRETRAINED_MODELS` | `list[dict]` | 3 model: DistilBERT, Twitter-RoBERTa, SiEBERT |
| `SAMPLE_SENTENCE` | `str` | Câu mẫu cho Exercise 1 bước 3-4 |
| `Config` | `@dataclass` | Tham số chạy: batch_size, max_length, seed, ... |
| `short_name()` | `function` | Chuyển Hub ID → tên ngắn để đặt tên file |
