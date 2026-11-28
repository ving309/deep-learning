"""
config.py - Cấu hình chung: đường dẫn, các model pretrained trên Hugging Face Hub,
ánh xạ nhãn của dataset và các tham số khi chạy dự đoán.

Lab 3A = Exercise 1 "Sentiment Analysis with Hugging Face": KHÔNG train model,
chỉ dùng model đã được huấn luyện sẵn (pretrained) để phân tích cảm xúc.
"""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional

# ----------------------------------------------------------------------------
# 1. Đường dẫn (tính từ thư mục gốc project nên chạy ở đâu cũng đúng)
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
DATA_PATH = DATA_DIR / "sentiment_research_dataset.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"          # biểu đồ
PREDICTION_DIR = OUTPUT_DIR / "predictions"  # dự đoán của từng model trên dataset
LOG_DIR = OUTPUT_DIR / "logs"

# ----------------------------------------------------------------------------
# 2. Dữ liệu
# ----------------------------------------------------------------------------
TEXT_COL = "Text"
LABEL_COL = "label"

# Đã kiểm tra trong notebook 01: label 0 = TÍCH CỰC, label 1 = TIÊU CỰC
ID2LABEL = {0: "positive", 1: "negative"}
LABEL2ID = {name: idx for idx, name in ID2LABEL.items()}
CLASS_NAMES = [ID2LABEL[i] for i in sorted(ID2LABEL)]

# ----------------------------------------------------------------------------
# 3. Model pretrained trên Hugging Face Hub (Exercise 1 - bước 2)
# ----------------------------------------------------------------------------
# Model chính: model mặc định của pipeline("sentiment-analysis"),
# DistilBERT đã fine-tune sẵn trên SST-2 (câu bình luận phim, 2 nhãn).
DEFAULT_MODEL = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

# Các model đem ra so sánh trên dataset (mục "Which" của báo cáo)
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

# Câu mẫu cho bước 3 và 4 của Exercise 1
SAMPLE_SENTENCE = "I love this new phone, but the battery life is a bit disappointing."


# ----------------------------------------------------------------------------
# 4. Tham số khi chạy
# ----------------------------------------------------------------------------
@dataclass
class Config:
    models: List[str] = field(default_factory=lambda: [m["name"] for m in PRETRAINED_MODELS])
    sample_sentence: str = SAMPLE_SENTENCE
    batch_size: int = 64
    max_length: int = 128         # tweet ngắn, 128 token là dư (xem notebook 02)
    sample_size: Optional[int] = None   # None = đánh giá trên toàn bộ dataset sau khi làm sạch
    cpu_sample_size: int = 20000        # máy KHÔNG có GPU thì tự lấy mẫu chừng này câu cho kịp
    seed: int = 42

    data_path: Path = DATA_PATH
    output_dir: Path = OUTPUT_DIR
    figure_dir: Path = FIGURE_DIR
    prediction_dir: Path = PREDICTION_DIR
    log_dir: Path = LOG_DIR

    def to_dict(self) -> dict:
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(self).items()}


def short_name(model_name: str) -> str:
    """Tên ngắn để in bảng / đặt tên file."""
    for m in PRETRAINED_MODELS:
        if m["name"] == model_name:
            return m["short"]
    return str(model_name).rstrip("/").split("/")[-1]
