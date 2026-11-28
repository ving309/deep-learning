"""
dataset.py - Load file CSV bằng thư viện Hugging Face `datasets`, làm sạch tweet,
bỏ trùng lặp, bỏ câu mâu thuẫn nhãn và (nếu cần) lấy mẫu để đánh giá model pretrained.

Ba vấn đề của bộ dữ liệu được xử lý ở đây (chi tiết trong notebook 01):
  1. ~25% số dòng là bản sao, gần như toàn bộ thuộc lớp positive (label 0): người tạo
     dataset đã nhân bản lớp này cho đủ 50/50. Đánh giá trên dữ liệu có bản sao thì
     một câu đoán đúng/sai bị đếm nhiều lần -> bỏ trùng để kết quả phản ánh đúng.
  2. Một số câu giống hệt nhau nhưng có 2 nhãn khác nhau -> bỏ.
  3. Tweet có nhiều nhiễu: @mention, link, ký tự HTML (&amp; &lt; ...).
"""

import html
import re
from typing import Dict, Optional, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import ID2LABEL, LABEL_COL, TEXT_COL, Config
from .utils import check_file_exists, ensure_dirs, save_json

# ----------------------------------------------------------------------------
# 1. Làm sạch văn bản
# ----------------------------------------------------------------------------
URL_RE = re.compile(r"(https?://\S+|www\.\S+)", flags=re.IGNORECASE)
MENTION_RE = re.compile(r"@\w+")
SPACE_RE = re.compile(r"\s+")


def clean_text(text) -> str:
    """
    Làm sạch NHẸ một tweet. Cố tình KHÔNG xóa stopword, dấu câu hay đổi chữ thường,
    vì model Transformer pretrained cần câu gần tự nhiên nhất ("not" quyết định cảm xúc).
      - giải mã ký tự HTML:  "&amp;" -> "&",  "&lt;3" -> "<3"
      - thay link bằng chữ "http" và @tên_người_dùng bằng "@user"
        (đúng cách model Twitter-RoBERTa của CardiffNLP đã được tiền xử lý khi pretrain)
      - gộp nhiều khoảng trắng thành một
    """
    text = html.unescape(str(text))
    text = URL_RE.sub("http", text)
    text = MENTION_RE.sub("@user", text)
    text = SPACE_RE.sub(" ", text).strip()
    return text


# ----------------------------------------------------------------------------
# 2. Load dữ liệu
# ----------------------------------------------------------------------------
def load_raw_dataset(path):
    """Load file CSV bằng `datasets.load_dataset("csv", ...)` -> datasets.Dataset (Apache Arrow)."""
    from datasets import load_dataset

    path = check_file_exists(
        path, hint="Tải file CSV từ Kaggle rồi đặt vào thư mục data/ với đúng tên file."
    )
    return load_dataset("csv", data_files=str(path), split="train")


def load_raw_data(path) -> pd.DataFrame:
    """Load CSV bằng `datasets` rồi chuyển sang pandas để làm sạch, bỏ trùng cho tiện."""
    df = load_raw_dataset(path).to_pandas()
    missing = {TEXT_COL, LABEL_COL} - set(df.columns)
    if missing:
        raise ValueError(f"File CSV thiếu cột {missing}. Các cột hiện có: {list(df.columns)}")
    return df


def preprocess_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """
    Trả về (df_sạch, thống_kê). df_sạch có 2 cột: 'text' (đã làm sạch) và 'label'.
    Thống kê ghi lại số dòng bị loại ở từng bước để đưa vào báo cáo.
    """
    stats = {"raw_rows": int(len(df))}
    out = df[[TEXT_COL, LABEL_COL]].rename(columns={TEXT_COL: "text", LABEL_COL: "label"})

    out = out.dropna(subset=["text", "label"])
    stats["after_dropna"] = int(len(out))

    out["label"] = out["label"].astype(int)
    out = out[out["label"].isin(list(ID2LABEL))]
    stats["after_valid_label"] = int(len(out))

    out["text"] = out["text"].map(clean_text)
    out = out[out["text"].str.len() > 0]
    stats["after_clean_empty"] = int(len(out))

    n_labels = out.groupby("text")["label"].transform("nunique")
    stats["conflicting_rows_removed"] = int((n_labels > 1).sum())
    out = out[n_labels == 1]

    before = len(out)
    out = out.drop_duplicates(subset="text", keep="first")
    stats["duplicate_rows_removed"] = int(before - len(out))

    out = out.reset_index(drop=True)
    stats["final_rows"] = int(len(out))
    stats["final_label_counts"] = {ID2LABEL[k]: int(v)
                                   for k, v in out["label"].value_counts().sort_index().items()}
    return out, stats


def sample_stratified(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    """Lấy n câu ngẫu nhiên nhưng giữ đúng tỉ lệ nhãn (stratified)."""
    if not n or n >= len(df):
        return df.reset_index(drop=True)
    sample, _ = train_test_split(df, train_size=n, stratify=df["label"], random_state=seed)
    return sample.reset_index(drop=True)


def prepare_eval_data(cfg: Optional[Config] = None, sample_size: Optional[int] = None,
                      logger=None, save: bool = True):
    """
    Đọc CSV -> làm sạch, bỏ trùng -> lấy mẫu (nếu có) -> lưu outputs/eval_data.csv.
    Trả về (df, stats). Đây là dữ liệu dùng để đánh giá các model pretrained.
    """
    cfg = cfg or Config()
    log = logger.info if logger else print

    raw = load_raw_data(cfg.data_path)
    log(f"Load {len(raw):,} dòng từ {cfg.data_path.name} bằng datasets.load_dataset('csv')")
    df, stats = preprocess_dataframe(raw)
    log(f"Sau tiền xử lý còn {stats['final_rows']:,} câu "
        f"(bỏ {stats['duplicate_rows_removed']:,} dòng trùng, "
        f"{stats['conflicting_rows_removed']:,} dòng mâu thuẫn nhãn) | "
        f"{stats['final_label_counts']}")

    if sample_size:
        df = sample_stratified(df, sample_size, cfg.seed)
        log(f"Lấy mẫu stratified {len(df):,} câu để đánh giá (seed={cfg.seed})")
    stats["eval_rows"] = int(len(df))
    stats["eval_label_counts"] = {ID2LABEL[k]: int(v)
                                  for k, v in df["label"].value_counts().sort_index().items()}

    if save:
        ensure_dirs(cfg.output_dir)
        df.to_csv(cfg.output_dir / "eval_data.csv", index=False)
        save_json(stats, cfg.output_dir / "data_stats.json")
    return df, stats


def to_hf_dataset(df: pd.DataFrame):
    """DataFrame -> datasets.Dataset với cột label kiểu ClassLabel (biết tên nhãn)."""
    from datasets import ClassLabel, Dataset

    ds = Dataset.from_pandas(df[["text", "label"]].reset_index(drop=True), preserve_index=False)
    return ds.cast_column("label", ClassLabel(names=[ID2LABEL[i] for i in sorted(ID2LABEL)]))
