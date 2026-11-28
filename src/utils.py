"""
utils.py - Các hàm tiện ích dùng chung: kiểm tra file, tạo thư mục, ghi log,
cố định seed, chọn thiết bị, đọc/ghi JSON.
"""

import json
import logging
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional, Union

import numpy as np

PathLike = Union[str, Path]


# ----------------------------------------------------------------------------
# File & thư mục
# ----------------------------------------------------------------------------
def check_file_exists(path: PathLike, hint: str = "") -> Path:
    """Báo lỗi rõ ràng nếu file/thư mục không tồn tại (thay vì lỗi khó hiểu về sau)."""
    path = Path(path)
    if not path.exists():
        msg = f"Không tìm thấy: {path}"
        if hint:
            msg += f"\n-> Gợi ý: {hint}"
        raise FileNotFoundError(msg)
    return path


def ensure_dirs(*dirs: PathLike) -> None:
    """Tạo các thư mục nếu chưa có."""
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


def save_json(obj, path: PathLike) -> None:
    path = Path(path)
    ensure_dirs(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)


def load_json(path: PathLike):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(o):
    """Giúp json.dump hiểu được kiểu của numpy và Path."""
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Không chuyển được kiểu {type(o)} sang JSON")


# ----------------------------------------------------------------------------
# Log
# ----------------------------------------------------------------------------
def setup_logger(name: str = "sentiment", log_dir: Optional[PathLike] = None,
                 level: int = logging.INFO) -> logging.Logger:
    """
    Tạo logger in ra màn hình, đồng thời ghi vào file outputs/logs/<name>_<thời gian>.log
    (nếu truyền log_dir). Gọi nhiều lần cũng không bị in lặp dòng.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")

    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
               for h in logger.handlers):
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(sh)

    if log_dir is not None and not any(isinstance(h, logging.FileHandler) for h in logger.handlers):
        ensure_dirs(log_dir)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        fh = logging.FileHandler(Path(log_dir) / f"{name}_{stamp}.log", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def log_section(logger: logging.Logger, title: str) -> None:
    logger.info("=" * 70)
    logger.info(title)
    logger.info("=" * 70)


# ----------------------------------------------------------------------------
# Tái lập kết quả & thiết bị
# ----------------------------------------------------------------------------
def set_seed(seed: int = 42) -> None:
    """Cố định seed cho random, numpy, torch để chạy lại ra kết quả giống nhau."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device():
    """Trả về 'cuda' nếu có GPU NVIDIA, 'mps' nếu là Mac chip M, còn lại là 'cpu'."""
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe_device() -> str:
    import torch
    device = get_device()
    if device.type == "cuda":
        name = torch.cuda.get_device_name(0)
        mem = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        return f"GPU {name} ({mem:.1f} GB)"
    if device.type == "mps":
        return "Apple MPS"
    return f"CPU ({os.cpu_count()} luồng) - sẽ chạy khá chậm, nên dùng --sample_size để thử trước"


def count_parameters(model) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


# ----------------------------------------------------------------------------
# Khác
# ----------------------------------------------------------------------------
def format_seconds(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"


class Timer:
    """Dùng với 'with Timer() as t: ...' rồi đọc t.elapsed (giây)."""

    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.time() - self.start
        return False


def chunked(items: list, size: int) -> Iterable[list]:
    """Chia list thành từng lô (batch) có kích thước size."""
    for i in range(0, len(items), size):
        yield items[i:i + size]
