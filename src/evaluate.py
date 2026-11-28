"""
evaluate.py - Chạy các model PRETRAINED trên dataset tweet và đánh giá
(Exercise 1, bước 4 làm trên cả bộ dữ liệu thay vì một câu).

Đầu ra (trong outputs/):
  - model_comparison.csv / .md       : BẢNG LOSS VÀ ACCURACY (+ precision, recall, F1, ROC-AUC) của từng model
  - predictions/<model>.csv          : dự đoán từng câu của từng model
  - predictions/<model>_errors.csv   : các câu model đoán sai, sắp theo độ tự tin giảm dần
  - reports/<model>.json, .txt       : báo cáo chi tiết (classification report, confusion matrix)
  - results_summary.md               : bảng tóm tắt để đưa vào báo cáo
  - figures/                         : so sánh model, ROC, confusion matrix, độ tự tin
"""

import gc
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_curve

from .config import CLASS_NAMES, ID2LABEL, Config, short_name
from .dataset import prepare_eval_data
from .metrics import detailed_report, metrics_backend
from .model import PretrainedSentimentModel
from .utils import (Timer, describe_device, ensure_dirs, format_seconds, log_section, save_json,
                    setup_logger)

TABLE_COLUMNS = ["Model", "Loss", "Accuracy", "Precision (macro)", "Recall (macro)", "F1-macro",
                 "F1 positive", "F1 negative", "ROC-AUC"]


# ----------------------------------------------------------------------------
# Vẽ biểu đồ
# ----------------------------------------------------------------------------
def _save(fig, path) -> Path:
    ensure_dirs(Path(path).parent)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return Path(path)


def plot_confusion_matrix(cm, class_names: List[str], save_path, title: str = "") -> Path:
    """2 confusion matrix cạnh nhau: số lượng và tỉ lệ theo nhãn thật (recall)."""
    cm = np.asarray(cm)
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, data, sub, fmt in [(axes[0], cm, "số lượng", "{:,}"),
                               (axes[1], cm_norm, "tỉ lệ theo nhãn thật", "{:.1%}")]:
        im = ax.imshow(data, cmap="Blues")
        ax.set_xticks(range(len(class_names)), class_names)
        ax.set_yticks(range(len(class_names)), class_names)
        ax.set_xlabel("Nhãn dự đoán")
        ax.set_ylabel("Nhãn thật")
        ax.set_title(f"{title} ({sub})" if title else sub)
        threshold = data.max() / 2
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                ax.text(j, i, fmt.format(data[i, j]), ha="center", va="center",
                        color="white" if data[i, j] > threshold else "black", fontsize=12)
        fig.colorbar(im, ax=ax, fraction=0.046)
    return _save(fig, save_path)


def plot_model_comparison(table: pd.DataFrame, save_path) -> Path:
    """Cột accuracy / F1-macro và cột loss của các model."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [2, 1]})
    y = np.arange(len(table))
    h = 0.38
    ax = axes[0]
    b1 = ax.barh(y - h / 2, table["Accuracy"], height=h, label="Accuracy", color="tab:blue")
    b2 = ax.barh(y + h / 2, table["F1-macro"], height=h, label="F1-macro", color="tab:orange")
    ax.bar_label(b1, fmt="%.3f", padding=3, fontsize=9)
    ax.bar_label(b2, fmt="%.3f", padding=3, fontsize=9)
    ax.set_yticks(y, table["Model"])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.set_title("Accuracy và F1-macro (càng cao càng tốt)")
    ax.grid(alpha=0.3, axis="x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)

    ax = axes[1]
    b3 = ax.barh(y, table["Loss"], height=0.55, color="tab:red", alpha=0.8)
    ax.bar_label(b3, fmt="%.3f", padding=3, fontsize=9)
    ax.set_yticks(y, [""] * len(table))
    ax.invert_yaxis()
    ax.set_xlim(0, table["Loss"].max() * 1.3)
    ax.set_title("Loss cross-entropy (càng thấp càng tốt)")
    ax.grid(alpha=0.3, axis="x")
    return _save(fig, save_path)


def plot_roc_curves(curves: List[dict], save_path) -> Path:
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for c in curves:
        fpr, tpr, _ = roc_curve(c["y_true"], c["y_score"])
        ax.plot(fpr, tpr, label=f"{c['name']} (AUC = {c['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Đoán ngẫu nhiên")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC curve (lớp dương = '{ID2LABEL[1]}')")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    return _save(fig, save_path)


def plot_confidence_hist(confidence, correct, save_path, title: str = "") -> Path:
    confidence, correct = np.asarray(confidence), np.asarray(correct).astype(bool)
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0.5, 1.0, 26)
    ax.hist(confidence[correct], bins=bins, alpha=0.7, label="Đoán đúng")
    ax.hist(confidence[~correct], bins=bins, alpha=0.7, label="Đoán sai")
    ax.set_xlabel("Độ tự tin (xác suất của nhãn được chọn)")
    ax.set_ylabel("Số câu")
    ax.set_title(f"Độ tự tin của {title}" if title else "Độ tự tin của model")
    ax.grid(alpha=0.3)
    ax.legend()
    return _save(fig, save_path)


# ----------------------------------------------------------------------------
# Đánh giá
# ----------------------------------------------------------------------------
def evaluate_one(model_name: str, df: pd.DataFrame, cfg: Config, logger) -> dict:
    """Chạy 1 model pretrained trên toàn bộ df, lưu dự đoán + báo cáo, trả về 1 dòng của bảng."""
    name = short_name(model_name)
    log_section(logger, f"MODEL: {name}  ({model_name})")
    with Timer() as t_load:
        model = PretrainedSentimentModel(model_name, max_length=cfg.max_length)
    logger.info(f"Tải xong sau {format_seconds(t_load.elapsed)} | {model.n_parameters:,} tham số | "
                f"nhãn của model: {model.id2label} | thiết bị: {model.device}")

    with Timer() as t_pred:
        probs = model.predict_proba(df["text"].tolist(), batch_size=cfg.batch_size, clean=False)
    binary, neutral = model.to_dataset_proba(probs)
    preds = binary.argmax(axis=1)
    speed = len(df) / max(t_pred.elapsed, 1e-9)
    logger.info(f"Dự đoán {len(df):,} câu sau {format_seconds(t_pred.elapsed)} ({speed:,.0f} câu/giây)")

    report = detailed_report(df["label"].values, preds, binary)
    m = report["metrics"]
    has_neutral = model.label_index["neutral"] is not None
    neutral_rate = float((probs.argmax(axis=1) == model.label_index["neutral"]).mean()) \
        if has_neutral else None
    logger.info("Kết quả: " + " | ".join(f"{k}={v:.4f}" for k, v in m.items()))
    if has_neutral:
        logger.info(f"Model 3 nhãn: {neutral_rate:.1%} câu có nhãn gốc là 'neutral' "
                    f"(được quy về positive/negative theo xác suất lớn hơn)")

    # Lưu dự đoán từng câu
    out = df[["text", "label"]].copy()
    out["true_label"] = out["label"].map(ID2LABEL)
    out["pred_label"] = [ID2LABEL[int(p)] for p in preds]
    out["model_label_raw"] = [model.id2label[int(i)] for i in probs.argmax(axis=1)]
    out["prob_positive"] = binary[:, 0]
    out["prob_negative"] = binary[:, 1]
    if has_neutral:
        out["prob_neutral_raw"] = neutral
    out["confidence"] = binary.max(axis=1)
    out["correct"] = out["pred_label"] == out["true_label"]
    ensure_dirs(cfg.prediction_dir)
    out.to_csv(cfg.prediction_dir / f"{name}.csv", index=False, encoding="utf-8-sig")
    out[~out["correct"]].sort_values("confidence", ascending=False).to_csv(
        cfg.prediction_dir / f"{name}_errors.csv", index=False, encoding="utf-8-sig")

    report.update({"model": model_name, "short": name, "n_parameters": model.n_parameters,
                   "model_id2label": model.id2label, "neutral_rate": neutral_rate,
                   "load_seconds": t_load.elapsed, "predict_seconds": t_pred.elapsed,
                   "sentences_per_second": speed, "device": str(model.device)})
    report_dir = cfg.output_dir / "reports"
    save_json({k: v for k, v in report.items() if k != "classification_report_text"},
              report_dir / f"{name}.json")
    (report_dir / f"{name}.txt").write_text(report["classification_report_text"], encoding="utf-8")
    plot_confusion_matrix(report["confusion_matrix"], CLASS_NAMES,
                          cfg.figure_dir / f"confusion_matrix_{name}.png", title=name)
    plot_confidence_hist(out["confidence"], out["correct"],
                         cfg.figure_dir / f"confidence_{name}.png", title=name)

    row = {"Model": name, "Hub id": model_name, "Số tham số": model.n_parameters,
           "Loss": m["loss"], "Accuracy": m["accuracy"],
           "Precision (macro)": m["precision_macro"], "Recall (macro)": m["recall_macro"],
           "F1-macro": m["f1_macro"], "F1 positive": m["f1_positive"],
           "F1 negative": m["f1_negative"], "ROC-AUC": m.get("roc_auc"),
           "% neutral": neutral_rate, "Câu/giây": speed,
           "_y_true": df["label"].values, "_y_score": binary[:, 1]}

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return row


def table_to_markdown(table: pd.DataFrame, cols: List[str]) -> str:
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in table.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if pd.isna(v) else f"{v:.4f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def evaluate_all(cfg: Optional[Config] = None, logger=None,
                 sample_size: Optional[int] = None) -> pd.DataFrame:
    cfg = cfg or Config()
    logger = logger or setup_logger("evaluate", cfg.log_dir)
    ensure_dirs(cfg.output_dir, cfg.figure_dir, cfg.prediction_dir)

    log_section(logger, "ĐÁNH GIÁ CÁC MODEL PRETRAINED TRÊN DATASET")
    logger.info(f"Thiết bị: {describe_device()} | metric tính bằng: {metrics_backend()}")
    df, stats = prepare_eval_data(cfg, sample_size=sample_size, logger=logger)

    rows = []
    for model_name in cfg.models:
        try:
            rows.append(evaluate_one(model_name, df, cfg, logger))
        except Exception as e:  # noqa: BLE001  - 1 model lỗi (mất mạng...) thì vẫn chạy model khác
            logger.error(f"Không chạy được {model_name}: {type(e).__name__}: {e}")
    if not rows:
        raise RuntimeError("Không model nào chạy được. Kiểm tra kết nối tới Hugging Face Hub.")

    full = pd.DataFrame(rows)
    table = full.drop(columns=["_y_true", "_y_score"])
    table.to_csv(cfg.output_dir / "model_comparison.csv", index=False, encoding="utf-8-sig")
    (cfg.output_dir / "model_comparison.md").write_text(
        "# Bảng loss và accuracy của các model pretrained trên dataset\n\n"
        f"Đánh giá trên {len(df):,} câu ({stats['eval_label_counts']}).\n\n"
        + table_to_markdown(table, TABLE_COLUMNS) + "\n", encoding="utf-8")
    plot_model_comparison(table, cfg.figure_dir / "model_comparison.png")
    plot_roc_curves([{"name": r["Model"], "y_true": r["_y_true"], "y_score": r["_y_score"],
                      "auc": r["ROC-AUC"]} for r in rows], cfg.figure_dir / "roc_curves.png")

    log_section(logger, "BẢNG LOSS VÀ ACCURACY")
    logger.info("\n" + table[TABLE_COLUMNS].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    write_results_summary(cfg, table, stats)
    return table


def write_results_summary(cfg: Config, table: pd.DataFrame, stats: dict) -> Path:
    lines = ["# Kết quả Lab 3A - Exercise 1: Sentiment Analysis with Hugging Face", "",
             f"Đánh giá trên {stats['eval_rows']:,} câu sau khi làm sạch và bỏ trùng "
             f"({stats['eval_label_counts']}). Không có bước train nào: các model đều dùng "
             "nguyên trọng số pretrained tải từ Hugging Face Hub.", "",
             "## Bảng loss và accuracy", "",
             table_to_markdown(table, TABLE_COLUMNS), "",
             "Loss = cross-entropy trung bình của xác suất model gán cho nhãn đúng. "
             "Với model 3 nhãn, phần xác suất 'neutral' được bỏ và chuẩn hóa lại 2 lớp còn lại.", ""]
    extra = table[["Model", "Hub id", "Số tham số", "% neutral", "Câu/giây"]]
    lines += ["## Thông tin model", "",
              "| Model | Hub id | Số tham số | % câu model gán neutral | Câu/giây |",
              "|---|---|---|---|---|"]
    for _, r in extra.iterrows():
        neu = "" if pd.isna(r["% neutral"]) else f"{r['% neutral']:.1%}"
        lines.append(f"| {r['Model']} | `{r['Hub id']}` | {int(r['Số tham số']):,} | {neu} | "
                     f"{r['Câu/giây']:,.0f} |")
    best = table.loc[table["F1-macro"].idxmax()]
    lines += ["", f"Model có F1-macro cao nhất: **{best['Model']}** "
                  f"(accuracy {best['Accuracy']:.4f}, F1-macro {best['F1-macro']:.4f}, "
                  f"loss {best['Loss']:.4f}).", ""]
    path = cfg.output_dir / "results_summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
