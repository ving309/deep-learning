# `src/evaluate.py` – Đánh giá Thực nghiệm & Trực quan hóa

🔗 **Liên kết:** [README](../README.md) | [chapter_3A](chapter_3A_sentiment_analysis.md) | [file_guide](file_guide.md) | [config](config.md) | [dataset](dataset.md) | [model](model.md) | [metrics](metrics.md)

---

## 1. Vai trò trong hệ thống

`evaluate.py` là **tầng điều phối thực nghiệm**: nhận dữ liệu sạch từ `dataset.py`, chạy từng model qua `model.py`, tính chỉ số qua `metrics.py`, và tổng hợp toàn bộ kết quả thành bảng so sánh, biểu đồ và báo cáo. Đây là module "cuối đường ống" của hệ thống.

```
evaluate_all(cfg, logger, sample_size)
│
├── prepare_eval_data()          ← dataset.py: lấy dữ liệu sạch
│
├── [loop] evaluate_one(model_name, df, cfg, logger)   ← mỗi model
│   ├── PretrainedSentimentModel(model_name)           ← model.py
│   ├── model.predict_proba(df["text"])
│   ├── model.to_dataset_proba(probs)
│   ├── detailed_report(y_true, preds, binary)         ← metrics.py
│   ├── Lưu predictions/<model>.csv
│   ├── Lưu predictions/<model>_errors.csv
│   ├── Lưu reports/<model>.json + .txt
│   ├── plot_confusion_matrix(...)
│   └── plot_confidence_hist(...)
│
├── Tổng hợp bảng so sánh → model_comparison.csv/.md
├── plot_model_comparison(table)
├── plot_roc_curves(curves)
└── write_results_summary(cfg, table, stats)
```

---

## 2. Hàm `evaluate_one()` – Đánh giá 1 model

### 2.1 Luồng thuật toán

```
Đầu vào: model_name (Hub ID), df (DataFrame 110,811 câu), cfg, logger

Bước 1: Nạp model (PretrainedSentimentModel)
        → Tải weights từ Hub hoặc cache (~0–4 phút tùy model)

Bước 2: Dự đoán batch
        probs = model.predict_proba(df["text"], batch_size=64)
        → Ma trận (110,811 × n_classes), xác suất theo nhãn gốc model

Bước 3: Chuẩn hóa về 2 lớp dataset
        binary, neutral = model.to_dataset_proba(probs)
        → binary: (110,811 × 2) — cột 0=p(pos), cột 1=p(neg)
        → preds  = binary.argmax(axis=1)

Bước 4: Tính chỉ số
        report = detailed_report(y_true, preds, binary)

Bước 5: Lưu dự đoán từng câu
        predictions/<model>.csv         ← tất cả câu
        predictions/<model>_errors.csv  ← chỉ câu đoán sai, sắp theo confidence giảm dần

Bước 6: Lưu báo cáo chi tiết
        reports/<model>.json + .txt

Bước 7: Vẽ biểu đồ
        figures/confusion_matrix_<model>.png
        figures/confidence_<model>.png

Bước 8: Giải phóng bộ nhớ GPU
        del model; gc.collect(); torch.cuda.empty_cache()

Đầu ra: dict (1 dòng của bảng so sánh)
```

### 2.2 Code đầy đủ

```python
import gc
import torch
from .config import CLASS_NAMES, ID2LABEL, Config, short_name
from .dataset import prepare_eval_data
from .metrics import detailed_report, metrics_backend
from .model import PretrainedSentimentModel
from .utils import Timer, describe_device, ensure_dirs, format_seconds, log_section, save_json

def evaluate_one(model_name: str, df: pd.DataFrame, cfg: Config, logger) -> dict:
    """
    Chạy 1 model pretrained trên toàn bộ df.
    Lưu dự đoán + báo cáo, trả về 1 dòng của bảng so sánh.
    """
    name = short_name(model_name)
    log_section(logger, f"MODEL: {name}  ({model_name})")

    # Bước 1: Nạp model — đo thời gian tải weights
    with Timer() as t_load:
        model = PretrainedSentimentModel(model_name, max_length=cfg.max_length)
    logger.info(f"Tải xong sau {format_seconds(t_load.elapsed)} | "
                f"{model.n_parameters:,} tham số | nhãn: {model.id2label} | thiết bị: {model.device}")

    # Bước 2: Dự đoán batch (đã làm sạch văn bản trước ở prepare_eval_data)
    with Timer() as t_pred:
        probs = model.predict_proba(df["text"].tolist(), batch_size=cfg.batch_size, clean=False)
    binary, neutral = model.to_dataset_proba(probs)
    preds = binary.argmax(axis=1)
    speed = len(df) / max(t_pred.elapsed, 1e-9)  # câu/giây
    logger.info(f"Dự đoán {len(df):,} câu sau {format_seconds(t_pred.elapsed)} ({speed:,.0f} câu/giây)")

    # Bước 3: Tính chỉ số
    report = detailed_report(df["label"].values, preds, binary)
    m = report["metrics"]
    has_neutral = model.label_index["neutral"] is not None
    neutral_rate = float((probs.argmax(axis=1) == model.label_index["neutral"]).mean()) \
        if has_neutral else None
    logger.info("Kết quả: " + " | ".join(f"{k}={v:.4f}" for k, v in m.items()))

    # Bước 4: Tạo DataFrame kết quả chi tiết
    out = df[["text", "label"]].copy()
    out["true_label"]     = out["label"].map(ID2LABEL)        # "positive"/"negative"
    out["pred_label"]     = [ID2LABEL[int(p)] for p in preds] # nhãn dự đoán
    out["model_label_raw"] = [model.id2label[int(i)] for i in probs.argmax(axis=1)] # nhãn gốc model
    out["prob_positive"]  = binary[:, 0]
    out["prob_negative"]  = binary[:, 1]
    if has_neutral:
        out["prob_neutral_raw"] = neutral
    out["confidence"] = binary.max(axis=1)       # max(p_pos, p_neg) sau chuẩn hóa
    out["correct"]    = out["pred_label"] == out["true_label"]

    # Bước 5: Lưu CSV
    ensure_dirs(cfg.prediction_dir)
    out.to_csv(cfg.prediction_dir / f"{name}.csv", index=False, encoding="utf-8-sig")
    # Câu đoán sai sắp theo confidence giảm dần → dễ phân tích lỗi
    out[~out["correct"]].sort_values("confidence", ascending=False).to_csv(
        cfg.prediction_dir / f"{name}_errors.csv", index=False, encoding="utf-8-sig"
    )

    # Bước 6: Lưu báo cáo JSON và TXT
    report.update({
        "model": model_name, "short": name, "n_parameters": model.n_parameters,
        "model_id2label": model.id2label, "neutral_rate": neutral_rate,
        "load_seconds": t_load.elapsed, "predict_seconds": t_pred.elapsed,
        "sentences_per_second": speed, "device": str(model.device)
    })
    report_dir = cfg.output_dir / "reports"
    save_json({k: v for k, v in report.items() if k != "classification_report_text"},
              report_dir / f"{name}.json")
    (report_dir / f"{name}.txt").write_text(report["classification_report_text"], encoding="utf-8")

    # Bước 7: Vẽ biểu đồ
    plot_confusion_matrix(report["confusion_matrix"], CLASS_NAMES,
                          cfg.figure_dir / f"confusion_matrix_{name}.png", title=name)
    plot_confidence_hist(out["confidence"], out["correct"],
                         cfg.figure_dir / f"confidence_{name}.png", title=name)

    # Dòng bảng so sánh — bao gồm cả _y_true/_y_score để vẽ ROC
    row = {
        "Model": name, "Hub id": model_name, "Số tham số": model.n_parameters,
        "Loss": m["loss"], "Accuracy": m["accuracy"],
        "Precision (macro)": m["precision_macro"], "Recall (macro)": m["recall_macro"],
        "F1-macro": m["f1_macro"], "F1 positive": m["f1_positive"],
        "F1 negative": m["f1_negative"], "ROC-AUC": m.get("roc_auc"),
        "% neutral": neutral_rate, "Câu/giây": speed,
        "_y_true": df["label"].values,  # dùng để vẽ ROC, không hiển thị trong bảng
        "_y_score": binary[:, 1]        # p(negative) làm score cho ROC
    }

    # Bước 8: Giải phóng bộ nhớ GPU sau mỗi model
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return row
```

### 2.3 Tại sao phải `gc.collect()` và `empty_cache()`?

**Vấn đề:** Python dùng garbage collector (GC) để giải phóng bộ nhớ, nhưng `del model` chỉ xóa reference — GC có thể chưa chạy ngay. Với GPU VRAM hạn chế (6 GB RTX 4050), nếu model cũ chưa được giải phóng và model mới (SiEBERT ~1.4 GB) cần tải lên, sẽ bị lỗi `CUDA out of memory`.

**Giải pháp:**
```python
del model            # xóa reference Python
gc.collect()         # buộc Python GC chạy ngay → giải phóng RAM
torch.cuda.empty_cache()  # giải phóng PyTorch CUDA memory cache
```

---

## 3. Hàm `evaluate_all()` – Điều phối toàn bộ

### 3.1 Thuật toán chống lỗi (Fault-Tolerant)

```python
rows = []
for model_name in cfg.models:
    try:
        rows.append(evaluate_one(model_name, df, cfg, logger))
    except Exception as e:
        # Nếu 1 model lỗi (mất mạng, OOM, ...) thì vẫn chạy model tiếp theo
        logger.error(f"Không chạy được {model_name}: {type(e).__name__}: {e}")

if not rows:
    raise RuntimeError("Không model nào chạy được. Kiểm tra kết nối tới Hugging Face Hub.")
```

Thiết kế này đảm bảo: nếu 1 trong 3 model bị lỗi (ví dụ SiEBERT hết VRAM), 2 model còn lại vẫn chạy và có kết quả.

### 3.2 Code tổng hợp bảng

```python
TABLE_COLUMNS = ["Model", "Loss", "Accuracy", "Precision (macro)", "Recall (macro)",
                 "F1-macro", "F1 positive", "F1 negative", "ROC-AUC"]

def evaluate_all(cfg=None, logger=None, sample_size=None) -> pd.DataFrame:
    cfg = cfg or Config()
    logger = logger or setup_logger("evaluate", cfg.log_dir)
    ensure_dirs(cfg.output_dir, cfg.figure_dir, cfg.prediction_dir)

    log_section(logger, "ĐÁNH GIÁ CÁC MODEL PRETRAINED TRÊN DATASET")
    logger.info(f"Thiết bị: {describe_device()} | metric tính bằng: {metrics_backend()}")

    # Lấy dữ liệu sạch
    df, stats = prepare_eval_data(cfg, sample_size=sample_size, logger=logger)

    # Chạy từng model
    rows = []
    for model_name in cfg.models:
        try:
            rows.append(evaluate_one(model_name, df, cfg, logger))
        except Exception as e:
            logger.error(f"Không chạy được {model_name}: {type(e).__name__}: {e}")
    if not rows:
        raise RuntimeError("Không model nào chạy được.")

    # Tổng hợp bảng
    full  = pd.DataFrame(rows)
    table = full.drop(columns=["_y_true", "_y_score"])

    # Lưu bảng CSV và Markdown
    table.to_csv(cfg.output_dir / "model_comparison.csv", index=False, encoding="utf-8-sig")
    (cfg.output_dir / "model_comparison.md").write_text(
        "# Bảng loss và accuracy của các model pretrained trên dataset\n\n"
        f"Đánh giá trên {len(df):,} câu ({stats['eval_label_counts']}).\n\n"
        + table_to_markdown(table, TABLE_COLUMNS) + "\n",
        encoding="utf-8"
    )

    # Vẽ biểu đồ so sánh và ROC
    plot_model_comparison(table, cfg.figure_dir / "model_comparison.png")
    plot_roc_curves(
        [{"name": r["Model"], "y_true": r["_y_true"], "y_score": r["_y_score"],
          "auc": r["ROC-AUC"]} for r in rows],
        cfg.figure_dir / "roc_curves.png"
    )

    # In bảng ra log
    log_section(logger, "BẢNG LOSS VÀ ACCURACY")
    logger.info("\n" + table[TABLE_COLUMNS].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    write_results_summary(cfg, table, stats)
    return table
```

---

## 4. Các hàm vẽ biểu đồ

### 4.1 `plot_confusion_matrix()` – Ma trận nhầm lẫn

#### Lý thuyết – Confusion Matrix 2×2

```
Nhãn thật \ Dự đoán → | positive | negative |
positive               |    TP    |    FN    |
negative               |    FP    |    TN    |
```

**Confusion Matrix chuẩn hóa (Normalized):** Chia mỗi hàng cho tổng hàng:
$$CM_{\text{norm}}[i,j] = \frac{CM[i,j]}{\sum_k CM[i,k]}$$

Phần tử [i,i] trên đường chéo chính = Recall của lớp i.

#### Code

```python
import matplotlib.pyplot as plt
import numpy as np

def plot_confusion_matrix(cm, class_names, save_path, title="") -> Path:
    """
    Vẽ 2 confusion matrix cạnh nhau:
    - Trái: số lượng tuyệt đối
    - Phải: tỉ lệ theo nhãn thật (= Recall của từng lớp)
    """
    cm = np.asarray(cm)
    # Chuẩn hóa theo hàng (nhãn thật)
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, data, sub, fmt in [
        (axes[0], cm,      "số lượng",          "{:,}"),
        (axes[1], cm_norm, "tỉ lệ theo nhãn thật", "{:.1%}")
    ]:
        im = ax.imshow(data, cmap="Blues")
        ax.set_xticks(range(len(class_names)), class_names)
        ax.set_yticks(range(len(class_names)), class_names)
        ax.set_xlabel("Nhãn dự đoán")
        ax.set_ylabel("Nhãn thật")
        ax.set_title(f"{title} ({sub})" if title else sub)

        # Màu chữ: trắng nếu ô tối (> 50% max), đen nếu ô sáng
        threshold = data.max() / 2
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                ax.text(j, i, fmt.format(data[i, j]),
                        ha="center", va="center",
                        color="white" if data[i, j] > threshold else "black",
                        fontsize=12)
        fig.colorbar(im, ax=ax, fraction=0.046)

    return _save(fig, save_path)
```

**Đọc kết quả thực tế (Twitter-RoBERTa):**
```
            | pred positive | pred negative |
true positive|   30,736 (83.7%) |  5,999 (16.3%) |
true negative|   21,548 (29.1%) | 52,528 (70.9%) |
```
- Recall positive = 83.7%: model tìm được 83.7% câu positive
- Recall negative = 70.9%: model tìm được 70.9% câu negative
- 21,548 câu negative bị đoán nhầm thành positive (False Positives)

### 4.2 `plot_model_comparison()` – So sánh model

```python
def plot_model_comparison(table: pd.DataFrame, save_path) -> Path:
    """
    Biểu đồ thanh ngang (horizontal bar) so sánh:
    - Trái: Accuracy và F1-macro (càng cao càng tốt)
    - Phải: Loss (càng thấp càng tốt)
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2),
                             gridspec_kw={"width_ratios": [2, 1]})
    y = np.arange(len(table))
    h = 0.38

    # --- Biểu đồ trái: Accuracy và F1-macro ---
    ax = axes[0]
    b1 = ax.barh(y - h/2, table["Accuracy"], height=h, label="Accuracy", color="tab:blue")
    b2 = ax.barh(y + h/2, table["F1-macro"], height=h, label="F1-macro", color="tab:orange")
    ax.bar_label(b1, fmt="%.3f", padding=3, fontsize=9)
    ax.bar_label(b2, fmt="%.3f", padding=3, fontsize=9)
    ax.set_yticks(y, table["Model"])
    ax.invert_yaxis()  # model đầu tiên ở trên
    ax.set_xlim(0, 1.08)
    ax.set_title("Accuracy và F1-macro (càng cao càng tốt)")
    ax.grid(alpha=0.3, axis="x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)

    # --- Biểu đồ phải: Loss ---
    ax = axes[1]
    b3 = ax.barh(y, table["Loss"], height=0.55, color="tab:red", alpha=0.8)
    ax.bar_label(b3, fmt="%.3f", padding=3, fontsize=9)
    ax.set_yticks(y, [""] * len(table))  # không cần tên model (đã có bên trái)
    ax.invert_yaxis()
    ax.set_xlim(0, table["Loss"].max() * 1.3)
    ax.set_title("Loss cross-entropy (càng thấp càng tốt)")
    ax.grid(alpha=0.3, axis="x")

    return _save(fig, save_path)
```

### 4.3 `plot_roc_curves()` – Đường cong ROC

#### Lý thuyết – Vẽ ROC

Với mỗi ngưỡng $\tau \in [0, 1]$:
- Dự đoán positive nếu $p(\text{negative}) \leq \tau$, negative nếu $> \tau$
- Tính (FPR, TPR) → 1 điểm trên đồ thị

Tập hợp tất cả điểm này tạo thành đường cong ROC. Thư viện `sklearn.metrics.roc_curve` tính sẵn tất cả các điểm này từ mảng xác suất liên tục.

```python
from sklearn.metrics import roc_curve

def plot_roc_curves(curves: List[dict], save_path) -> Path:
    """
    Vẽ đường ROC cho tất cả model trên cùng 1 đồ thị.
    curves: list of {"name": str, "y_true": array, "y_score": array, "auc": float}
    """
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for c in curves:
        # roc_curve trả về (fpr_array, tpr_array, thresholds)
        fpr, tpr, _ = roc_curve(c["y_true"], c["y_score"])
        ax.plot(fpr, tpr, label=f"{c['name']} (AUC = {c['auc']:.3f})")

    # Đường diagonal = đoán ngẫu nhiên (AUC = 0.5)
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Đoán ngẫu nhiên")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC curve (lớp dương = '{ID2LABEL[1]}')")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    return _save(fig, save_path)
```

**Lưu ý `y_score = binary[:, 1]`:** Dùng xác suất của lớp `negative` (nhãn 1) làm "điểm số dương" trong ROC — quy ước phổ biến với `sklearn`.

### 4.4 `plot_confidence_hist()` – Phân bố độ tự tin

```python
def plot_confidence_hist(confidence, correct, save_path, title="") -> Path:
    """
    Histogram phân bố độ tự tin (confidence = max xác suất nhãn được chọn),
    tách biệt theo nhóm đoán đúng và đoán sai.

    Giúp phân tích: model có calibrated tốt không?
    - Model tốt: confidence khi đúng >> confidence khi sai
    - Model kém calibration: confidence khi sai vẫn cao
    """
    confidence, correct = np.asarray(confidence), np.asarray(correct).astype(bool)
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0.5, 1.0, 26)  # bins từ 0.5 đến 1.0, bước 0.02
    ax.hist(confidence[correct],  bins=bins, alpha=0.7, label="Đoán đúng")
    ax.hist(confidence[~correct], bins=bins, alpha=0.7, label="Đoán sai")
    ax.set_xlabel("Độ tự tin (xác suất của nhãn được chọn)")
    ax.set_ylabel("Số câu")
    ax.set_title(f"Độ tự tin của {title}" if title else "Độ tự tin của model")
    ax.grid(alpha=0.3)
    ax.legend()
    return _save(fig, save_path)
```

**Đọc biểu đồ:** Nếu histogram "đoán sai" tập trung ở vùng confidence cao (0.8–1.0), model tự tin quá mức khi sai → kém calibration. Nếu "đoán sai" tập trung ở 0.5–0.6, model biết khi nào nó không chắc → calibration tốt hơn.

---

## 5. Hàm `write_results_summary()` – Báo cáo tổng kết

```python
def write_results_summary(cfg: Config, table: pd.DataFrame, stats: dict) -> Path:
    """
    Sinh file outputs/results_summary.md để đưa vào báo cáo.
    Bao gồm: bảng loss/accuracy, thông tin model, và model tốt nhất (theo F1-macro).
    """
    lines = [
        "# Kết quả Lab 3A - Exercise 1: Sentiment Analysis with Hugging Face", "",
        f"Đánh giá trên {stats['eval_rows']:,} câu sau khi làm sạch và bỏ trùng "
        f"({stats['eval_label_counts']}). Không có bước train nào: các model đều dùng "
        "nguyên trọng số pretrained tải từ Hugging Face Hub.", "",
        "## Bảng loss và accuracy", "",
        table_to_markdown(table, TABLE_COLUMNS), "",
        "Loss = cross-entropy trung bình của xác suất model gán cho nhãn đúng. "
        "Với model 3 nhãn, phần xác suất 'neutral' được bỏ và chuẩn hóa lại 2 lớp còn lại.", ""
    ]
    # Thêm bảng thông tin model
    extra = table[["Model", "Hub id", "Số tham số", "% neutral", "Câu/giây"]]
    lines += ["## Thông tin model", "",
              "| Model | Hub id | Số tham số | % câu model gán neutral | Câu/giây |",
              "|---|---|---|---|---|"]
    for _, r in extra.iterrows():
        neu = "" if pd.isna(r["% neutral"]) else f"{r['% neutral']:.1%}"
        lines.append(f"| {r['Model']} | `{r['Hub id']}` | {int(r['Số tham số']):,} "
                     f"| {neu} | {r['Câu/giây']:,.0f} |")

    # Model tốt nhất theo F1-macro
    best = table.loc[table["F1-macro"].idxmax()]
    lines += ["", f"Model có F1-macro cao nhất: **{best['Model']}** "
                  f"(accuracy {best['Accuracy']:.4f}, F1-macro {best['F1-macro']:.4f}, "
                  f"loss {best['Loss']:.4f}).", ""]

    path = cfg.output_dir / "results_summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
```

---

## 6. Hàm `table_to_markdown()` – Chuyển DataFrame sang Markdown

```python
def table_to_markdown(table: pd.DataFrame, cols: List[str]) -> str:
    """
    Chuyển DataFrame sang bảng Markdown chuẩn GitHub.
    Float format: 4 chữ số thập phân.
    """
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
```

---

## 7. Thống kê thời gian thực nghiệm

Chạy ngày 21/11/2026 trên GPU RTX 4050 Laptop (6 GB), 110,811 câu:

| Model | Tải model | Dự đoán | Tổng | Tốc độ |
|---|---|---|---|---|
| DistilBERT-SST2 | 3s | 2m 29s | ~2m 32s | 740 câu/giây |
| Twitter-RoBERTa | 1m 52s | 3m 24s | ~5m 16s | 543 câu/giây |
| SiEBERT | 4m 11s | 7m 09s | ~11m 20s | 258 câu/giây |
| **Tổng** | — | — | **~22m 32s** | — |

---

## 8. Các file đầu ra được sinh

| File | Mô tả |
|---|---|
| `outputs/model_comparison.csv` | Bảng so sánh tất cả model, dạng CSV |
| `outputs/model_comparison.md` | Bảng so sánh dạng Markdown |
| `outputs/results_summary.md` | Tóm tắt kết quả để đưa vào báo cáo |
| `outputs/predictions/<model>.csv` | Dự đoán từng câu của từng model (~15 MB/model) |
| `outputs/predictions/<model>_errors.csv` | Các câu đoán sai, sắp theo confidence giảm dần |
| `outputs/reports/<model>.json` | Báo cáo chi tiết dạng JSON (metrics + confusion matrix) |
| `outputs/reports/<model>.txt` | Classification report dạng văn bản in đẹp |
| `outputs/figures/model_comparison.png` | Biểu đồ thanh so sánh Accuracy/F1/Loss |
| `outputs/figures/roc_curves.png` | Đường cong ROC 3 model trên cùng đồ thị |
| `outputs/figures/confusion_matrix_<model>.png` | Ma trận nhầm lẫn (số lượng + tỉ lệ) |
| `outputs/figures/confidence_<model>.png` | Phân bố độ tự tin (đúng vs sai) |

---

## 9. Tóm tắt hàm

| Hàm | Đầu vào | Đầu ra | Mô tả |
|---|---|---|---|
| `evaluate_one(model_name, df, cfg, logger)` | `str, DataFrame, Config, Logger` | `dict` | Chạy 1 model, lưu kết quả, trả về 1 dòng bảng |
| `evaluate_all(cfg, logger, sample_size)` | `Config, Logger, int?` | `pd.DataFrame` | Điều phối toàn bộ: lấy data → chạy model → tổng hợp bảng |
| `write_results_summary(cfg, table, stats)` | `Config, DataFrame, dict` | `Path` | Sinh `results_summary.md` |
| `table_to_markdown(table, cols)` | `DataFrame, List[str]` | `str` | Chuyển DataFrame → Markdown table |
| `plot_confusion_matrix(cm, class_names, path, title)` | `...` | `Path` | Vẽ 2 confusion matrix (số lượng + tỉ lệ) |
| `plot_model_comparison(table, path)` | `DataFrame, Path` | `Path` | Biểu đồ thanh so sánh 3 model |
| `plot_roc_curves(curves, path)` | `List[dict], Path` | `Path` | Đường cong ROC 3 model |
| `plot_confidence_hist(confidence, correct, path, title)` | `...` | `Path` | Histogram phân bố confidence |
