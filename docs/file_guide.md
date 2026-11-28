# Hướng dẫn Tra cứu Kỹ thuật Từng File (Codebase Guide)

🔗 **Liên kết:** [README](../README.md) | [chapter_3A](chapter_3A_sentiment_analysis.md) | [data](data.md) | [model](model.md) | [evaluation](evaluation.md) | [demo](demo.md)

---

## Mục lục
1. [main.py – Điểm điều khiển trung tâm](#1-mainpy)
2. [src/config.py – Cấu hình tập trung](#2-srcconfigpy)
3. [src/dataset.py – Nạp và tiền xử lý dữ liệu](#3-srcdatasetpy)
4. [src/model.py – Wrapper mô hình và suy luận](#4-srcmodelpy)
5. [src/metrics.py – Đo lường và hàm tổn thất](#5-srcmetricspy)
6. [src/evaluate.py – Đánh giá thực nghiệm và vẽ biểu đồ](#6-srcevaluatepy)
7. [src/utils.py – Tiện ích hạ tầng dùng chung](#7-srcutilspy)
8. [src/__init__.py – Giao diện Public API](#8-srcinitpy)
9. [Chi tiết các Notebook nghiên cứu](#9-chi-tiết-các-notebook-nghiên-cứu)
10. [Tra cứu tham số giao diện dòng lệnh (CLI Parameters)](#10-tra-cứu-tham-số-giao-diện-dòng-lệnh-cli-parameters)

---

## 1. `main.py`

### 1.1 Vai trò & Nguyên lý hoạt động
Tệp `main.py` nằm ở gốc dự án, đóng vai trò là **Entry Point** duy nhất của hệ thống. Nó chịu trách nhiệm giải tích các tham số từ dòng lệnh (CLI parsing), khởi tạo cấu hình `Config`, điều phối luồng làm việc giữa các chế độ:
- Chế độ `demo`: Chạy tuần tự 4 bước chuẩn của Exercise 1 (Practice 3).
- Chế độ `evaluate`: Kích hoạt pipeline đánh giá đa mô hình trên tập dữ liệu.
- Chế độ `predict`: Suy luận nhanh cho danh sách câu người dùng truyền vào.
- Chế độ `all`: Kết hợp chạy demo rồi chạy đánh giá toàn diện.

### 1.2 Bảng thành phần – Chức năng chi tiết

| Tên hàm / Thành phần | Chữ ký (Signature) | Chức năng kỹ thuật chi tiết |
|---|---|---|
| `parse_args()` | `() -> argparse.Namespace` | Định nghĩa parser, thiết lập cờ: `--mode`, `--text`, `--models`, `--model`, `--sample_size`, `--full`, `--batch_size`. |
| `run_exercise1_demo()` | `(cfg, logger, model_name, sentence) -> dict` | Thực hiện đúng 4 bước Exercise 1: in phiên bản thư viện, nạp mô hình pretrained, phân tích token hóa bảng Pandas, tính xác suất softmax và xuất kết quả ra `exercise1_demo.md` và `.json`. |
| `run_predict()` | `(cfg, logger, model_name, texts) -> None` | Khởi tạo `PretrainedSentimentModel`, thực hiện batch inference trên danh sách văn bản và định dạng đầu ra console chuẩn hóa. |
| `main()` | `() -> None` | Hàm khởi động: ghi log banner, đo tổng thời gian bằng `Timer`, định tuyến chế độ thực thi, tự động phát hiện GPU/CPU để cảnh báo lấy mẫu nếu cần. |

### 1.3 Tương tác I/O
- **Tập tin đọc:** Tham số CLI từ người dùng, cấu hình mặc định từ `src/config.py`.
- **Tập tin ghi:** `outputs/exercise1_demo.json`, `outputs/exercise1_demo.md`, `outputs/logs/main_<timestamp>.log`.

---

## 2. `src/config.py`

### 2.1 Vai trò kiến trúc
Đảm nhận vai trò **Single Source of Truth (Nguồn sự thật duy nhất)** cho toàn bộ dự án. Mọi đường dẫn hệ thống, danh sách mô hình, siêu tham số inference, và ánh xạ nhãn được tập trung tại đây nhằm triệt tiêu hiện tượng hardcode trong mã nguồn.

### 2.2 Bảng hằng số và Thực thể cấu hình

| Định danh | Kiểu / Giá trị | Ý nghĩa kỹ thuật |
|---|---|---|
| `PROJECT_ROOT` | `Path` | Đường dẫn tuyệt đối thư mục gốc `sentiment_analysis_project`. |
| `DATA_PATH` | `Path` | Đường dẫn `data/sentiment_research_dataset.csv`. |
| `OUTPUT_DIR` | `Path` | Thư mục cha `outputs/` chứa mọi kết quả. |
| `FIGURE_DIR` | `Path` | Thư mục `outputs/figures/` lưu đồ thị PNG (dpi=150). |
| `PREDICTION_DIR` | `Path` | Thư mục `outputs/predictions/` lưu CSV dự đoán và file errors. |
| `LOG_DIR` | `Path` | Thư mục `outputs/logs/` lưu nhật ký chạy chi tiết. |
| `TEXT_COL` | `"Text"` | Tên cột văn bản thô trong file CSV Kaggle. |
| `LABEL_COL` | `"label"` | Tên cột nhãn phân loại thô trong file CSV Kaggle. |
| `ID2LABEL` | `{0: "positive", 1: "negative"}` | Ánh xạ nhãn chuẩn hóa của dataset (đã kiểm chứng qua EDA). |
| `LABEL2ID` | `{"positive": 0, "negative": 1}` | Ánh xạ ngược từ tên nhãn sang số định danh. |
| `CLASS_NAMES` | `["positive", "negative"]` | Danh sách tên nhãn phân loại theo thứ tự ID. |
| `DEFAULT_MODEL` | Chuỗi định danh Hub | `"distilbert/distilbert-base-uncased-finetuned-sst-2-english"`. |
| `PRETRAINED_MODELS` | `List[Dict]` | Danh sách 3 mô hình so sánh (`DistilBERT-SST2`, `Twitter-RoBERTa`, `SiEBERT`) kèm mô tả kiến trúc. |
| `SAMPLE_SENTENCE` | `str` | Câu kiểm thử mặc định: *"I love this new phone, but the battery life is a bit disappointing."* |
| `Config` | `@dataclass` | Chứa tham số thực thi: `batch_size=64`, `max_length=128`, `seed=42`, `cpu_sample_size=20000`, cùng hàm `to_dict()`. |
| `short_name()` | `(model_name: str) -> str` | Chuyển đổi tên định danh Hugging Face Hub thành tên ngắn gọn để đặt tên tệp và hiển thị đồ thị. |

---

## 3. `src/dataset.py`

### 3.1 Vai trò & Luồng xử lý dữ liệu
Phụ trách tầng **Data Ingestion & Preprocessing**. Nạp dữ liệu qua định dạng Apache Arrow của Hugging Face `datasets`, chuyển sang Pandas để giải quyết 3 căn bệnh của tập dữ liệu: bản sao nhân tạo (duplicate rows), mâu thuẫn nhãn (conflicting labels) và nhiễu cú pháp tweet.

### 3.2 Bảng hàm và Chức năng chi tiết

| Hàm | Đầu vào | Đầu ra | Chi tiết thuật toán & Nhiệm vụ |
|---|---|---|---|
| `clean_text()` | `text: Any` | `str` | Giải mã HTML (`html.unescape`), thay thế URL bằng `http` qua regex `URL_RE`, thay thế `@mention` bằng `@user` qua regex `MENTION_RE`, chuẩn hóa khoảng trắng thừa. |
| `load_raw_dataset()` | `path: PathLike` | `datasets.Dataset` | Kiểm tra tồn tại qua `check_file_exists`, gọi `datasets.load_dataset("csv", ...)` nạp tối ưu bộ nhớ. |
| `load_raw_data()` | `path: PathLike` | `pd.DataFrame` | Chuyển `datasets.Dataset` sang DataFrame, kiểm tra sự tồn tại của 2 cột bắt buộc `Text` và `label`. |
| `preprocess_dataframe()` | `df: pd.DataFrame` | `Tuple[pd.DataFrame, Dict]` | Quy trình lọc 6 bước: `dropna` $\rightarrow$ lọc nhãn $\in \{0, 1\}$ $\rightarrow$ `clean_text` $\rightarrow$ loại bỏ chuỗi rỗng $\rightarrow$ loại bỏ các câu có nhãn mâu thuẫn (`nunique > 1`) $\rightarrow$ loại bỏ bản sao văn bản hoàn toàn (`drop_duplicates`). Trả về dữ liệu sạch và từ điển thống kê. |
| `sample_stratified()` | `df: pd.DataFrame, n: int, seed: int` | `pd.DataFrame` | Sử dụng `sklearn.model_selection.train_test_split` có cờ `stratify=df["label"]` để lấy mẫu ngẫu nhiên nhưng bảo toàn nguyên vẹn tỉ lệ phân bố giữa hai lớp. |
| `prepare_eval_data()` | `cfg, sample_size, logger, save` | `Tuple[pd.DataFrame, Dict]` | Điều phối toàn bộ quy trình: đọc CSV thô $\rightarrow$ tiền xử lý $\rightarrow$ lấy mẫu phân tầng $\rightarrow$ lưu đĩa `eval_data.csv` và `data_stats.json`. |
| `to_hf_dataset()` | `df: pd.DataFrame` | `datasets.Dataset` | Chuyển đổi ngược từ DataFrame sang `datasets.Dataset` và cast cột label thành `datasets.ClassLabel` nhằm tương thích sâu với hệ sinh thái Hugging Face. |

---

## 4. `src/model.py`

### 4.1 Vai trò & Nguyên lý suy luận
Tầng **Model Abstraction Layer**. Đóng gói toàn bộ logic tương tác với các mô hình ngôn ngữ lớn từ Hugging Face Hub: từ việc sử dụng giao diện cấp cao `transformers.pipeline` cho suy luận đơn câu, đến lớp tùy biến `PretrainedSentimentModel` tối ưu hóa tính toán ma trận phân tán theo batch, hỗ trợ mixed precision FP16 và tự động tái ánh xạ không gian nhãn.

### 4.2 Chi tiết Lớp và Hàm

| Thành phần | Tham số | Mô tả kỹ thuật |
|---|---|---|
| `load_pipeline()` | `model_name: str` | Khởi tạo `pipeline("sentiment-analysis")`. Tự động gán `device=0` nếu phát hiện GPU CUDA, ngược lại `device=-1` (CPU). |
| `tokenize_sentence()` | `tokenizer, sentence: str` | Sử dụng tokenizer mã hóa câu, trích xuất danh sách tokens chữ (`convert_ids_to_tokens`), chuỗi định danh số `input_ids` và mặt nạ chú ý `attention_mask`. Trả về `pd.DataFrame`. |
| `map_model_labels()` | `id2label: Dict[int, str]` | Thuật toán phân tích tên nhãn trong cấu hình mô hình (`model.config.id2label`). Tìm kiếm tiền tố `"pos"`, `"neg"`, `"neu"` bất kể chữ hoa thường để xác định chính xác cột xác suất tương ứng. |
| `PretrainedSentimentModel` | `__init__(model_name, device, max_length)` | Nạp `AutoTokenizer` và `AutoModelForSequenceClassification`. Đưa mô hình vào thiết bị (`cuda`/`mps`/`cpu`) và chuyển sang chế độ `eval()`. Tự động xây dựng từ điển ánh xạ nhãn qua `map_model_labels()`. |
| `predict_proba()` | `texts, batch_size=64, clean=True` | **Tối ưu hóa suy luận:** Sắp xếp danh sách câu theo độ dài giảm dần (`argsort`) để các câu trong cùng một mini-batch có độ dài tương đồng nhất, giảm thiểu lượng padding token dư thừa. Kích hoạt bộ gia tốc `torch.autocast("cuda", dtype=torch.float16)` khi chạy trên GPU. Chạy qua softmax và trả về mảng xác suất đúng thứ tự ban đầu. |
| `to_dataset_proba()` | `probs: np.ndarray` | **Tái chuẩn hóa xác suất:** Tách xác suất lớp positive và negative của mô hình. Nếu mô hình có nhãn neutral (như Twitter-RoBERTa), loại bỏ neutral và tái chuẩn hóa: $P_{pos} / (P_{pos} + P_{neg})$. Trả về mảng nhị phân chuẩn và mảng neutral riêng biệt. |
| `predict()` | `texts, batch_size=64` | Trả về danh sách từ điển trực quan cho từng câu: văn bản gốc, nhãn thô của model, nhãn ánh xạ về dataset, độ tự tin (confidence), xác suất positive, xác suất negative, và xác suất neutral gốc (nếu có). |

---

## 5. `src/metrics.py`

### 5.1 Vai trò & Triết lý tính toán
Tầng **Evaluation Engine**. Đảm nhận vai trò tính toán các đại lượng toán học đánh giá hiệu năng mô hình. Thiết kế hỗ trợ cơ chế kép: ưu tiên sử dụng thư viện `evaluate` của Hugging Face Hub (chuẩn benchmark hiện đại), tự động chuyển đổi sang `scikit-learn` khi mất kết nối mạng mà vẫn đảm bảo tính nhất quán tuyệt đối về mặt số học.

### 5.2 Bảng hàm đo lường toán học

| Tên hàm | Công thức / Thuật toán | Ý nghĩa & Ứng dụng |
|---|---|---|
| `softmax()` | $\sigma(\mathbf{z})_i = \frac{e^{z_i - \max(\mathbf{z})}}{\sum_j e^{z_j - \max(\mathbf{z})}}$ | Chuyển đổi vector logits thành phân phối xác suất. Áp dụng kỹ thuật trừ max để đảm bảo tính ổn định số học tuyệt đối. |
| `load_hf_metrics()` | `evaluate.load(name)` có `@lru_cache` | Nạp và lưu đệm 4 chỉ số: accuracy, precision, recall, f1 từ thư viện Hugging Face. Bắt ngoại lệ và cảnh báo chuyển sang scikit-learn nếu offline. |
| `metrics_backend()` | Kiểm tra bộ nạp | Trả về chuỗi `"evaluate"` hoặc `"scikit-learn"`. |
| `compute_classification_metrics()` | Macro Precision, Recall, F1, Weighted F1, F1 per-class | Tính toán các độ đo phân loại tổng hợp và riêng lẻ cho từng lớp (`f1_positive`, `f1_negative`). Xử lý `zero_division=0` tránh crash khi mẫu bằng 0. |
| `cross_entropy_loss()` | $-\frac{1}{N}\sum_{i=1}^N \log(p_{i, y_i})$ | Tính toán mất mát cross-entropy trên xác suất của nhãn đúng. Sử dụng `np.clip(p, 1e-12, 1.0)` nhằm triệt tiêu lỗi chia cho 0 hoặc logarit của 0. |
| `detailed_report()` | Tổng hợp đa chiều | Kết hợp tính Loss, Metrics, ma trận nhầm lẫn (Confusion Matrix), báo cáo dạng văn bản `classification_report`, và diện tích dưới đường cong ROC (`roc_auc_score`). |

---

## 6. `src/evaluate.py`

### 6.1 Vai trò & Luồng đánh giá đa mô hình
Tầng **Experiment Orchestrator & Visualization**. Quản lý vòng lặp đánh giá trên toàn bộ tập dữ liệu kiểm thử, đo đạc thời gian nạp mô hình, thời gian suy luận, số lượng câu xử lý trên mỗi giây, xuất dự đoán chi tiết, lọc danh sách lỗi, vẽ đồ thị phân tích chất lượng cao (dpi=150) và tổng hợp kết quả thành các báo cáo Markdown chuẩn mực.

### 6.2 Bảng hàm điều phối và trực quan hóa

| Hàm | Tham số chính | Nhiệm vụ kỹ thuật |
|---|---|---|
| `_save()` | `fig, path` | Gọi `tight_layout()`, lưu hình với độ phân giải cao `dpi=150`, đóng đối tượng đồ họa bằng `plt.close()` giải phóng RAM. |
| `plot_confusion_matrix()` | `cm, class_names, save_path, title` | Vẽ 2 ma trận cạnh nhau: ma trận số lượng tuyệt đối (định dạng `,`) và ma trận tỉ lệ phần trăm chuẩn hóa theo nhãn thật (recall, định dạng `.1%`). Tự động đổi màu chữ đen/trắng theo ngưỡng sáng. |
| `plot_model_comparison()` | `table, save_path` | Đồ thị cột ngang 2 khung: Khung trái hiển thị Accuracy và F1-macro (càng cao càng tốt), khung phải hiển thị Cross-Entropy Loss (càng thấp càng tốt). |
| `plot_roc_curves()` | `curves, save_path` | Vẽ đường cong ROC cho toàn bộ mô hình so sánh trên cùng một hệ trục tọa độ, kèm giá trị AUC trong chú giải và đường tham chiếu ngẫu nhiên đường chéo. |
| `plot_confidence_hist()` | `confidence, correct, save_path, title` | Vẽ biểu đồ phân bố tần suất (Histogram) độ tự tin: tách biệt giữa nhóm dự đoán đúng và nhóm dự đoán sai để phân tích độ tin cậy của mô hình. |
| `evaluate_one()` | `model_name, df, cfg, logger` | Quy trình đánh giá đơn mô hình: đo tốc độ, tính metrics, xuất file CSV dự đoán đầy đủ, xuất file `_errors.csv` lọc các câu đoán sai sắp xếp theo độ tự tin giảm dần, xuất báo cáo JSON/TXT và vẽ biểu đồ riêng của mô hình. Thu dọn bộ nhớ qua `gc.collect()` và `torch.cuda.empty_cache()`. |
| `evaluate_all()` | `cfg, logger, sample_size` | Vòng lặp duyệt qua tất cả mô hình trong cấu hình, xử lý ngoại lệ độc lập (mô hình này lỗi không làm gián đoạn mô hình khác), lưu bảng tổng hợp `model_comparison.csv` và `model_comparison.md`, kích hoạt vẽ đồ thị so sánh và gọi `write_results_summary()`. |
| `write_results_summary()` | `cfg, table, stats` | Định dạng và xuất tệp `outputs/results_summary.md` chứa tóm tắt xúc tích về dữ liệu, bảng kết quả, thông tin tham số và định danh mô hình tối ưu nhất. |

---

## 7. `src/utils.py`

### 7.1 Vai trò
Tầng **Infrastructure & Shared Utilities**. Cung cấp các công cụ nền tảng hỗ trợ: kiểm tra tính toàn vẹn của tệp tin, quản lý thư mục, cấu hình hệ thống ghi log đa kênh, cố định hạt giống ngẫu nhiên (seed), phát hiện phần cứng tăng tốc và quản lý thời gian thực thi.

### 7.2 Bảng tra cứu hàm tiện ích

| Hàm / Lớp | Chức năng chi tiết |
|---|---|
| `check_file_exists()` | Kiểm tra sự tồn tại của tệp. Ném ra ngoại lệ `FileNotFoundError` kèm thông điệp hướng dẫn khắc phục cụ thể nếu tệp bị thiếu. |
| `ensure_dirs()` | Nhận danh sách các đường dẫn, tự động tạo cấu trúc thư mục lồng nhau (`parents=True, exist_ok=True`). |
| `save_json()` / `load_json()` | Đọc/ghi JSON định dạng chuẩn UTF-8 (`ensure_ascii=False`, thụt lề 2 spaces). Tự động tuần tự hóa các kiểu dữ liệu phức tạp của Numpy (`np.integer`, `np.floating`, `np.ndarray`) và đối tượng `Path`. |
| `setup_logger()` | Thiết lập logger ghi song song ra Console (`sys.stdout`) và tệp nhật ký `outputs/logs/<name>_<timestamp>.log`. Ngăn chặn hiện tượng ghi lặp dòng bằng cờ `propagate=False`. |
| `log_section()` | Ghi dòng phân cách thẩm mỹ độ dài 70 ký tự `=` để phân đoạn các giai đoạn thực thi trong log. |
| `set_seed()` | Cố định hạt giống ngẫu nhiên cho `random`, `numpy`, `torch.manual_seed`, `torch.cuda.manual_seed_all` và biến môi trường `PYTHONHASHSEED`, đảm bảo khả năng tái lập kết quả thực nghiệm. |
| `get_device()` | Tự động phát hiện và trả về đối tượng `torch.device`: ưu tiên `cuda` (NVIDIA GPU), tiếp theo là `mps` (Apple Silicon GPU), và cuối cùng là `cpu`. |
| `describe_device()` | Trả về chuỗi mô tả chi tiết phần cứng (ví dụ: *"GPU NVIDIA GeForce RTX 4050 Laptop (6.0 GB)"* hoặc số luồng CPU hiện hành). |
| `format_seconds()` | Chuyển đổi giây sang định dạng trực quan: `2m 05s` hoặc `1h 03m 45s`. |
| `Timer` | Lớp quản lý ngữ cảnh (`Context Manager`) dùng với cú pháp `with Timer() as t: ...` để đo đạc chính xác thời gian thực thi của từng khối lệnh. |
| `chunked()` | Hàm sinh (`Generator`) phân tách một mảng danh sách thành các lô con (mini-batches) có kích thước cố định. |

---

## 8. `src/__init__.py`

Tệp đóng gói package, phơi bày (expose) các giao diện lập trình cấp cao ra ngoài để mã nguồn tại `main.py` và các Jupyter Notebook có thể import trực tiếp ngắn gọn:

```python
from .config import Config, DEFAULT_MODEL, ID2LABEL, LABEL2ID, CLASS_NAMES
from .dataset import clean_text, prepare_eval_data
from .model import load_pipeline, tokenize_sentence, PretrainedSentimentModel
from .metrics import detailed_report, metrics_backend
from .evaluate import evaluate_all
from .utils import Timer, ensure_dirs, format_seconds, setup_logger
```

---

## 9. Chi tiết các Notebook nghiên cứu

### 9.1 `notebooks/01_eda_walkthrough.ipynb` – Khám phá Dữ liệu Chuyên sâu
- **Cell 1-3:** Khởi tạo môi trường, nạp cấu hình `src.config` và đọc dữ liệu qua `load_raw_data()`.
- **Cell 4-6:** Phân tích phân phối cột `label`. Khám phá nghịch lý tỉ lệ 50/50 ban đầu.
- **Cell 7-9:** Khảo sát tương quan từ vựng: trích xuất các từ xuất hiện nhiều nhất theo từng nhãn. Phát hiện từ khóa cảm xúc đặc trưng (ví dụ: "sad" xuất hiện 97,5% ở label 1 $\rightarrow$ chứng minh label 0 là positive, label 1 là negative).
- **Cell 10-12:** Khám phá độ dài văn bản (ký tự và số lượng từ). Vẽ biểu đồ phân bố và lưu vào `outputs/figures/eda_text_length.png`.
- **Cell 13-16:** Phân tích trùng lặp văn bản. Phát hiện 38.374 dòng bị trùng hoàn toàn và 715 dòng mâu thuẫn nhãn. Kết luận sự cần thiết của bước lọc dữ liệu.

### 9.2 `notebooks/02_preprocessing_check.ipynb` – Kiểm tra Tiền xử lý & Tokenizer
- **Cell 1-3:** Thử nghiệm hàm `clean_text()` trên các mẫu tweet dị thường chứa nhiều `@mention`, liên kết web và ký tự thực thể HTML.
- **Cell 4-6:** Nạp đồng thời Tokenizer của cả 3 mô hình (`DistilBERT`, `Twitter-RoBERTa`, `SiEBERT`).
- **Cell 7-9:** Tokenize toàn bộ câu sau làm sạch để vẽ biểu đồ phân phối độ dài chuỗi token (`outputs/figures/token_length_distribution.png`). Khẳng định ngưỡng cắt `max_length=128` bao phủ $\ge 99\%$ dữ liệu, không làm mất mát ngữ nghĩa.
- **Cell 10-12:** Thực thi thử nghiệm `prepare_eval_data()` và kiểm tra tính toàn vẹn của tệp cấu trúc `data_stats.json`.

### 9.3 `notebooks/03_inference_demo.ipynb` – Thực nghiệm Exercise 1 & Phân tích Lỗi
- **Cell 1-2:** Thực thi 4 bước chuẩn mực của Exercise 1 trên câu mẫu với DistilBERT. Trực quan hóa bảng token, input IDs và điểm số xác suất.
- **Cell 3-5:** Kích hoạt quy trình so sánh đánh giá 3 mô hình. Hiển thị bảng kết quả tổng hợp.
- **Cell 6-8:** Khảo sát ma trận nhầm lẫn (Confusion Matrix) và phân tích đường cong ROC.
- **Cell 9-12:** **Error Analysis chuyên sâu:** Tải các tệp `_errors.csv`, lọc ra các câu mô hình dự đoán sai có độ tự tin cao nhất. Phân tích nguyên nhân ngữ nghĩa (mỉa mai, phủ định kép, nhiễu nhãn gốc).

---

## 10. Tra cứu tham số giao diện dòng lệnh (CLI Parameters)

Mọi thao tác vận hành hệ thống được thực hiện qua lệnh:
```bash
python main.py [TÙY CHỌN]
```

| Tham số | Kiểu dữ liệu | Giá trị mặc định | Mô tả chi tiết chức năng |
|---|---|---|---|
| `--mode` | Chuỗi (`choice`) | `all` | Lựa chọn chế độ thực thi: <br>• `all`: Chạy demo Exercise 1 rồi chạy đánh giá toàn bộ dataset.<br>• `demo`: Chỉ chạy 4 bước Exercise 1 với câu văn bản.<br>• `evaluate`: Chỉ chạy quy trình đánh giá các mô hình trên dataset.<br>• `predict`: Dự đoán cảm xúc trực tiếp cho danh sách câu người dùng nhập. |
| `--text` | Danh sách chuỗi (`nargs='+'`) | `None` *(dùng câu mẫu trong config)* | Danh sách các câu văn bản đầu vào. Khi ở chế độ `demo`, hệ thống dùng câu đầu tiên. Khi ở chế độ `predict`, hệ thống dự đoán tuần tự cho toàn bộ các câu. |
| `--model` | Chuỗi | `DEFAULT_MODEL` | Tên hoặc đường dẫn định danh mô hình trên Hugging Face Hub dùng cho chế độ `demo` hoặc `predict`. |
| `--models` | Danh sách chuỗi (`nargs='+'`) | Danh sách 3 mô hình trong config | Ghi đè danh sách mô hình cần đưa vào đánh giá ở chế độ `evaluate`. Cho phép thử nghiệm mô hình mới từ cộng đồng. |
| `--sample_size` | Số nguyên | `None` | Giới hạn số lượng câu lấy mẫu phân tầng để đánh giá thử nghiệm nhanh (ví dụ: `--sample_size 5000`). |
| `--full` | Cờ (`action='store_true'`) | `False` | Buộc hệ thống đánh giá trên toàn bộ 110.811 câu ngay cả khi chạy trên CPU (bỏ qua cơ chế tự động giới hạn 20.000 câu để chống treo máy). |
| `--batch_size` | Số nguyên | `64` | Kích thước mini-batch khi đưa qua mạng Transformer. Có thể hạ xuống `16` hoặc `32` nếu gặp sự cố tràn bộ nhớ GPU CUDA (OOM). |

---

➡️ **Đọc tiếp:** [data.md](data.md)
