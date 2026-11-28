# Hướng dẫn Chạy Suy luận & Tái lập Thực nghiệm (Demo & Inference Guide)

🔗 **Liên kết:** [README](../README.md) | [chapter_3A](chapter_3A_sentiment_analysis.md) | [file_guide](file_guide.md) | [data](data.md) | [model](model.md) | [evaluation](evaluation.md)

---

## 1. Sơ đồ Kiến trúc Luồng Suy luận Hệ thống

Quy trình suy luận của hệ thống được thiết kế theo mô hình phân tầng chặt chẽ, tối ưu hóa từ đầu vào văn bản của người dùng đến các định dạng kết xuất chuyên nghiệp:

```mermaid
sequenceDiagram
    autonumber
    actor User as Người dùng / CLI / Notebook
    participant Pipeline as src/model.py (load_pipeline)
    participant ModelWrapper as PretrainedSentimentModel
    participant HFHub as Hugging Face Hub (Cache)
    participant Metrics as src/metrics.py
    participant Outputs as Thư mục outputs/

    User->>ModelWrapper: Truyền văn bản (đơn câu hoặc danh sách câu)
    alt Lần đầu chạy
        ModelWrapper->>HFHub: Tải AutoTokenizer & Weights về ~/.cache
    else Đã có cache
        ModelWrapper->>HFHub: Nạp trực tiếp từ Local Disk
    end
    ModelWrapper->>ModelWrapper: clean_text() -> Sắp xếp theo độ dài
    ModelWrapper->>ModelWrapper: Tokenizer -> Tensor GPU -> Mixed Precision FP16
    ModelWrapper->>ModelWrapper: Softmax -> to_dataset_proba() tái chuẩn hóa
    alt Chế độ Demo
        ModelWrapper->>Outputs: Ghi exercise1_demo.md & exercise1_demo.json
    else Chế độ Predict
        ModelWrapper-->>User: In bảng dự đoán trực tiếp ra Console
    else Chế độ Evaluate
        ModelWrapper->>Metrics: Tính Loss, Macro-F1, Confusion Matrix
        Metrics->>Outputs: Xuất biểu đồ figures/*.png & báo cáo reports/*.json
    end
```

---

## 2. Hướng dẫn Thực hành Toàn diện qua Giao diện Dòng lệnh (CLI)

Điểm khởi động của toàn bộ hệ thống là tệp `main.py` đặt tại thư mục `sentiment_analysis_project/`.

### 2.1 Chế độ Demo – Thực hiện chuẩn mực 4 bước Exercise 1
Chế độ `demo` thực thi câu mẫu mặc định: *"I love this new phone, but the battery life is a bit disappointing."* trên mô hình mặc định `DistilBERT-SST2`:

```bash
python main.py --mode demo
```

**Nhật ký bảng điều khiển thời gian thực:**
```text
======================================================================
EXERCISE 1 - SENTIMENT ANALYSIS WITH HUGGING FACE
======================================================================
19:32:15 | INFO    | Bước 1. Thư viện transformers 5.23.0 đã được cài (torch 2.7.1)
19:32:15 | INFO    | Bước 2. Tải model pretrained từ Hugging Face Hub: distilbert/distilbert-base-uncased-finetuned-sst-2-english
19:32:18 | INFO    |         Xong sau 3s | kiến trúc DistilBertForSequenceClassification | nhãn {0: 'NEGATIVE', 1: 'POSITIVE'}
19:32:18 | INFO    | Bước 3. Tokenize câu mẫu: "I love this new phone, but the battery life is a bit disappointing."
19:32:18 | INFO    |         17 token: ['[CLS]', 'i', 'love', 'this', 'new', 'phone', ',', 'but', 'the', 'battery', 'life', 'is', 'a', 'bit', 'disappointing', '.', '[SEP]']
19:32:18 | INFO    |         input_ids: [101, 1045, 2293, 2023, 2047, 3813, 1010, 2021, 1996, 6046, 2166, 2003, 1037, 2978, 9370, 1012, 102]
19:32:18 | INFO    |         giải mã lại: [CLS] i love this new phone, but the battery life is a bit disappointing. [SEP]
19:32:18 | INFO    | Bước 4. Kết quả phân tích cảm xúc: NEGATIVE (score = 0.9994)
19:32:18 | INFO    |         Xác suất từng nhãn: NEGATIVE=0.9994, POSITIVE=0.0006
```

Đồng thời, hệ thống tự động sinh tệp báo cáo bảng Markdown tại `outputs/exercise1_demo.md`:
```markdown
# Exercise 1 - kết quả chạy demo

1. Thư viện: transformers 5.23.0, torch 2.7.1
2. Model pretrained: `distilbert/distilbert-base-uncased-finetuned-sst-2-english` (DistilBertForSequenceClassification)
3. Câu mẫu: "I love this new phone, but the battery life is a bit disappointing." được tách thành 17 token:

| # | token | input_id | attention_mask |
|---|---|---|---|
| 0 | `[CLS]` | 101 | 1 |
| 1 | `i` | 1045 | 1 |
| 2 | `love` | 2293 | 1 |
| ... | ... | ... | ... |
| 14 | `disappointing` | 9370 | 1 |
| 15 | `.` | 1012 | 1 |
| 16 | `[SEP]` | 102 | 1 |

4. Kết quả: **NEGATIVE** với score 0.9994 (NEGATIVE = 0.9994, POSITIVE = 0.0006)
```

### 2.2 Chế độ Demo với Câu Tùy biến và Đổi Mô hình
Người dùng có thể truyền câu văn bản bất kỳ bằng tham số `--text` và chỉ định mô hình khác qua `--model`:
```bash
# Thử nghiệm với Twitter-RoBERTa
python main.py --mode demo \
  --model cardiffnlp/twitter-roberta-base-sentiment-latest \
  --text "OMG I am totally obsessed with this song, pure perfection!"
```

### 2.3 Chế độ Dự đoán Hàng loạt (Batch Predict)
Chế độ `predict` cho phép nhận diện cảm xúc nhanh của nhiều câu cùng lúc và hiển thị độ tự tin:
```bash
python main.py --mode predict \
  --text "I love it" "worst day ever" "It was okay I guess, nothing special"
```

**Đầu ra Console:**
```text
[POSITIVE  93.5% | nhãn gốc: POSITIVE]  I love it
[NEGATIVE  97.8% | nhãn gốc: NEGATIVE]  worst day ever
[NEGATIVE  61.2% | nhãn gốc: NEGATIVE]  It was okay I guess, nothing special
```

### 2.4 Chế độ Đánh giá Thực nghiệm (Evaluate)
```bash
# 1. Đánh giá thử nghiệm nhanh trên 5.000 câu ngẫu nhiên phân tầng:
python main.py --mode evaluate --sample_size 5000

# 2. Đánh giá toàn bộ 110.811 câu (Yêu cầu GPU để chạy nhanh):
python main.py --mode evaluate --full

# 3. Chỉ đánh giá riêng 1 mô hình SiEBERT với kích thước batch nhỏ (tránh tràn VRAM):
python main.py --mode evaluate --models siebert/sentiment-roberta-large-english --batch_size 16
```

---

## 3. Hướng dẫn Lập trình Suy luận qua Python API

Các module trong `src/` cung cấp API trực quan cho phép tái sử dụng trong các dự án hoặc notebook khác:

### 3.1 Sử dụng `pipeline` cấp cao (Đơn giản nhất)
```python
from src.model import load_pipeline

# Tự động nạp model lên GPU nếu có
clf = load_pipeline("distilbert/distilbert-base-uncased-finetuned-sst-2-english")

# Dự đoán câu
res = clf("This framework makes NLP so accessible!")[0]
print(f"Nhãn: {res['label']}, Xác suất: {res['score']:.4f}")
# Output: Nhãn: POSITIVE, Xác suất: 0.9998
```

### 3.2 Khảo sát Quá trình Token hóa bằng `tokenize_sentence()`
```python
from src.model import load_pipeline, tokenize_sentence

clf = load_pipeline()
tokens_df = tokenize_sentence(clf.tokenizer, "Transformers are awesome!")
print(tokens_df)
```

### 3.3 Suy luận Lô Lớn Hiệu năng cao với `PretrainedSentimentModel`
```python
from src.model import PretrainedSentimentModel

# Khởi tạo mô hình Twitter-RoBERTa
model = PretrainedSentimentModel(
    model_name="cardiffnlp/twitter-roberta-base-sentiment-latest",
    max_length=128
)

sentences = [
    "Customer service was completely unhelpful.",
    "Fast delivery, very satisfied with the packaging!",
    "Meh, not great not terrible."
]

# Trả về danh sách từ điển có cấu trúc
results = model.predict(sentences, batch_size=32)
for r in results:
    print(f"[{r['label'].upper():8s} {r['confidence']:.1%}] -> {r['text']}")
```

---

## 4. Tự động hóa Toàn diện với Script `run_lab3.py`

Tại thư mục gốc dự án `c:\Users\voanh\Desktop\lab3A`, tệp `run_lab3.py` cung cấp giải pháp **One-Click Execution**:

```bash
cd c:\Users\voanh\Desktop\lab3A
python run_lab3.py
```

### Cơ chế hoạt động của `run_lab3.py`:
1. **Kiểm tra Môi trường & Dependencies:** Kiểm tra phiên bản `transformers >= 4.40`, `torch >= 2.1`, `datasets`, `evaluate`, `scikit-learn`. Tự động gọi `pip install` cập nhật nếu thiếu hoặc phiên bản cũ.
2. **Thực thi Notebook 01 (EDA):** Tự động kích hoạt kernel chạy không đầu (`headless`) notebook `01_eda_walkthrough.ipynb`, kết xuất các biểu đồ EDA vào `outputs/figures/`.
3. **Thực thi Notebook 02 (Preprocessing Check):** Kiểm tra tính đúng đắn của giải thuật làm sạch văn bản và phân phối độ dài token.
4. **Thực thi `main.py`:** Chạy 4 bước demo và đánh giá so sánh cả 3 mô hình trên toàn bộ tập dữ liệu.
5. **Thực thi Notebook 03 (Demo & Analysis):** Chạy toàn bộ phân tích lỗi và cập nhật kết quả hiển thị vào trực tiếp tệp notebook.
6. **Quản lý Tiến trình Thời gian thực:** Mọi thông điệp và tiến độ % được ghi tuần tự vào `run_lab3.log` và tệp trạng thái JSON `run_lab3_status.json`.

---

## 5. Cẩm nang Xử lý Sự cố Kỹ thuật (Troubleshooting & FAQ)

| Triệu chứng Sự cố | Nguyên nhân Gốc rễ | Giải pháp Kỹ thuật Khắc phục |
|---|---|---|
| `FileNotFoundError: ... sentiment_research_dataset.csv` | Chưa tải hoặc đặt sai vị trí tệp CSV của Kaggle. | Tải tệp từ Kaggle và đặt chính xác tại `sentiment_analysis_project/data/sentiment_research_dataset.csv`. |
| `torch.cuda.OutOfMemoryError` (CUDA OOM) | Mô hình lớn (như SiEBERT 355M tham số) tiêu tốn nhiều bộ nhớ khi xử lý batch size mặc định 64. | Giảm kích thước batch xuống 16 hoặc 8: <br>`python main.py --batch_size 16` |
| `OSError: We couldn't connect to 'https://huggingface.co'` | Mạng nội bộ bị chặn kết nối đến Hugging Face Hub hoặc gián đoạn DNS. | Sử dụng mirror hub bằng cách thiết lập biến môi trường trước khi chạy:<br>• Windows PowerShell: `$env:HF_ENDPOINT = "https://hf-mirror.com"`<br>• CMD: `set HF_ENDPOINT=https://hf-mirror.com`<br>• Linux/macOS: `export HF_ENDPOINT=https://hf-mirror.com` |
| Cảnh báo: *"Không tải được metric từ thư viện evaluate..."* | Thư viện `evaluate` cần tải script tính toán từ Hub lần đầu nhưng mất mạng. | **Bỏ qua an toàn:** Mã nguồn đã cài đặt cơ chế Fallback tự động sang `scikit-learn` với công thức số học giống hệt, không ảnh hưởng kết quả. |
| `ModuleNotFoundError: No module named 'src'` trong Jupyter Notebook | Thư mục làm việc hiện hành của Notebook kernel bị sai (đang ở thư mục con `notebooks/`). | Mở Notebook từ thư mục gốc `sentiment_analysis_project/` hoặc chèn khối mã sau vào cell đầu tiên:<br>`import sys; sys.path.insert(0, "..")` |
| Chạy trên CPU quá chậm | Tập dữ liệu 110.811 câu tính trên CPU sẽ mất 2-3 giờ. | Cho phép hệ thống tự lấy mẫu phân tầng 20.000 câu (mặc định của code khi không có GPU) hoặc chỉ định `--sample_size 5000`. |

---

## 6. Quy trình Tái lập Kết quả Thực nghiệm (Reproducibility Protocol)

Để đảm bảo tính trung thực khoa học và giúp hội đồng chấm bài hoặc người khác tái lập chính xác 100% các con số trong báo cáo:

1. **Phần cứng tương đương:** GPU có từ 6 GB VRAM trở lên (NVIDIA RTX 3050, 4050, T4, V100...).
2. **Cố định hạt giống ngẫu nhiên:** Hàm `set_seed(42)` trong `src/utils.py` đã cố định `seed=42` cho tất cả các thư viện:
   - `random.seed(42)`
   - `np.random.seed(42)`
   - `torch.manual_seed(42)`
   - `torch.cuda.manual_seed_all(42)`
   - `os.environ["PYTHONHASHSEED"] = "42"`
3. **Lệnh tái lập kết quả:**
   ```bash
   cd sentiment_analysis_project
   python main.py --mode evaluate --full
   ```
   Kết quả xuất ra tại `outputs/model_comparison.csv` sẽ trùng khớp tuyệt đối với các số liệu đã công bố trong bài báo cáo:
   - Twitter-RoBERTa: Loss = `0.7457`, Accuracy = `0.7516`, F1-macro = `0.7416`, ROC-AUC = `0.8535`.
   - DistilBERT-SST2: Loss = `1.1806`, Accuracy = `0.7454`, F1-macro = `0.7084`, ROC-AUC = `0.7897`.
   - SiEBERT: Loss = `1.4847`, Accuracy = `0.7359`, F1-macro = `0.7240`, ROC-AUC = `0.8210`.

---

➡️ **Quay lại mục lục:** [chapter_3A_sentiment_analysis.md](chapter_3A_sentiment_analysis.md)
