# Lab 3A - Exercise 1: Sentiment Analysis with Hugging Face

Project làm **Exercise 1 của Practice 3 (Get started with Hugging Face)**: dùng model phân tích cảm xúc **pretrained** có sẵn trên Hugging Face Hub để tokenize câu và dự đoán cảm xúc. Ngoài câu mẫu, các model còn được chạy trên bộ dữ liệu tweet `sentiment_research_dataset.csv` (Kaggle, 149.900 dòng) để đo **loss và accuracy**, so sánh 3 model và phân tích các câu đoán sai.

Bài này **không train model**: mọi model đều dùng nguyên trọng số pretrained tải từ Hub.

---

## 0. Đối chiếu với đề bài

| Đề bài (Exercise 1) | Làm ở đâu trong project |
|---|---|
| 1. Install the Hugging Face transformers library | `requirements.txt`, mục 3 bên dưới; notebook 03 bước 1 in phiên bản |
| 2. Use a pre-trained sentiment analysis model from the Hugging Face Hub | `src/model.py` - `load_pipeline()`: `pipeline("sentiment-analysis", model="distilbert/distilbert-base-uncased-finetuned-sst-2-english")`; notebook 03 bước 2 |
| 3. Tokenize a sample sentence | `src/model.py` - `tokenize_sentence()`; notebook 03 bước 3 (token, `input_ids`, `attention_mask`, giải mã lại); notebook 02 so sánh tokenizer của 3 model |
| 4. Perform sentiment analysis on the sentence | Notebook 03 bước 4: bằng `pipeline` và làm từng bước (logits → softmax → nhãn); `python main.py --mode demo` |
| (Mở rộng) Chạy trên cả dataset | `src/evaluate.py`: 3 model × 110.811 tweet → bảng loss/accuracy, biểu đồ, câu đoán sai |

---

## 1. Dữ liệu

File CSV có 2 cột: `Text` (tweet) và `label`. Khi khám phá dữ liệu (notebook 01) có mấy điểm quan trọng:

| Phát hiện | Cách xử lý |
|---|---|
| File không ghi nhãn nghĩa là gì. Kiểm tra bằng từ khóa thì **`0` = positive, `1` = negative** (ví dụ 97,5% câu chứa "sad" có nhãn 1) | `ID2LABEL = {0: "positive", 1: "negative"}` trong `src/config.py`; nhãn của từng model được quy về nhãn này |
| **25% số dòng là bản sao**, gần như toàn bộ thuộc lớp positive (lớp này bị nhân bản cho đủ 50/50) | Bỏ trùng trước khi đánh giá để mỗi câu chỉ tính một lần |
| Sau khi bỏ trùng, tỉ lệ thật **~1 positive : 2 negative** | Báo cáo F1-macro và F1 từng lớp bên cạnh accuracy |
| 715 dòng mà cùng một câu có 2 nhãn khác nhau | Bỏ |
| 43% câu có `@mention`, một số có link, ký tự HTML (`&amp;`, `&lt;3`) | `clean_text()`: `@tên` thành `@user`, link thành `http`, giải mã HTML |

Sau tiền xử lý còn **110.811 câu** (36.735 positive, 74.076 negative).

---

## 2. Các model pretrained được dùng

| Model | Hub id | Ghi chú |
|---|---|---|
| **DistilBERT-SST2** (model chính) | `distilbert/distilbert-base-uncased-finetuned-sst-2-english` | Model mặc định của `pipeline("sentiment-analysis")`, 66M tham số, fine-tune trên SST-2 (bình luận phim), 2 nhãn |
| Twitter-RoBERTa | `cardiffnlp/twitter-roberta-base-sentiment-latest` | RoBERTa-base 125M tham số, pretrain trên tweet, 3 nhãn (có `neutral`) |
| SiEBERT | `siebert/sentiment-roberta-large-english` | RoBERTa-large 355M tham số, fine-tune trên 15 bộ dữ liệu cảm xúc, 2 nhãn |

Với model 3 nhãn, xác suất `neutral` được bỏ và chuẩn hóa lại `positive` + `negative` = 1 để so được với nhãn 2 lớp của dataset. Muốn thêm hoặc bớt model thì sửa `PRETRAINED_MODELS` trong `src/config.py` hoặc dùng `--models`.

---

## 3. Cấu trúc thư mục

```
sentiment_analysis_project/
├── data/
│   └── sentiment_research_dataset.csv   # File CSV tải từ Kaggle (11.8 MB)
├── src/
│   ├── __init__.py
│   ├── config.py        # Đường dẫn, các model pretrained, ánh xạ nhãn, câu mẫu
│   ├── dataset.py       # Load CSV bằng datasets, làm sạch tweet, bỏ trùng, lấy mẫu
│   ├── model.py         # pipeline, tokenize câu, PretrainedSentimentModel (dự đoán theo batch)
│   ├── metrics.py       # Loss, Accuracy, Precision, Recall, F1 (thư viện evaluate), ROC-AUC
│   ├── evaluate.py      # Chạy các model trên dataset, bảng loss/accuracy, biểu đồ
│   └── utils.py         # Kiểm tra file, tạo thư mục, ghi log
├── notebooks/
│   ├── 01_eda_walkthrough.ipynb       # Khám phá dữ liệu (EDA)
│   ├── 02_preprocessing_check.ipynb   # Kiểm tra tiền xử lý và tokenizer của các model
│   └── 03_inference_demo.ipynb        # 4 bước Exercise 1 + so sánh model + phân tích lỗi
├── outputs/                             # Sinh ra khi chạy
│   ├── exercise1_demo.md / .json        # Kết quả 4 bước Exercise 1 với câu mẫu
│   ├── model_comparison.csv / .md       # BẢNG LOSS VÀ ACCURACY của các model
│   ├── results_summary.md               # Tóm tắt kết quả để đưa vào báo cáo
│   ├── predictions/                     # Dự đoán từng câu + các câu đoán sai của từng model
│   ├── reports/                         # Classification report, confusion matrix từng model
│   ├── figures/                         # Biểu đồ EDA, so sánh model, ROC, confusion matrix
│   ├── eval_data.csv, data_stats.json   # Dữ liệu đã làm sạch dùng để đánh giá
│   └── logs/
├── main.py              # Điểm bắt đầu: demo / evaluate / predict
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 4. Cài đặt

Cần Python 3.9 trở lên. Mở terminal (hoặc terminal của VS Code) tại thư mục project:

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)

# Có GPU NVIDIA thì cài PyTorch bản CUDA trước (lệnh phù hợp xem ở https://pytorch.org/get-started/locally/)
pip install torch --index-url https://download.pytorch.org/whl/cu124

pip install -r requirements.txt
```

Lần chạy đầu cần mạng để tải các model từ Hugging Face Hub (DistilBERT khoảng 270 MB, Twitter-RoBERTa khoảng 500 MB, SiEBERT khoảng 1,4 GB). Những lần sau dùng bản cache trên máy.

---

## 5. Cách chạy

**Cách nhanh nhất:** ở thư mục cha (`lab3A/`) có `run_lab3.py`. Mở trong VS Code rồi bấm Run (hoặc `python run_lab3.py`): script tự cài thư viện còn thiếu, chạy notebook 01 → 02 → `main.py` → notebook 03, kết quả của notebook lưu ngay trong file, log ghi ở `run_lab3.log`.

Chạy từng phần:

```bash
python main.py                          # 4 bước Exercise 1 với câu mẫu + đánh giá 3 model trên dataset
python main.py --mode demo              # chỉ 4 bước Exercise 1
python main.py --mode demo --text "I can't wait for the weekend!"
python main.py --mode evaluate          # chỉ đánh giá trên dataset
python main.py --mode evaluate --full   # dùng toàn bộ 110.811 câu kể cả khi không có GPU
python main.py --mode predict --text "I love it" "worst day ever"
python main.py --models distilbert/distilbert-base-uncased-finetuned-sst-2-english   # chỉ 1 model
```

Có GPU thì `main.py` đánh giá trên toàn bộ 110.811 câu (vài phút). Không có GPU thì tự lấy mẫu stratified 20.000 câu cho kịp; thêm `--full` nếu muốn chạy hết (lâu hơn nhiều, nhất là với SiEBERT).

Thứ tự nên làm: notebook 01 → notebook 02 → `python main.py` → notebook 03.

---

## 6. Cách đánh giá

| Chỉ số | Ý nghĩa |
|---|---|
| Loss | Cross-entropy trung bình = −mean(log p(nhãn đúng)). Model tự tin vào nhãn đúng thì loss nhỏ, đoán sai mà tự tin thì loss lớn |
| Accuracy | Tỉ lệ câu đoán đúng |
| Precision / Recall / F1-macro | Trung bình của 2 lớp, coi 2 lớp quan trọng như nhau (dữ liệu lệch 1:2 nên cần thêm chỉ số này) |
| F1 positive / F1 negative | F1 riêng từng lớp |
| ROC-AUC | Khả năng xếp hạng câu tiêu cực cao hơn câu tích cực, không phụ thuộc ngưỡng 0.5 |

Accuracy, precision, recall, F1 tính bằng thư viện `evaluate` (tự chuyển sang scikit-learn nếu không tải được metric, kết quả giống hệt).

Vì bài không train nên **không có training loss**. Bảng loss và accuracy là kết quả khi **đánh giá** các model pretrained trên dataset (`outputs/model_comparison.md`).

---

## 7. Kết quả đã chạy

Chạy ngày 21/11/2026 trên GPU NVIDIA GeForce RTX 4050 Laptop (6 GB), Python 3.11.9, PyTorch 2.7.1 + CUDA 11.8, transformers 5.23.0, trên toàn bộ 110.811 câu.

**Exercise 1 với câu mẫu** "I love this new phone, but the battery life is a bit disappointing.": 17 token, kết quả **NEGATIVE, score 0,9994** (logits [4,1291; -3,3747]).

**Bảng loss và accuracy** (đánh giá model pretrained, không phải training loss):

| Model | Loss | Accuracy | Precision (macro) | Recall (macro) | F1-macro | F1 positive | F1 negative | ROC-AUC | Câu/giây |
|---|---|---|---|---|---|---|---|---|---|
| DistilBERT-SST2 | 1,1806 | 0,7454 | 0,7120 | 0,7054 | 0,7084 | 0,6044 | 0,8123 | 0,7897 | 740 |
| **Twitter-RoBERTa** | **0,7457** | **0,7516** | **0,7429** | **0,7732** | **0,7416** | **0,6908** | 0,7924 | **0,8535** | 543 |
| SiEBERT | 1,4847 | 0,7359 | 0,7241 | 0,7512 | 0,7240 | 0,6667 | 0,7813 | 0,8210 | 258 |

Twitter-RoBERTa (học trên tweet) tốt nhất dù nhỏ hơn SiEBERT gần 3 lần. DistilBERT-SST2 bỏ sót 41% tweet tích cực. 10,5% số câu bị cả 3 model đoán ngược nhãn gốc, phần lớn do nhãn của dataset bị nhiễu. Chi tiết xem `outputs/results_summary.md`, notebook 03, hệ thống tài liệu trong thư mục `docs/` và báo cáo đính kèm (nếu có).

---

## 8. Lỗi thường gặp

| Lỗi | Cách sửa |
|---|---|
| `FileNotFoundError: ... sentiment_research_dataset.csv` | Đặt file CSV vào `data/` đúng tên |
| Không tải được model / `OSError: ... huggingface.co` | Kiểm tra mạng; mạng chặn thì thử đặt biến môi trường `HF_ENDPOINT=https://hf-mirror.com` |
| Cảnh báo "Không tải được metric từ thư viện evaluate" | Mất mạng lúc tải script metric; code tự dùng scikit-learn, kết quả không đổi |
| `CUDA out of memory` khi chạy SiEBERT | Giảm batch: `python main.py --batch_size 16` |
| Chạy quá chậm | Không có GPU: để mặc định (20.000 câu) hoặc `--sample_size 5000`, hoặc bỏ SiEBERT bằng `--models` |
| VS Code báo "Restricted Mode" | Bấm **Manage** trên thanh thông báo → **Trust** |
| Notebook báo `No module named 'src'` | Mở notebook từ thư mục `notebooks/` hoặc thư mục gốc project |

---

## 9. Tài liệu tham khảo

1. Hugging Face. *Pipelines* và *Fine-tune a pretrained model*. https://huggingface.co/docs/transformers/en/training
2. Hugging Face Blog. *Getting Started with Sentiment Analysis using Python*. https://huggingface.co/blog/sentiment-analysis-python
3. Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter*. arXiv:1910.01108.
4. Socher, R. et al. (2013). *Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank* (bộ SST-2). EMNLP 2013.
5. Loureiro, D., Barbieri, F., Neves, L., Espinosa Anke, L., & Camacho-Collados, J. (2022). *TimeLMs: Diachronic Language Models from Twitter*. ACL 2022 (System Demonstrations).
6. Hartmann, J., Heitmann, M., Siebert, C., & Schamp, C. (2023). *More than a Feeling: Accuracy and Application of Sentiment Analysis*. International Journal of Research in Marketing, 40(1), 75-87.
7. Go, A., Bhayani, R., & Huang, L. (2009). *Twitter Sentiment Classification using Distant Supervision*. Stanford CS224N Project Report.
