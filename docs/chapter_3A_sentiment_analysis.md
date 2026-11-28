# Lab 3A – Phân tích Cảm xúc Văn bản với Hugging Face (Sentiment Analysis)

🔗 **Liên kết:** [README](../README.md) | [file_guide](file_guide.md) | [data](data.md) | [model](model.md) | [evaluation](evaluation.md) | [demo](demo.md)

---

## 1. Ý tưởng cốt lõi (Idea)

### 1.1 Bối cảnh thực tế và Động lực
Trong kỷ nguyên số, các nền tảng mạng xã hội (tiêu biểu là Twitter/X) tạo ra hàng trăm triệu bài đăng mỗi ngày. Dữ liệu văn bản này chứa đựng nguồn thông tin phong phú về ý kiến người tiêu dùng, phản hồi dịch vụ, và xu hướng dư luận xã hội. Tuy nhiên, việc khai phá cảm xúc từ dữ liệu mạng xã hội đối mặt với nhiều thách thức lớn:
- **Ngôn ngữ phi chuẩn mực (Informal Language):** Viết tắt (`idk`, `rn`, `cant`), tiếng lóng, biến thể chính tả, biểu tượng cảm xúc (emoji, emoticon như `<3`, `:)`, `💀`).
- **Cấu trúc ngữ nghĩa phức tạp:** Sự xuất hiện của các mệnh đề tương phản ("*I love this phone, but the battery life is terrible*"), sự đảo ngược cực tính bởi từ phủ định ("*not good*"), và hiện tượng châm biếm/mỉa mai (*sarcasm/irony*).
- **Chi phí gán nhãn thủ công cao:** Việc con người đọc và phân loại hàng triệu câu tốn kém thời gian và dễ chủ quan.

### 1.2 Ý tưởng giải quyết: Chuyển giao tri thức (Transfer Learning)
Trước đây, các phương pháp truyền thống như **Bag-of-Words (BoW)** hoặc **TF-IDF** kết hợp với bộ phân loại tuyến tính (Naive Bayes, Logistic Regression, SVM) hoàn toàn thất bại trong việc nắm bắt thứ tự từ và ngữ cảnh sâu. Kể cả mô hình chuỗi cổ điển (RNN, LSTM) cũng gặp giới hạn về khả năng tính toán song song và hiện tượng quên ngữ cảnh xa (*vanishing gradient*).

Thay vì phải thu thập hàng trăm nghìn mẫu và huấn luyện một mô hình ngôn ngữ lớn từ đầu (*from scratch*) với chi phí phần cứng khổng lồ, ý tưởng của Lab 3A là tận dụng **Hệ sinh thái Hugging Face Transformers** và mô thức **Transfer Learning**:
1. Sử dụng các mô hình ngôn ngữ đã được tiền huấn luyện (**Pre-trained Language Models - PLMs**) trên hàng tỷ từ ngữ (như DistilBERT, RoBERTa).
2. Tận dụng cơ chế **Self-Attention** của kiến trúc Transformer để hiểu sâu sắc ngữ cảnh hai chiều của toàn bộ câu.
3. Ứng dụng mô hình suy luận trực tiếp (**Pretrained Zero-Shot / Task-Specific Inference**) mà không cần huấn luyện lại trọng số (No training phase), giúp tiết kiệm tài nguyên tính toán nhưng vẫn đạt hiệu năng phân loại vượt trội trên tập dữ liệu mạng xã hội quy mô lớn.

---

## 2. Thiết kế hệ thống theo mô hình 5W1H (Design: What, Why, When, Where, Which, How)

Mô hình thiết kế 5W1H cung cấp cái nhìn toàn diện, chuẩn mực công học về toàn bộ giải pháp kỹ thuật của dự án.

```mermaid
flowchart TD
    subgraph Architecture_5W1H ["Kiến trúc Thiết kế 5W1H"]
        WHAT["WHAT<br/>Hệ thống phân tích cảm xúc tweet nhị phân tự động"]
        WHY["WHY<br/>Giải quyết ngữ cảnh phức tạp, tối ưu compute bằng Transfer Learning"]
        WHEN["WHEN<br/>Suy luận zero-shot, cold-start, triển khai nhanh không cần train"]
        WHERE["WHERE<br/>Dữ liệu Kaggle, Hub Hugging Face, Local GPU RTX 4050"]
        WHICH["WHICH<br/>DistilBERT-SST2 vs Twitter-RoBERTa vs SiEBERT"]
        HOW["HOW<br/>Pipeline 6 tầng: Clean -> Tokenize -> Infer -> Map -> Evaluate -> Report"]
    end
```

### 2.1 WHAT (Hệ thống này làm cái gì?)
- **Mục tiêu chức năng:** Xây dựng hệ thống phần mềm hoàn chỉnh cho bài toán **Phân tích cảm xúc văn bản nhị phân** (Positive vs Negative).
- **Phạm vi thực nghiệm:** 
  - Thực thi chuẩn 4 bước của **Exercise 1 (Practice 3: Get Started with Hugging Face)**: Cài đặt thư viện $\rightarrow$ Nạp mô hình pretrained từ Hub $\rightarrow$ Tokenize câu mẫu $\rightarrow$ Dự đoán cảm xúc.
  - Mở rộng đánh giá chuyên sâu: Đưa 3 mô hình Transformer kích thước khác nhau thử nghiệm trên tập dữ liệu thực tế gồm **149.900 tweets** để đo lường định lượng các chỉ số tổn thất (Cross-Entropy Loss), độ chính xác (Accuracy), F1-macro, ROC-AUC và phân tích các trường hợp đoán sai (*error analysis*).

### 2.2 WHY (Tại sao lại thiết kế và chọn giải pháp này?)
- **Tại sao dùng Pre-trained Transformer thay vì Train from scratch?**
  Huấn luyện Transformer từ đầu đòi hỏi hàng triệu văn bản và hàng chục GPU cao cấp chạy nhiều tuần. Pre-trained models đã học sẵn ngữ pháp, cú pháp và tri thức thế giới từ các tập văn bản khổng lồ; ta chỉ cần tái sử dụng biểu diễn đó.
- **Tại sao cần loại bỏ bản sao và câu mâu thuẫn nhãn?**
  Khám phá dữ liệu cho thấy 25,6% số dòng trong tập dữ liệu là bản sao nhân tạo (do người tạo dataset oversample lớp positive). Nếu không loại bỏ, việc đánh giá mô hình sẽ bị phóng đại ảo tưởng (*evaluation inflation*), không phản ánh năng lực tổng quát hóa thực tế.
- **Tại sao bắt buộc phải đánh giá bằng F1-macro và Loss bên cạnh Accuracy?**
  Sau khi loại bỏ dữ liệu trùng lặp, tập dữ liệu thực tế bị lệch theo tỉ lệ $\approx 1:2$ (33,1% Positive / 66,8% Negative). Một bộ phân loại tầm thường luôn đoán Negative cũng đạt 66,8% Accuracy nhưng hoàn toàn vô dụng. **F1-macro** đảm bảo đối xử công bằng giữa hai lớp. Đồng thời, **Cross-Entropy Loss** phản ánh độ tin cậy và sự hiệu chuẩn xác suất (*probability calibration*) của mô hình.

### 2.3 WHEN (Khi nào áp dụng giải pháp này?)
- **Khi bài toán cần triển khai tức thì (Rapid Prototyping / Cold-Start):** Khi doanh nghiệp hoặc nhà nghiên cứu cần ngay một bộ phân tích cảm xúc mà chưa có dữ liệu gán nhãn chuẩn để fine-tune.
- **Khi tài nguyên tính toán bị giới hạn:** Môi trường phần cứng không có GPU đắt tiền để train; việc chạy suy luận (Inference) trên mô hình pretrained nhẹ (như DistilBERT) hoàn toàn khả thi trên CPU hoặc GPU tiêu dùng phổ thông.
- **Khi nào thì phương pháp này KHÔNG đủ?** Khi bài toán chuyển sang miền ngôn ngữ hẹp đặc thù (như văn bản pháp lý, hồ sơ bệnh án y khoa, tiếng lóng địa phương mới xuất hiện) hoặc khi ngôn ngữ cần xử lý không phải tiếng Anh. Khi đó bắt buộc phải chuyển sang bước tiếp theo: Domain-Adaptive Pre-training hoặc Task-Specific Fine-Tuning.

### 2.4 WHERE (Tài nguyên và Môi trường nằm ở đâu?)
- **Nguồn dữ liệu:** File `data/sentiment_research_dataset.csv` (11,8 MB, tải từ nền tảng Kaggle).
- **Kho mô hình (Model Registry):** Hugging Face Model Hub, tự động tải về và lưu bộ đệm cục bộ (`~/.cache/huggingface/hub/`).
- **Môi trường tính toán:** Máy cục bộ trang bị GPU NVIDIA GeForce RTX 4050 Laptop (6 GB VRAM), hỗ trợ tập lệnh CUDA 11.8 / 12.4, Python 3.11.9, PyTorch 2.7.1. Có cơ chế fallback tự động chạy trên CPU đa luồng khi không phát hiện GPU.
- **Đầu ra hệ thống:** Toàn bộ tạo tác (Artifacts) được tổ chức khoa học trong thư mục `outputs/`: biểu đồ hình ảnh (`figures/`), dự đoán chi tiết (`predictions/`), báo cáo phân loại (`reports/`), dữ liệu sạch (`eval_data.csv`) và nhật ký chạy (`logs/`).

### 2.5 WHICH (Lựa chọn những mô hình và thành phần nào?)
Dự án cố tình lựa chọn 3 mô hình đại diện cho 3 trường phái thiết kế khác nhau nhằm so sánh đối đầu toàn diện:
1. **`DistilBERT-SST2` (`distilbert/distilbert-base-uncased-finetuned-sst-2-english`):**
   - *Đại diện cho:* Tối ưu hóa tốc độ và tài nguyên (Distilled Model), 66,9M tham số.
   - *Đặc điểm:* Nén từ BERT bằng kỹ thuật chắt lọc tri thức (Knowledge Distillation), được fine-tune trên tập bình luận phim SST-2 (văn phong chuẩn, câu ngắn, 2 nhãn).
2. **`Twitter-RoBERTa` (`cardiffnlp/twitter-roberta-base-sentiment-latest`):**
   - *Đại diện cho:* Sự tương thích miền dữ liệu (Domain-Specific Model), 124,6M tham số.
   - *Đặc điểm:* Huấn luyện nền tảng trên hơn 58 triệu tweets của CardiffNLP, hiểu sâu sắc ngữ cảnh và tiếng lóng mạng xã hội, có cấu trúc 3 nhãn (Negative, Neutral, Positive).
3. **`SiEBERT` (`siebert/sentiment-roberta-large-english`):**
   - *Đại diện cho:* Sức mạnh dung lượng tham số và tính khái quát đa miền (Large-Scale Multi-Domain Model), 355,4M tham số.
   - *Đặc điểm:* Xây dựng trên RoBERTa-large (24 layers), fine-tune kết hợp trên 15 tập dữ liệu cảm xúc tiếng Anh khác nhau.

### 2.6 HOW (Hệ thống vận hành như thế nào?)
Hệ thống vận hành theo một quy trình tuần tự khép kín gồm 6 giai đoạn rõ ràng:
1. **Giai đoạn 1 - Khám phá & Làm sạch:** Nạp dữ liệu qua Apache Arrow (`datasets`), chuẩn hóa HTML, ánh xạ URL $\rightarrow$ `http`, `@mention` $\rightarrow$ `@user`, loại bỏ bản sao và câu mâu thuẫn.
2. **Giai đoạn 2 - Token hóa (Tokenization):** Chia nhỏ văn bản thành subword tokens, sinh `input_ids` và `attention_mask`, sắp xếp độ dài thông minh để giảm thiểu padding.
3. **Giai đoạn 3 - Suy luận hàng loạt (Batch Inference):** Đẩy dữ liệu qua mạng Transformer theo lô (`batch_size=64`), tận dụng bộ gia tốc phần cứng Mixed-Precision FP16 trên GPU.
4. **Giai đoạn 4 - Ánh xạ & Chuẩn hóa nhãn (Label Mapping & Re-normalization):** Quy đổi không gian nhãn nội tại của từng mô hình về chuẩn 2 lớp của dataset, loại bỏ và chuẩn hóa lại thành phần Neutral của Twitter-RoBERTa.
5. **Giai đoạn 5 - Tính toán thước đo (Metrics Computation):** Đo lường đồng thời Cross-Entropy Loss, Accuracy, Macro/Weighted Precision-Recall-F1, ROC-AUC thông qua thư viện `evaluate` của Hugging Face.
6. **Giai đoạn 6 - Báo cáo & Trực quan hóa (Reporting):** Tự động kết xuất bảng biểu Markdown, tệp JSON phân tích chi tiết, ma trận nhầm lẫn (Confusion Matrix) và đường cong ROC.

---

## 3. Lý thuyết nền tảng & Cơ sở toán học

### 3.1 Cơ chế Tự chú ý (Self-Attention) trong Transformer
Trái tim của các mô hình trong bài lab là cơ chế Scaled Dot-Product Attention. Với ma trận đầu vào $X \in \mathbb{R}^{n \times d}$, mô hình ánh xạ sang 3 không gian biểu diễn: Queries ($Q$), Keys ($K$), và Values ($V$):

$$Q = X W_Q, \quad K = X W_K, \quad V = X W_V$$

Độ tương đồng giữa các từ được chuẩn hóa qua hàm softmax:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$$

Trong đó $\sqrt{d_k}$ là hệ số tỉ lệ giúp phân phối dot-product không bị phân tán quá xa vào các vùng đạo hàm cực tiểu của softmax khi số chiều $d_k$ lớn. Cơ chế **Multi-Head Attention** mở rộng khả năng bằng cách cho phép mô hình đồng thời chú ý đến thông tin ở các không gian biểu diễn con khác nhau:

$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) W_O, \quad \text{với } \text{head}_i = \text{Attention}(Q W_Q^i, K W_K^i, V W_V^i)$$

### 3.2 Kỹ thuật Phân tách từ con (Subword Tokenization)
Các mô hình Transformer không dùng danh từ nguyên vẹn (Word-level) vì dễ gặp vấn đề từ ngoài từ vựng (*Out-Of-Vocabulary - OOV*), cũng không dùng từng ký tự (Character-level) vì chuỗi quá dài. Thay vào đó:
- **WordPiece (DistilBERT):** Bắt đầu từ bộ ký tự cơ sở, ghép các ký tự lại dựa trên tiêu chí tối đa hóa xác suất hợp lý (likelihood) của dữ liệu ngôn ngữ. Ký hiệu `##` biểu thị token con đứng sau (ví dụ: `disappointing` $\rightarrow$ `['dis', '##appoint', '##ing']`).
- **Byte-Pair Encoding - BPE (RoBERTa):** Đếm tần suất xuất hiện của các cặp byte/ký tự liền kề và hợp nhất cặp phổ biến nhất lặp đi lặp lại. Ký hiệu `Ġ` biểu thị khoảng trắng đứng trước từ.

### 3.3 Chuyển đổi Logits sang Phân phối xác suất (Softmax)
Đầu ra của tầng phân loại cuối cùng của mô hình là vector điểm số thô $\mathbf{z} \in \mathbb{R}^C$ (gọi là logits), với $C$ là số lớp. Xác suất của lớp thứ $i$ được chuẩn hóa qua hàm Softmax:

$$p_i = \sigma(\mathbf{z})_i = \frac{e^{z_i - \max_k z_k}}{\sum_{j=1}^C e^{z_j - \max_k z_k}}$$

*(Lưu ý: kỹ thuật trừ $\max_k z_k$ trong hàm `softmax()` tại `src/metrics.py` nhằm triệt tiêu hiện tượng tràn số thực số học float overflow).*

### 3.4 Hàm tổn thất Cross-Entropy Loss (Log Loss)
Cross-Entropy đo lường mức độ tương đồng giữa phân phối xác suất dự đoán $p$ và phân phối thực tế $y \in \{0, 1\}$:

$$\mathcal{L}_{CE} = -\frac{1}{N} \sum_{i=1}^N \sum_{c=0}^{C-1} y_{i,c} \log(p_{i,c})$$

Đối với bài toán phân loại nhị phân ($C=2$), công thức trở thành:

$$\mathcal{L}_{CE} = -\frac{1}{N} \sum_{i=1}^N \Big[ y_i \log(p_i) + (1 - y_i) \log(1 - p_i) \Big]$$

Cross-Entropy phạt rất nặng những dự đoán sai lầm nhưng có độ tự tin cao ($p \to 1$ khi nhãn thật là 0 sẽ khiến $\log(p) \to -\infty$).

### 3.5 Các chỉ số đánh giá phân loại không cân bằng
- **Precision (Độ chuẩn xác):** Trong các mẫu được dự đoán là tích cực, có bao nhiêu mẫu thực sự tích cực:
  $$\text{Precision} = \frac{TP}{TP + FP}$$
- **Recall (Độ thu hồi):** Trong các mẫu thực sự tích cực, mô hình đã tìm được bao nhiêu phần trăm:
  $$\text{Recall} = \frac{TP}{TP + FN}$$
- **F1-Score:** Trung bình điều hòa giữa Precision và Recall:
  $$F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2TP}{2TP + FP + FN}$$
- **Macro-Averaged F1:** Tính F1 riêng cho từng lớp rồi lấy trung bình cộng số học (trọng số 2 lớp ngang nhau):
  $$\text{Macro-F1} = \frac{F_{1,\text{positive}} + F_{1,\text{negative}}}{2}$$
- **ROC-AUC (Receiver Operating Characteristic - Area Under Curve):** Diện tích dưới đường cong biểu diễn mối quan hệ giữa True Positive Rate (Recall) và False Positive Rate ($\frac{FP}{FP+TN}$) khi biến thiên ngưỡng quyết định xác suất từ 0 đến 1.

---

## 4. Hướng dẫn chạy từng bước (Step-by-Step Guide)

```mermaid
sequenceDiagram
    autonumber
    actor User as Kỹ sư / Sinh viên
    participant Main as main.py
    participant Dataset as src/dataset.py
    participant Model as src/model.py
    participant Eval as src/evaluate.py
    participant Disk as outputs/

    User->>Main: python main.py --mode all
    Main->>Model: Nạp DistilBERT chạy demo Exercise 1
    Model->>Disk: Ghi exercise1_demo.md, exercise1_demo.json
    Main->>Dataset: load_raw_data() -> preprocess_dataframe()
    Dataset->>Disk: Ghi eval_data.csv, data_stats.json
    Main->>Eval: evaluate_all()
    loop Từng mô hình
        Eval->>Model: PretrainedSentimentModel(name)
        Model-->>Eval: Trả về xác suất batch
        Eval->>Disk: Ghi predictions/*.csv, reports/*.json, figures/*.png
    end
    Eval->>Disk: Ghi model_comparison.md, results_summary.md
    Main-->>User: In bảng tổng kết và đường dẫn báo cáo
```

### Bước 1: Khởi tạo môi trường ảo và cài đặt thư viện
Tại thư mục gốc của dự án `sentiment_analysis_project`:
```bash
python -m venv .venv
# Trên Windows:
.venv\Scripts\activate
# Trên macOS / Linux:
# source .venv/bin/activate

# Cài đặt PyTorch hỗ trợ GPU CUDA (nếu có card NVIDIA):
pip install torch --index-url https://download.pytorch.org/whl/cu124

# Cài đặt toàn bộ các thư viện chuẩn từ requirements.txt:
pip install -r requirements.txt
```

### Bước 2: Chạy kiểm chứng Khám phá dữ liệu (EDA)
Mở và chạy tệp `notebooks/01_eda_walkthrough.ipynb` để trực quan hóa:
- Hiện tượng mất cân bằng nhãn và phát hiện bản sao nhân tạo.
- Thống kê độ dài văn bản (ký tự, từ).
- Phân tích tương quan từ vựng đặc trưng theo nhãn.

### Bước 3: Kiểm chứng tiền xử lý và độ dài token
Mở và chạy tệp `notebooks/02_preprocessing_check.ipynb` để:
- Kiểm tra giải thuật `clean_text()` trên các tweet thực tế.
- Khảo sát biểu đồ phân phối độ dài token (`outputs/figures/token_length_distribution.png`), khẳng định thiết lập `max_length=128` bao phủ $\ge 99\%$ dữ liệu.

### Bước 4: Chạy quy trình chính bằng CLI
Hệ sinh thái cung cấp điểm điều khiển duy nhất thông qua `main.py`:
```bash
# 1. Chạy mặc định: Demo 4 bước Exercise 1 + Đánh giá toàn bộ mô hình trên dataset
python main.py

# 2. Chỉ chạy 4 bước demo của Exercise 1 với câu mẫu:
python main.py --mode demo

# 3. Chạy demo với câu tiếng Anh tùy biến:
python main.py --mode demo --text "I absolutely adore this product, stellar customer care!"

# 4. Chỉ chạy quy trình đánh giá (Evaluation mode):
python main.py --mode evaluate

# 5. Đánh giá thử nghiệm nhanh trên 5.000 câu ngẫu nhiên phân tầng:
python main.py --mode evaluate --sample_size 5000

# 6. Ép buộc chạy toàn bộ 110.811 câu kể cả trên môi trường CPU:
python main.py --mode evaluate --full

# 7. Dự đoán trực tiếp cảm xúc cho nhiều câu cùng lúc:
python main.py --mode predict --text "Awesome service!" "Terrible experience, totally broken."
```

### Bước 5: Chạy tự động hóa một nút bấm (Automation Pipeline)
Tại thư mục cha `c:\Users\voanh\Desktop\lab3A`, bạn có thể chạy:
```bash
python run_lab3.py
```
Script sẽ tự động kiểm tra package, chạy tuần tự notebook 01 $\rightarrow$ 02 $\rightarrow$ `main.py` $\rightarrow$ 03 và ghi nhật ký toàn trình vào `run_lab3.log`.

---

## 5. Kết quả thực nghiệm và So sánh đối đầu

Dữ liệu thực nghiệm được đo lường trực tiếp trên máy chủ thử nghiệm trang bị GPU NVIDIA GeForce RTX 4050 Laptop (6 GB VRAM), chạy trên toàn bộ **110.811 câu** sau tiền xử lý (36.735 positive, 74.076 negative):

### 5.1 Bảng so sánh hiệu năng tổng thể

| Mô hình | Số tham số | Loss (Cross-Entropy) | Accuracy | Precision (macro) | Recall (macro) | F1-macro | F1 Positive | F1 Negative | ROC-AUC | Tốc độ (câu/s) |
|---|---|---|---|---|---|---|---|---|---|---|
| **DistilBERT-SST2** | 66,955,010 | 1.1806 | 0.7454 | 0.7120 | 0.7054 | 0.7084 | 0.6044 | 0.8123 | 0.7897 | **740** |
| **Twitter-RoBERTa** | 124,647,939 | **0.7457** | **0.7516** | **0.7429** | **0.7732** | **0.7416** | **0.6908** | 0.7924 | **0.8535** | 543 |
| **SiEBERT** | 355,361,794 | 1.4847 | 0.7359 | 0.7241 | 0.7512 | 0.7240 | 0.6667 | 0.7813 | 0.8210 | 258 |

### 5.2 Nhận xét thực nghiệm sâu sắc
1. **Chiến thắng của tính tương thích miền (Domain Adaptation):**
   Mô hình **Twitter-RoBERTa** giành chiến thắng toàn diện trên hầu hết các chỉ số quan trọng: F1-macro cao nhất (**0.7416**), Loss thấp nhất (**0.7457**), và ROC-AUC vượt trội (**0.8535**). Dù số lượng tham số chỉ bằng khoảng $35\%$ so với SiEBERT (125M vs 355M), Twitter-RoBERTa thể hiện sự am hiểu sâu sắc về ngữ nghĩa mạng xã hội nhờ quá trình pre-training chuyên biệt trên 58M tweets.
2. **Hiện tượng bỏ sót lớp thiểu số của DistilBERT-SST2:**
   Mô hình DistilBERT đạt tốc độ nhanh nhất (740 câu/giây), nhưng chỉ số Recall trên lớp Positive bị tụt nghiêm trọng xuống **0.5867** (kéo F1 Positive xuống mức thấp nhất **0.6044**). Điều này phản ánh rõ nét hiện tượng **Domain Mismatch**: mô hình được huấn luyện trên các bài bình luận phim dài, câu chữ chỉn chu (SST-2) đã gặp lúng túng trước cú pháp rời rạc và nhiều tiếng lóng của Twitter.
3. **Hiện tượng Overconfidence và Loss cao của SiEBERT:**
   Mặc dù SiEBERT có kích thước lớn nhất và đạt ROC-AUC khá tốt (0.8210), mô hình lại có Cross-Entropy Loss lên đến **1.4847**. Điều này cho thấy SiEBERT có xu hướng gán xác suất quá cực đoan (gần 1.0) cho các dự đoán của mình, dẫn đến việc bị hàm phạt Cross-Entropy trừng phạt nặng nề khi dự đoán sai.

---

## 6. Danh mục tạo tác đầu ra (Output Artifacts Directory)

Sau khi chạy hoàn tất, thư mục `outputs/` lưu trữ toàn bộ các tệp kết quả:

```
outputs/
├── eval_data.csv                    # Dữ liệu sạch 110.811 câu dùng để đánh giá
├── data_stats.json                  # Số liệu chi tiết từng bước tiền xử lý
├── exercise1_demo.md                # Bảng token hóa và kết quả 4 bước Exercise 1
├── exercise1_demo.json              # Dữ liệu có cấu trúc của Exercise 1
├── model_comparison.csv             # Bảng số liệu chi tiết tất cả metrics
├── model_comparison.md              # Bảng Markdown kết quả so sánh
├── results_summary.md               # Tóm tắt xúc tích phục vụ viết báo cáo học phần
├── figures/                         # Thư mục biểu đồ trực quan hóa
│   ├── eda_label_distribution.png   # Biểu đồ phân phối nhãn thô và sạch
│   ├── eda_text_length.png          # Biểu đồ phân phối độ dài văn bản
│   ├── eda_top_words.png            # Biểu đồ từ vựng đặc trưng từng nhãn
│   ├── token_length_distribution.png# Biểu đồ độ dài token của 3 tokenizer
│   ├── model_comparison.png         # Biểu đồ cột ngang so sánh Accuracy/F1 vs Loss
│   ├── roc_curves.png               # Đồ thị đường cong ROC của 3 mô hình
│   ├── confusion_matrix_*.png       # Ma trận nhầm lẫn của từng mô hình
│   └── confidence_*.png             # Biểu đồ phân phối độ tự tin đúng vs sai
├── predictions/                     # Thư mục lưu dự đoán từng câu
│   ├── <model>.csv                  # Kết quả dự đoán, xác suất và nhãn gán
│   └── <model>_errors.csv           # Danh sách các câu mô hình đoán sai, sắp xếp theo độ tự tin
├── reports/                         # Báo cáo phân loại chuyên sâu
│   ├── <model>.json                 # Báo cáo phân loại JSON và ma trận nhầm lẫn
│   └── <model>.txt                  # Báo cáo classification_report định dạng bảng text
└── logs/                            # Nhật ký chạy chi tiết theo dấu thời gian
    └── main_<timestamp>.log
```

---

➡️ **Đọc tiếp:** [file_guide.md](file_guide.md)
