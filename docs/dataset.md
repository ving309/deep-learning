# `src/dataset.py` – Nạp & Tiền xử lý Dữ liệu

🔗 **Liên kết:** [README](../README.md) | [chapter_3A](chapter_3A_sentiment_analysis.md) | [file_guide](file_guide.md) | [config](config.md) | [model](model.md) | [metrics](metrics.md) | [evaluate](evaluate.md)

---

## 1. Vai trò trong hệ thống

`dataset.py` đảm nhận **tầng Data Ingestion & Preprocessing**. Nó giải quyết 3 vấn đề cốt lõi của tập dữ liệu trước khi truyền dữ liệu sạch sang `evaluate.py` để chạy model:

```
sentiment_research_dataset.csv (149,900 dòng thô)
           ↓
     load_raw_data()
           ↓
  preprocess_dataframe()   ← giải quyết 3 vấn đề
  ├─ 1. Lọc NaN & nhãn hợp lệ
  ├─ 2. clean_text()       ← bỏ HTML, URL, @mention
  ├─ 3. Bỏ nhãn mâu thuẫn (715 dòng)
  └─ 4. Bỏ trùng lặp (38,374 dòng)
           ↓
       110,811 câu sạch
           ↓
  sample_stratified()      ← tuỳ chọn, nếu chạy CPU
           ↓
     eval_data.csv
```

---

## 2. Vấn đề của tập dữ liệu gốc

### 2.1 Vấn đề 1 – Dữ liệu trùng lặp nhân tạo (38,374 dòng)

**Nguyên nhân:** Người tạo dataset trên Kaggle dùng kỹ thuật *Random Oversampling* sao chép ngẫu nhiên các câu positive (nhãn 0) để cân bằng tỉ lệ về 50/50. Kết quả là 25.6% số dòng là bản sao hoàn toàn.

**Tác hại:** Nếu không loại bỏ, một câu được đoán đúng/sai sẽ bị đếm nhiều lần trong tính toán Accuracy và F1 → phóng đại ảo kết quả đánh giá (Evaluation Inflation).

**Giải pháp:** `drop_duplicates(subset="text", keep="first")` – giữ lại lần xuất hiện đầu tiên của mỗi câu.

### 2.2 Vấn đề 2 – Mâu thuẫn nhãn (715 dòng)

**Hiện tượng:** Cùng một chuỗi văn bản giống hệt nhau nhưng bị gán cả 2 nhãn `0` và `1`.

**Ví dụ:** Câu *"Thanks for the update"* có dòng gán nhãn 0 (positive) và dòng khác gán nhãn 1 (negative) — không thể xác định nhãn đúng.

**Giải pháp:** Loại bỏ toàn bộ câu có nhãn mâu thuẫn:
```python
n_labels = out.groupby("text")["label"].transform("nunique")
out = out[n_labels == 1]  # chỉ giữ câu có đúng 1 nhãn
```

### 2.3 Vấn đề 3 – Nhiễu cú pháp Twitter

43% câu chứa `@mention`, nhiều câu có URL, ký tự HTML (`&amp;`, `&lt;3`). Những yếu tố này không mang thông tin cảm xúc nhưng chiếm slot token quý giá trong cửa sổ 128 token.

---

## 3. Hàm `clean_text()` – Làm sạch nhẹ

### 3.1 Triết lý thiết kế

Hàm làm sạch **nhẹ**, có chủ đích **KHÔNG** loại bỏ:
- **Stopwords** (`not`, `but`, `never`): quyết định chiều cực tính cảm xúc
- **Dấu câu** (`!`, `?`): mang tải lượng cảm xúc lớn trong tweet
- **Viết hoa** (`AMAZING`): thể hiện sắc thái cảm xúc mạnh
- **Chữ thường hóa**: RoBERTa là mô hình *cased*, phân biệt hoa/thường

Lý do: model Transformer pretrained đã học được ngữ nghĩa sâu từ hàng tỷ từ; loại bỏ các yếu tố trên sẽ **làm mất thông tin** mà model cần.

### 3.2 Code và giải thích từng bước

```python
import html
import re

URL_RE     = re.compile(r"(https?://\S+|www\.\S+)", flags=re.IGNORECASE)
MENTION_RE = re.compile(r"@\w+")
SPACE_RE   = re.compile(r"\s+")

def clean_text(text) -> str:
    # Bước 1: Giải mã thực thể HTML
    # "&amp;"  → "&"    "&lt;3" → "<3"    "&quot;" → '"'
    text = html.unescape(str(text))

    # Bước 2: Ánh xạ URL → "http"
    # "Check http://bit.ly/abc" → "Check http"
    # Lý do: đây là chuẩn hóa mà Twitter-RoBERTa đã được tiền xử lý khi pretrain
    text = URL_RE.sub("http", text)

    # Bước 3: Ánh xạ @mention → "@user"
    # "@JohnDoe thanks!" → "@user thanks!"
    # Lý do: giống chuẩn hóa của CardiffNLP khi pretrain Twitter-RoBERTa
    text = MENTION_RE.sub("@user", text)

    # Bước 4: Gộp khoảng trắng thừa
    text = SPACE_RE.sub(" ", text).strip()

    return text
```

### 3.3 Ví dụ trực quan

```
Input:  "@JohnDoe I &amp; my family loved this! Check http://bit.ly/xyz"
Output: "@user I & my family loved this! Check http"

Input:  "RT @news: So sad about this... &lt;3"
Output: "RT @user: So sad about this... <3"
```

---

## 4. Hàm `load_raw_dataset()` và `load_raw_data()`

### 4.1 Lý thuyết – Vì sao dùng `datasets` thay vì `pandas.read_csv()`?

Thư viện Hugging Face `datasets` nạp CSV thông qua định dạng **Apache Arrow** – một định dạng cột (columnar) tối ưu cho bộ nhớ và xử lý song song. Lợi thế:
- Hỗ trợ dữ liệu lớn vượt RAM (memory-mapped)
- Tương thích trực tiếp với `AutoTokenizer` và `DataCollator` của `transformers`
- Chuyển đổi sang pandas `DataFrame` chỉ bằng `.to_pandas()`

### 4.2 Code

```python
from datasets import load_dataset
from .utils import check_file_exists

def load_raw_dataset(path):
    """
    Nạp CSV bằng datasets (Apache Arrow) → datasets.Dataset.
    Lần đầu cache lại trên máy; lần sau đọc từ cache nhanh hơn.
    """
    path = check_file_exists(
        path,
        hint="Tải file CSV từ Kaggle rồi đặt vào thư mục data/ với đúng tên file."
    )
    return load_dataset("csv", data_files=str(path), split="train")


def load_raw_data(path) -> pd.DataFrame:
    """Nạp CSV qua datasets rồi chuyển sang DataFrame để làm sạch."""
    df = load_raw_dataset(path).to_pandas()

    # Kiểm tra cột bắt buộc (TEXT_COL = "Text", LABEL_COL = "label")
    missing = {TEXT_COL, LABEL_COL} - set(df.columns)
    if missing:
        raise ValueError(f"File CSV thiếu cột {missing}. Các cột hiện có: {list(df.columns)}")
    return df
```

---

## 5. Hàm `preprocess_dataframe()` – Pipeline 6 bước

### 5.1 Thuật toán pipeline lọc dữ liệu

```
Đầu vào: df (149,900 dòng thô)
│
├─ Bước 1: dropna(subset=["text", "label"])
│          → Loại dòng thiếu text hoặc nhãn
│
├─ Bước 2: Lọc nhãn hợp lệ (∈ {0, 1})
│          → Loại nhãn không thuộc tập {0, 1}
│
├─ Bước 3: clean_text(text)
│          → Giải mã HTML, chuẩn hóa URL & @mention
│
├─ Bước 4: Bỏ chuỗi rỗng sau khi làm sạch
│          → len(text) > 0
│
├─ Bước 5: Bỏ câu mâu thuẫn nhãn (715 câu)
│          → Giữ câu chỉ có đúng 1 nhãn
│
└─ Bước 6: Bỏ trùng lặp (38,374 dòng)
           → drop_duplicates(subset="text", keep="first")

Đầu ra: df sạch (110,811 dòng) + stats dict
```

### 5.2 Code đầy đủ

```python
def preprocess_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """
    Trả về (df_sạch, thống_kê).
    df_sạch có 2 cột: 'text' (đã làm sạch) và 'label' (int).
    """
    stats = {"raw_rows": int(len(df))}

    # Chọn 2 cột cần dùng và đổi tên
    out = df[[TEXT_COL, LABEL_COL]].rename(columns={TEXT_COL: "text", LABEL_COL: "label"})

    # Bước 1: Bỏ NaN
    out = out.dropna(subset=["text", "label"])
    stats["after_dropna"] = int(len(out))

    # Bước 2: Chỉ giữ nhãn hợp lệ
    out["label"] = out["label"].astype(int)
    out = out[out["label"].isin(list(ID2LABEL))]   # ID2LABEL = {0, 1}
    stats["after_valid_label"] = int(len(out))

    # Bước 3: Làm sạch văn bản
    out["text"] = out["text"].map(clean_text)

    # Bước 4: Bỏ chuỗi rỗng sau khi làm sạch
    out = out[out["text"].str.len() > 0]
    stats["after_clean_empty"] = int(len(out))

    # Bước 5: Phát hiện và loại bỏ mâu thuẫn nhãn
    # nunique() = số nhãn khác nhau của cùng 1 chuỗi text
    n_labels = out.groupby("text")["label"].transform("nunique")
    stats["conflicting_rows_removed"] = int((n_labels > 1).sum())
    out = out[n_labels == 1]

    # Bước 6: Bỏ trùng lặp
    before = len(out)
    out = out.drop_duplicates(subset="text", keep="first")
    stats["duplicate_rows_removed"] = int(before - len(out))

    out = out.reset_index(drop=True)
    stats["final_rows"] = int(len(out))
    stats["final_label_counts"] = {
        ID2LABEL[k]: int(v)
        for k, v in out["label"].value_counts().sort_index().items()
    }
    return out, stats
```

### 5.3 Kết quả trên dữ liệu thực

| Bước | Số dòng còn lại | Dòng bị loại |
|---|---|---|
| Thô ban đầu | 149,900 | — |
| Sau dropna & nhãn hợp lệ | ~149,900 | ~0 |
| Sau clean_text | ~149,900 | ~0 |
| Sau bỏ mâu thuẫn | 149,185 | 715 |
| **Sau bỏ trùng lặp** | **110,811** | **38,374** |

Phân bố nhãn thực tế sau làm sạch:
- Positive (nhãn 0): **36,735 câu (33.1%)**
- Negative (nhãn 1): **74,076 câu (66.8%)**
- Tỉ lệ: **≈ 1 : 2** → dữ liệu lệch, cần dùng F1-macro thay vì Accuracy thuần

---

## 6. Hàm `sample_stratified()` – Lấy mẫu có phân tầng

### 6.1 Lý thuyết – Stratified Sampling

**Lấy mẫu ngẫu nhiên đơn giản** (random sampling) có thể vô tình lấy quá nhiều câu của một lớp, làm sai tỉ lệ phân bố.

**Lấy mẫu phân tầng** (stratified sampling) đảm bảo tỉ lệ nhãn trong mẫu giống hệt tổng thể:

$$\frac{n_{\text{positive\_sample}}}{n_{\text{negative\_sample}}} = \frac{N_{\text{positive}}}{N_{\text{negative}}} \approx \frac{1}{2}$$

Thuật toán:
```
Đầu vào: df (110,811 câu), n (kích thước mẫu muốn lấy), seed
   k_pos = round(n × 36735/110811)   → số câu positive cần lấy
   k_neg = n - k_pos                  → số câu negative cần lấy
   sample_pos = random.sample(df[label==0], k_pos, seed=seed)
   sample_neg = random.sample(df[label==1], k_neg, seed=seed)
   return concat(sample_pos, sample_neg).shuffle(seed)
```

Thực tế code dùng `sklearn.model_selection.train_test_split` với `stratify=df["label"]` thực hiện đúng thuật toán trên.

### 6.2 Code

```python
from sklearn.model_selection import train_test_split

def sample_stratified(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    """
    Lấy n câu ngẫu nhiên nhưng giữ đúng tỉ lệ nhãn (stratified).
    Nếu n >= len(df), trả về toàn bộ df.
    """
    if not n or n >= len(df):
        return df.reset_index(drop=True)
    # train_test_split với train_size=n và stratify bảo toàn tỉ lệ nhãn
    sample, _ = train_test_split(df, train_size=n, stratify=df["label"], random_state=seed)
    return sample.reset_index(drop=True)
```

**Ví dụ:** Lấy mẫu 20,000 câu từ 110,811 câu:
- Positive: 20,000 × 33.1% ≈ 6,620 câu
- Negative: 20,000 × 66.8% ≈ 13,380 câu
- Tỉ lệ bảo toàn: vẫn ≈ 1:2

---

## 7. Hàm `prepare_eval_data()` – Điều phối tổng thể

### 7.1 Mục đích

Đây là hàm entry point chính của module, kết nối tất cả các bước lại và được `evaluate.py` gọi trực tiếp.

### 7.2 Code

```python
def prepare_eval_data(cfg=None, sample_size=None, logger=None, save=True):
    """
    Toàn bộ pipeline: đọc CSV → làm sạch → lấy mẫu → lưu eval_data.csv.
    Trả về (df, stats).
    """
    cfg = cfg or Config()
    log = logger.info if logger else print

    # Bước 1: Đọc CSV thô
    raw = load_raw_data(cfg.data_path)
    log(f"Load {len(raw):,} dòng từ {cfg.data_path.name} bằng datasets.load_dataset('csv')")

    # Bước 2: Làm sạch và bỏ trùng
    df, stats = preprocess_dataframe(raw)
    log(f"Sau tiền xử lý còn {stats['final_rows']:,} câu "
        f"(bỏ {stats['duplicate_rows_removed']:,} dòng trùng, "
        f"{stats['conflicting_rows_removed']:,} dòng mâu thuẫn nhãn) | "
        f"{stats['final_label_counts']}")

    # Bước 3: Lấy mẫu (nếu có yêu cầu)
    if sample_size:
        df = sample_stratified(df, sample_size, cfg.seed)
        log(f"Lấy mẫu stratified {len(df):,} câu để đánh giá (seed={cfg.seed})")

    # Cập nhật stats với thông tin mẫu cuối cùng
    stats["eval_rows"] = int(len(df))
    stats["eval_label_counts"] = {
        ID2LABEL[k]: int(v)
        for k, v in df["label"].value_counts().sort_index().items()
    }

    # Bước 4: Lưu dữ liệu sạch và thống kê
    if save:
        ensure_dirs(cfg.output_dir)
        df.to_csv(cfg.output_dir / "eval_data.csv", index=False)
        save_json(stats, cfg.output_dir / "data_stats.json")

    return df, stats
```

---

## 8. Hàm `to_hf_dataset()` – Chuyển về Hugging Face Dataset

### 8.1 Mục đích

Chuyển DataFrame pandas sang `datasets.Dataset` với nhãn kiểu `ClassLabel`. Hàm này dùng trong các notebook để tương thích với các API của Hugging Face.

### 8.2 Code

```python
from datasets import ClassLabel, Dataset

def to_hf_dataset(df: pd.DataFrame):
    """
    DataFrame → datasets.Dataset với cột 'label' kiểu ClassLabel.
    ClassLabel biết tên nhãn, giúp hiển thị "positive"/"negative" thay vì 0/1.
    """
    ds = Dataset.from_pandas(
        df[["text", "label"]].reset_index(drop=True),
        preserve_index=False
    )
    # Cast cột label từ int32 sang ClassLabel(names=["positive", "negative"])
    return ds.cast_column(
        "label",
        ClassLabel(names=[ID2LABEL[i] for i in sorted(ID2LABEL)])
    )
```

---

## 9. Luồng dữ liệu tổng thể

```
sentiment_research_dataset.csv (149,900 × 2 cột)
        ↓ load_raw_dataset()
  datasets.Dataset (Arrow format, in-memory)
        ↓ .to_pandas()
  DataFrame thô (149,900 × 2 cột: Text, label)
        ↓ preprocess_dataframe()
  ├─ dropna: 149,900 → ~149,900
  ├─ filter valid label: → ~149,900
  ├─ clean_text: giải mã HTML, chuẩn hóa URL & @mention
  ├─ drop conflicting: → 149,185 (bỏ 715)
  └─ drop duplicates: → 110,811 (bỏ 38,374)
        ↓ sample_stratified() [tùy chọn]
  Mẫu n câu (tỉ lệ nhãn bảo toàn)
        ↓ lưu
  outputs/eval_data.csv + outputs/data_stats.json
        ↓ truyền vào evaluate.py
  evaluate_one(model_name, df, cfg, logger)
```

---

## 10. Tóm tắt hàm

| Hàm | Đầu vào | Đầu ra | Mục đích |
|---|---|---|---|
| `clean_text(text)` | `str` | `str` | Giải mã HTML, chuẩn hóa URL & @mention |
| `load_raw_dataset(path)` | `Path` | `datasets.Dataset` | Nạp CSV qua Apache Arrow |
| `load_raw_data(path)` | `Path` | `pd.DataFrame` | Nạp CSV → DataFrame, kiểm tra cột |
| `preprocess_dataframe(df)` | `pd.DataFrame` | `(pd.DataFrame, dict)` | Pipeline 6 bước lọc dữ liệu |
| `sample_stratified(df, n, seed)` | `pd.DataFrame, int, int` | `pd.DataFrame` | Lấy mẫu n câu giữ tỉ lệ nhãn |
| `prepare_eval_data(cfg, ...)` | `Config` | `(pd.DataFrame, dict)` | Điều phối toàn bộ pipeline |
| `to_hf_dataset(df)` | `pd.DataFrame` | `datasets.Dataset` | Chuyển về HF Dataset với ClassLabel |
