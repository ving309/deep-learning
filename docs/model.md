# MODEL – HƯỚNG DẪN XÂY DỰNG MÔ HÌNH CNN FASHION-MNIST

## 1. Mục đích và vai trò

Tệp `src/model.py` định nghĩa kiến trúc CNN dùng để phân loại ảnh Fashion-MNIST. Mô hình `FashionCNN` nhận ảnh xám kích thước `28 × 28` pixel và tạo ra 10 logits, tương ứng với 10 lớp trang phục.

Tệp này chỉ chịu trách nhiệm xây dựng kiến trúc và thực hiện lan truyền thuận. Các thành phần khác đảm nhiệm công việc liên quan:

- `src/data.py`: đọc, chia, chuẩn hóa dữ liệu và tạo DataLoader
- `src/config.py`: cấu hình số lớp, tên lớp, đường dẫn và siêu tham số
- `src/trainer.py`: huấn luyện, validation, lưu checkpoint tốt nhất và nạp mô hình
- `src/evaluate.py`: đánh giá và suy luận
- `src/utils.py`: các tiện ích dùng chung như xác định thiết bị và thiết lập seed

Việc tách riêng các phần này giúp cùng một kiến trúc được dùng nhất quán trong huấn luyện, đánh giá và dự đoán.

## 2. Cấu trúc tổng thể

Trong `model.py` có hai thành phần chính:

| Thành phần | Chức năng |
|---|---|
| `FashionCNN` | Định nghĩa các tầng CNN và MLP |
| `build_model()` | Tạo một mô hình `FashionCNN` mới với số lớp đầu ra chỉ định |

Mô hình gồm hai khối tích chập trích xuất đặc trưng và một bộ phân loại kết nối đầy đủ:

```text
Ảnh đầu vào (B, 1, 28, 28)
             │
             ▼
      Khối tích chập 1
      1 → 32 kênh
      28 × 28 → 14 × 14
             │
             ▼
      Khối tích chập 2
      32 → 64 kênh
      14 × 14 → 7 × 7
             │
             ▼
          Flatten
      64 × 7 × 7 = 3136
             │
             ▼
      Fully Connected
        3136 → 256
             │
             ▼
      Fully Connected
         256 → 10
             │
             ▼
       Logits 10 lớp
```

`B` biểu thị số ảnh trong một batch. Mỗi ảnh được xử lý độc lập theo chiều batch.

## 3. Đầu vào và đầu ra

### 3.1. Đầu vào

Mô hình nhận tensor có dạng:

```text
(B, 1, 28, 28)
```

- `B`: số ảnh trong batch
- `1`: số kênh, do ảnh Fashion-MNIST là ảnh grayscale
- `28 × 28`: chiều cao và chiều rộng

Ảnh cần được chuyển đổi và chuẩn hóa trước khi truyền vào mô hình. Theo cấu hình trong `data.py` và `config.py`, phép chuẩn hóa là:

\[
x_{\text{norm}} = \frac{x/255 - 0.2860}{0.3530}
\]

`FashionCNN` không tự chia pixel cho 255 hoặc thực hiện chuẩn hóa. Do đó, dữ liệu truyền vào cần được chuẩn bị đúng như trong giai đoạn huấn luyện, đồng thời không được chuẩn hóa hai lần.

### 3.2. Đầu ra

Đầu ra có dạng `(B, 10)`. Mỗi ảnh có 10 giá trị logits, theo thứ tự lớp được khai báo trong `config.CLASS_NAMES`.

Logits chưa phải xác suất. Trong quá trình huấn luyện, `nn.CrossEntropyLoss()` nhận trực tiếp logits và nhãn số nguyên. Khi dự đoán, `argmax(dim=1)` lấy lớp có giá trị lớn nhất; nếu cần xác suất, `evaluate.py` có thể áp dụng Softmax.

## 4. Khối trích xuất đặc trưng – `self.features`

`self.features` được khai báo bằng `nn.Sequential`, do đó các tầng được thực hiện theo đúng thứ tự trong mã nguồn.

### 4.1. Khối tích chập thứ nhất

```python
nn.Conv2d(1, 32, kernel_size=3, padding=1),
nn.BatchNorm2d(32),
nn.ReLU(inplace=True),
nn.Conv2d(32, 32, kernel_size=3, padding=1),
nn.BatchNorm2d(32),
nn.ReLU(inplace=True),
nn.MaxPool2d(kernel_size=2),
nn.Dropout2d(0.25),
```

Kích thước qua các tầng:

| Tầng | Kích thước đầu ra |
|---|---|
| Đầu vào | `(B, 1, 28, 28)` |
| Conv2d `1 → 32`, kernel `3 × 3`, padding 1 | `(B, 32, 28, 28)` |
| BatchNorm2d + ReLU | `(B, 32, 28, 28)` |
| Conv2d `32 → 32`, kernel `3 × 3`, padding 1 | `(B, 32, 28, 28)` |
| BatchNorm2d + ReLU | `(B, 32, 28, 28)` |
| MaxPool2d `2 × 2` | `(B, 32, 14, 14)` |
| Dropout2d `0.25` | `(B, 32, 14, 14)` |

**Conv2d** học các đặc trưng cục bộ như đường biên, góc, vùng sáng tối và cấu trúc nhỏ. Kernel `3 × 3` với padding `1` và stride mặc định `1` giữ nguyên chiều rộng, chiều cao sau phép tích chập.

**BatchNorm2d** chuẩn hóa đặc trưng theo batch và có các tham số học được, hỗ trợ ổn định quá trình huấn luyện.

**ReLU** tạo tính phi tuyến:

\[
ReLU(x) = \max(0, x)
\]

Nhờ ReLU, mạng có thể học các quan hệ phức tạp hơn so với việc chỉ kết hợp các phép tuyến tính.

**MaxPool2d** lấy giá trị lớn nhất trong mỗi vùng `2 × 2`, giảm kích thước không gian từ `28 × 28` xuống `14 × 14`, từ đó giảm lượng tính toán cho các tầng sau.

**Dropout2d(0.25)** ngẫu nhiên loại bỏ một phần bản đồ đặc trưng trong lúc huấn luyện, giúp hạn chế việc mô hình phụ thuộc quá mức vào một số kênh. Khi đánh giá, Dropout được vô hiệu hóa bởi `model.eval()`.

### 4.2. Khối tích chập thứ hai

```python
nn.Conv2d(32, 64, kernel_size=3, padding=1),
nn.BatchNorm2d(64),
nn.ReLU(inplace=True),
nn.Conv2d(64, 64, kernel_size=3, padding=1),
nn.BatchNorm2d(64),
nn.ReLU(inplace=True),
nn.MaxPool2d(kernel_size=2),
nn.Dropout2d(0.25),
```

Kích thước qua các tầng:

| Tầng | Kích thước đầu ra |
|---|---|
| Đầu vào khối 2 | `(B, 32, 14, 14)` |
| Conv2d `32 → 64`, kernel `3 × 3`, padding 1 | `(B, 64, 14, 14)` |
| BatchNorm2d + ReLU | `(B, 64, 14, 14)` |
| Conv2d `64 → 64`, kernel `3 × 3`, padding 1 | `(B, 64, 14, 14)` |
| BatchNorm2d + ReLU | `(B, 64, 14, 14)` |
| MaxPool2d `2 × 2` | `(B, 64, 7, 7)` |
| Dropout2d `0.25` | `(B, 64, 7, 7)` |

Khối thứ hai kết hợp các đặc trưng đã học ở khối đầu để biểu diễn cấu trúc phức tạp hơn. Sau khối này, mỗi ảnh có 64 bản đồ đặc trưng kích thước `7 × 7`.

## 5. Khối phân loại – `self.classifier`

Phần phân loại được định nghĩa như sau:

```python
nn.Flatten(),
nn.Linear(64 * 7 * 7, 256),
nn.BatchNorm1d(256),
nn.ReLU(inplace=True),
nn.Dropout(0.5),
nn.Linear(256, num_classes),
```

### 5.1. Flatten

Đầu ra của phần `features` là `(B, 64, 7, 7)`. `nn.Flatten()` gộp các chiều đặc trưng của mỗi ảnh thành vector:

\[
64 \times 7 \times 7 = 3136
\]

Kích thước sau Flatten là `(B, 3136)`.

### 5.2. Linear `3136 → 256`

Tầng kết nối đầy đủ này ánh xạ 3136 đặc trưng thành 256 giá trị, kết hợp thông tin từ toàn bộ ảnh để phục vụ phân loại. Sau đó, `BatchNorm1d(256)` chuẩn hóa vector, và ReLU thêm tính phi tuyến.

### 5.3. Dropout `0.5`

`nn.Dropout(0.5)` loại bỏ ngẫu nhiên 50% phần tử trong vector đặc trưng trong quá trình huấn luyện. Tầng kết nối đầy đủ có nhiều tham số nên Dropout hỗ trợ hạn chế overfitting.

Khi mô hình chuyển sang chế độ đánh giá bằng `model.eval()`, Dropout không còn loại bỏ các phần tử.

### 5.4. Tầng đầu ra `256 → 10`

Tầng cuối tạo 10 logits, mỗi giá trị tương ứng một lớp:

| Chỉ số | Tên lớp |
|---:|---|
| 0 | T-shirt/top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle boot |

Không đặt Softmax bên trong `FashionCNN.forward()` vì `CrossEntropyLoss` nhận logits trực tiếp. Softmax được sử dụng riêng trong bước suy luận nếu cần chuyển logits thành xác suất.

## 6. Phương thức `forward()`

Luồng xử lý được thể hiện bằng phương thức:

```python
def forward(self, x):
    return self.classifier(self.features(x))
```

Trước tiên, `self.features(x)` đưa ảnh qua hai khối tích chập để trích xuất đặc trưng. Sau đó, `self.classifier(...)` làm phẳng đặc trưng và đưa qua các tầng kết nối đầy đủ để tạo logits.

Có thể biểu diễn ngắn gọn:

\[
x \rightarrow Features(x) \rightarrow Classifier(Features(x)) \rightarrow logits
\]

`model.py` chỉ định nghĩa cách tính đầu ra. Trong huấn luyện, `Trainer` gọi `loss.backward()` để PyTorch tính gradient và optimizer cập nhật trọng số.

## 7. Hàm `build_model()`

```python
def build_model(num_classes: int = 10) -> FashionCNN:
    return FashionCNN(num_classes=num_classes)
```

`build_model()` tạo một đối tượng `FashionCNN` mới. Mô hình mới có kiến trúc hoàn chỉnh nhưng trọng số vẫn ở trạng thái khởi tạo, chưa được huấn luyện.

Hàm được dùng trong Notebook huấn luyện và trong `load_trained_model()` của `trainer.py`. Khi nạp checkpoint, chương trình tạo lại cùng kiến trúc rồi nạp `model_state`. Số lớp đầu ra cần khớp với mô hình đã huấn luyện, trong dự án này là `config.NUM_CLASSES = 10`.

## 8. Số lượng tham số

Các tầng Conv2d, Linear và Batch Normalization có tham số học được. Max Pooling, ReLU, Flatten và Dropout không có tham số học được.

| Thành phần | Số tham số |
|---|---:|
| Khối tích chập 1 | 9,696 |
| Khối tích chập 2 | 65,680 |
| Linear `3136 → 256` | 803,072 |
| BatchNorm1d `256` | 512 |
| Linear `256 → 10` | 2,570 |
| **Tổng** | **881,530** |

Mô hình có khoảng **0.88 triệu tham số**. Phần lớn tham số nằm ở tầng Linear `3136 → 256`, do tầng này kết nối 3136 đầu vào với 256 neuron.

Tổng tham số phụ thuộc vào kiến trúc và số lớp. Nếu thay đổi `num_classes`, số tham số của tầng Linear cuối sẽ thay đổi theo.

## 9. Liên kết với giai đoạn huấn luyện

Notebook `02_model_training.ipynb` tạo mô hình và truyền nó vào `Trainer`. Các thông số cấu hình hiện tại trong `config.py`:

| Tham số | Giá trị | Ý nghĩa |
|---|---:|---|
| `NUM_CLASSES` | 10 | Số lớp đầu ra |
| `BATCH_SIZE` | 64 | Số ảnh trong mỗi batch Train |
| `NUM_EPOCHS` | 30 | Số epoch tối đa |
| `LEARNING_RATE` | `1e-3` | Learning rate khởi đầu |
| `WEIGHT_DECAY` | `1e-4` | Weight decay của AdamW |
| `VAL_SPLIT` | 0.1 | Tỷ lệ Validation |
| `EARLY_STOP_PATIENCE` | 5 | Số epoch chờ khi Validation Loss không cải thiện |

Trong quá trình huấn luyện, `Trainer.train_one_epoch()` gọi `model.train()` để bật hành vi Train của BatchNorm và Dropout. Khi validation, `Trainer.validate()` gọi `model.eval()` và tắt gradient.

Checkpoint có `val_loss` tốt nhất được lưu tại `models/best_model.pth`. Tập Test không tham gia cập nhật trọng số hoặc lựa chọn checkpoint.

## 10. Liên kết với Evaluation và Inference

Trong `trainer.py`, `load_trained_model()` tạo lại kiến trúc qua `build_model()`, nạp `checkpoint["model_state"]`, chuyển mô hình lên thiết bị và gọi `model.eval()`.

Sau đó:

- `evaluate.collect_predictions()` chạy mô hình trên từng batch Test và thu thập dự đoán
- `argmax(dim=1)` chọn lớp có logit lớn nhất
- `evaluate.predict_single()` có thể dùng Softmax để trả về xác suất cho một ảnh
- `config.CLASS_NAMES` chuyển chỉ số dự đoán thành tên lớp

Vì thế, thứ tự lớp trong `config.CLASS_NAMES` phải nhất quán giữa dữ liệu, huấn luyện và đánh giá.

## 11. Sơ đồ tổng hợp

```text
Ảnh Fashion-MNIST đã chuẩn hóa
              │
              ▼
       FashionCNN.forward()
              │
              ▼
          self.features
    ┌────────────────────────┐
    │ Conv → BN → ReLU       │
    │ Conv → BN → ReLU       │
    │ MaxPool → Dropout2d    │
    │ Conv → BN → ReLU       │
    │ Conv → BN → ReLU       │
    │ MaxPool → Dropout2d    │
    └────────────────────────┘
              │
              ▼
         self.classifier
    ┌────────────────────────┐
    │ Flatten: 3136          │
    │ Linear: 3136 → 256     │
    │ BatchNorm1d → ReLU     │
    │ Dropout(0.5)           │
    │ Linear: 256 → 10       │
    └────────────────────────┘
              │
              ▼
         Logits 10 lớp
         ┌────┴─────┐
         ▼          ▼
 CrossEntropyLoss  Argmax/Softmax
  (huấn luyện)     (suy luận)
```

## 12. Kết luận

`src/model.py` xây dựng `FashionCNN` gồm hai khối tích chập để trích xuất đặc trưng và một bộ phân loại MLP để tạo logits cho 10 lớp Fashion-MNIST. Mô hình nhận tensor `(B, 1, 28, 28)` đã chuẩn hóa và trả về tensor `(B, 10)`.

Hàm `build_model()` được sử dụng trong Notebook huấn luyện và khi nạp checkpoint cho đánh giá. Việc tách kiến trúc khỏi xử lý dữ liệu, vòng lặp huấn luyện và đánh giá giúp các thành phần liên kết rõ ràng, dễ tái sử dụng và bảo đảm cùng kiến trúc được sử dụng xuyên suốt các giai đoạn Train, Validation, Test và Inference.
