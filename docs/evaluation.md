# EVALUATION – HƯỚNG DẪN ĐÁNH GIÁ VÀ SUY LUẬN MÔ HÌNH FASHION-MNIST

## 1. Mục đích

Tệp `src/evaluate.py` phụ trách đánh giá mô hình CNN sau khi huấn luyện và thực hiện suy luận trên hình ảnh. Tệp này kết nối trực tiếp với các thành phần đã được xây dựng ở những giai đoạn trước:

- `src/data.py`: cung cấp DataLoader của tập Test và dữ liệu ảnh thô
- `src/config.py`: cung cấp tên 10 lớp, số lớp, thông số chuẩn hóa và đường dẫn đầu ra
- `src/model.py`: định nghĩa kiến trúc `FashionCNN`
- `src/trainer.py`: lưu checkpoint tốt nhất trong quá trình huấn luyện và nạp lại checkpoint
- `src/utils.py`: cung cấp thiết bị tính toán, lưu bảng CSV và vẽ biểu đồ

Notebook `03_evaluation_and_inference.ipynb` sử dụng các hàm trong `evaluate.py` để nạp mô hình tốt nhất, dự đoán trên tập Test, tính chỉ số đánh giá, trực quan hóa lỗi và thử dự đoán một ảnh riêng lẻ.

Quy trình đánh giá không huấn luyện lại mô hình. Mục tiêu là kiểm tra khả năng tổng quát hóa của mô hình trên 10.000 ảnh Test không được dùng để cập nhật trọng số trong quá trình huấn luyện.

## 2. Vị trí tệp và cấu trúc đầu ra

Các tệp liên quan đến đánh giá được bố trí trong dự án như sau:

```text
project/
├── models/
│   └── best_model.pth
├── outputs/
│   ├── figures/
│   │   ├── 03_confusion_matrix_test.png
│   │   ├── confusion_matrix_test.png
│   │   ├── 03_misclassified.png
│   │   └── 03_prediction_example.png
│   └── tables/
│       ├── classification_report_test.csv
│       └── confusion_matrix_test.csv
├── notebooks/
│   └── 03_evaluation_and_inference.ipynb
└── src/
    ├── config.py
    ├── data.py
    ├── model.py
    ├── trainer.py
    ├── evaluate.py
    └── utils.py
```

`models/best_model.pth` là checkpoint được lưu trong quá trình huấn luyện. Các hình ảnh trực quan được lưu trong `outputs/figures/`, còn các bảng chỉ số được lưu trong `outputs/tables/`.

Tên đầu ra có thể được truyền vào hàm khi chạy Notebook; các tên trên là những tên được sử dụng trong quy trình đánh giá hiện tại.

## 3. Chuẩn bị môi trường đánh giá

Mở Notebook `03_evaluation_and_inference.ipynb` và nạp các thư viện cùng module của dự án:

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

import numpy as np
import matplotlib.pyplot as plt

from src import config, data, evaluate, utils
from src.trainer import load_trained_model

utils.set_seed(config.SEED)
device = utils.get_device()
print('Thiết bị đánh giá:', device)
```

Trong đoạn mã trên:

- `sys.path.insert(...)` thêm thư mục gốc dự án vào đường dẫn tìm kiếm module để Notebook có thể import các thành phần trong `src`
- `config` chứa cấu hình dùng chung
- `data` tạo DataLoader và đọc dữ liệu
- `evaluate` chứa các hàm dự đoán và đánh giá
- `utils` cung cấp các tiện ích như cố định seed, xác định thiết bị và lưu hình
- `utils.set_seed(config.SEED)` cố định seed theo cấu hình, hiện tại là `42`
- `utils.get_device()` chọn thiết bị tính toán khả dụng theo thứ tự CUDA, MPS rồi CPU

Việc cố định seed giúp các thao tác ngẫu nhiên trong môi trường có tính tái lập tốt hơn. Tuy nhiên, kết quả vẫn có thể khác nhau giữa các thiết bị hoặc phiên bản thư viện.

## 4. Nạp checkpoint mô hình tốt nhất

### 4.1. Cơ sở lựa chọn checkpoint

Trong `src/trainer.py`, lớp `Trainer` theo dõi `val_loss` sau mỗi epoch. Khi `val_loss` giảm đủ so với giá trị tốt nhất trước đó, mô hình được lưu bằng `save_checkpoint()` vào đường dẫn `config.BEST_MODEL_PATH`.

Checkpoint chứa các thông tin:

| Trường | Ý nghĩa |
|---|---|
| `model_state` | Trọng số của mô hình |
| `epoch` | Epoch tại thời điểm lưu |
| `val_loss` | Loss trên tập Validation |
| `val_acc` | Accuracy trên tập Validation |
| `class_names` | Danh sách tên lớp theo thứ tự cấu hình |

Việc chọn checkpoint dựa trên Validation giúp tránh lựa chọn mô hình bằng kết quả trên Test. Tập Test chỉ được sử dụng ở giai đoạn đánh giá cuối cùng.

### 4.2. Nạp mô hình trong Notebook

```python
model, checkpoint = load_trained_model(config.BEST_MODEL_PATH, device=device)
print('Epoch tốt nhất:', checkpoint['epoch'])
print('Val loss:', round(checkpoint['val_loss'], 4))
print('Val acc :', round(checkpoint['val_acc'], 4))
```

Hàm `load_trained_model()` thực hiện các công việc chính:

1. Đọc checkpoint từ `models/best_model.pth`
2. Tạo kiến trúc mới bằng `build_model(num_classes=...)`
3. Nạp trọng số từ `checkpoint["model_state"]`
4. Chuyển mô hình sang thiết bị đánh giá
5. Gọi `model.eval()` để chuyển sang chế độ đánh giá
6. Trả về mô hình và thông tin checkpoint

Kiến trúc được tạo khi nạp phải tương thích với kiến trúc đã dùng lúc huấn luyện. Trong dự án, kiến trúc đó là `FashionCNN` được định nghĩa trong `src/model.py`.

`model.eval()` rất quan trọng vì mô hình có các lớp Batch Normalization và Dropout. Ở chế độ đánh giá, Dropout không loại bỏ ngẫu nhiên các đặc trưng và Batch Normalization sử dụng thống kê đã tích lũy trong quá trình huấn luyện.

## 5. Chuẩn bị tập Test

Tập Test được tạo từ `data.get_dataloaders()` với tăng cường dữ liệu bị tắt:

```python
_, _, test_loader = data.get_dataloaders(use_augmentation=False)
```

Tập Test có 10.000 ảnh, mỗi lớp có 1.000 ảnh theo bộ Fashion-MNIST chuẩn. Dữ liệu Test không được dùng để cập nhật trọng số, lựa chọn epoch hoặc điều chỉnh siêu tham số.

Trong `data.py`, ảnh được chuyển đổi và chuẩn hóa theo cấu hình:

\[
x_{\text{norm}} = \frac{x/255 - 0.2860}{0.3530}
\]

Do đó, khi đánh giá toàn bộ tập Test thông qua `test_loader`, ảnh đã được chuẩn bị ở định dạng phù hợp với đầu vào CNN. Không thực hiện chuẩn hóa lần thứ hai trên các batch này.

Thiết lập `shuffle=False` cho Test giữ nguyên thứ tự các mẫu. Điều này hữu ích khi cần đối chiếu dự đoán với nhãn thật hoặc lấy lại ảnh cụ thể.

## 6. Thu thập nhãn thật và nhãn dự đoán

### 6.1. Hàm `collect_predictions()`

Hàm `collect_predictions(model, loader, device=None)` chạy mô hình trên toàn bộ DataLoader và trả về hai mảng NumPy:

- `y_true`: nhãn thật của các ảnh
- `y_pred`: nhãn mà mô hình dự đoán

Trong hàm, `@torch.no_grad()` tắt việc theo dõi gradient vì giai đoạn đánh giá không cập nhật trọng số. Mô hình được chuyển sang `eval()` và mỗi batch ảnh được đưa lên thiết bị tính toán.

Đầu ra của CNN là logits cho 10 lớp. Lệnh:

```python
outputs.argmax(dim=1)
```

chọn chỉ số lớp có logit lớn nhất cho từng ảnh. Chỉ số này được dùng làm nhãn dự đoán.

### 6.2. Thực hiện trong Notebook

```python
y_true, y_pred = evaluate.collect_predictions(model, test_loader, device)
results = evaluate.evaluate_classification(y_true, y_pred)
```

Đầu tiên, `collect_predictions()` tạo ra các nhãn để đối chiếu. Sau đó, `evaluate_classification()` sử dụng các nhãn này để tính Accuracy, báo cáo phân loại và Confusion Matrix.

Luồng xử lý tổng quát:

```text
Checkpoint tốt nhất
        │
        ▼
Nạp FashionCNN và trọng số
        │
        ▼
Tạo Test DataLoader (không augmentation)
        │
        ▼
Chạy dự đoán trên từng batch
        │
        ▼
Thu thập y_true và y_pred
        │
        ▼
Tính các chỉ số đánh giá
```

## 7. Các chỉ số đánh giá mô hình

Hàm `evaluate_classification()` sử dụng các hàm đánh giá từ `scikit-learn` để tính Accuracy, Precision, Recall, F1-score và Confusion Matrix.

### 7.1. Accuracy

Accuracy là tỷ lệ số ảnh được dự đoán đúng trên tổng số ảnh đánh giá:

\[
Accuracy = \frac{\text{Số dự đoán đúng}}{\text{Tổng số ảnh}}
\]

Chỉ số này thể hiện mức độ chính xác tổng thể của mô hình. Với Fashion-MNIST chuẩn, mỗi lớp có số lượng ảnh Test bằng nhau, vì vậy Accuracy là chỉ số tổng quan có ý nghĩa. Tuy nhiên, Accuracy không cho biết cụ thể lớp nào đang bị phân loại sai nhiều.

### 7.2. Precision

Precision của một lớp cho biết trong số các ảnh được mô hình dự đoán thuộc lớp đó, có bao nhiêu ảnh thực sự thuộc lớp đó:

\[
Precision = \frac{TP}{TP + FP}
\]

Trong đó, `TP` là số dự đoán đúng của lớp đang xét và `FP` là số ảnh thuộc lớp khác nhưng bị dự đoán nhầm thành lớp đang xét.

Precision thấp cho thấy mô hình thường gán nhầm ảnh của lớp khác vào lớp này.

### 7.3. Recall

Recall của một lớp cho biết trong số các ảnh thực sự thuộc lớp đó, mô hình nhận diện đúng được bao nhiêu ảnh:

\[
Recall = \frac{TP}{TP + FN}
\]

`FN` là số ảnh thực sự thuộc lớp đang xét nhưng mô hình dự đoán thành lớp khác. Recall thấp thể hiện mô hình bỏ sót nhiều ảnh của lớp đó.

### 7.4. F1-score

F1-score là trung bình điều hòa giữa Precision và Recall:

\[
F1 = 2 \times \frac{Precision \times Recall}{Precision + Recall}
\]

F1-score cao khi cả Precision và Recall đều cao. Chỉ số này hữu ích khi cần xem xét đồng thời khả năng nhận diện đúng và mức độ nhầm lẫn của một lớp.

### 7.5. Macro average và weighted average

- **Macro average**: tính chỉ số cho từng lớp rồi lấy trung bình cộng, mỗi lớp có trọng số như nhau
- **Weighted average**: tính trung bình có trọng số theo số lượng mẫu (`support`) của từng lớp

Trong tập Test Fashion-MNIST chuẩn, mỗi lớp có 1.000 ảnh nên Macro average và Weighted average thường có giá trị gần nhau.

### 7.6. Cách hàm đánh giá trả về kết quả

```python
accuracy = accuracy_score(y_true, y_pred)

report_text = classification_report(
    y_true,
    y_pred,
    target_names=config.CLASS_NAMES,
    digits=4
)

report = classification_report(
    y_true,
    y_pred,
    target_names=config.CLASS_NAMES,
    output_dict=True,
    zero_division=0
)

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(config.NUM_CLASSES))
)
```

Hàm trả về dictionary `results` gồm:

| Khóa | Nội dung |
|---|---|
| `accuracy` | Accuracy tổng thể |
| `report` | Báo cáo phân loại dạng dictionary |
| `report_text` | Báo cáo phân loại dạng văn bản |
| `confusion_matrix` | Ma trận nhầm lẫn 10 × 10 |

Tham số `digits=4` hiển thị các chỉ số đến 4 chữ số thập phân. `zero_division=0` quy định giá trị trả về bằng 0 khi một phép tính có mẫu số bằng 0.

## 8. Ma trận nhầm lẫn (Confusion Matrix)

Confusion Matrix thể hiện mối quan hệ giữa nhãn thật và nhãn dự đoán của mô hình. Trong ma trận được tạo bởi `evaluate.py`:

- Hàng biểu thị lớp thật
- Cột biểu thị lớp dự đoán
- Phần tử trên đường chéo chính biểu thị số ảnh được dự đoán đúng
- Các phần tử ngoài đường chéo biểu thị số ảnh bị phân loại nhầm

Ma trận được tạo theo thứ tự lớp từ 0 đến 9:

```python
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(config.NUM_CLASSES))
)
```

### 8.1. Vẽ ma trận số lượng tuyệt đối

```python
fig = utils.plot_confusion_matrix(
    results['confusion_matrix'],
    save_name='03_confusion_matrix_test'
)
plt.show()
```

Biểu đồ hiển thị số ảnh ở từng cặp lớp thật và lớp dự đoán. Những ô ngoài đường chéo có giá trị lớn cho biết cặp lớp thường bị nhầm lẫn.

### 8.2. Vẽ ma trận chuẩn hóa theo hàng

```python
fig = utils.plot_confusion_matrix(
    results['confusion_matrix'],
    normalize=True
)
plt.show()
```

Khi `normalize=True`, mỗi hàng được chia cho tổng số ảnh thật thuộc lớp đó. Giá trị thu được thể hiện tỷ lệ ảnh của lớp thật được dự đoán thành từng lớp.

Ma trận chuẩn hóa hỗ trợ so sánh tỷ lệ nhận diện giữa các lớp; ma trận số lượng tuyệt đối hỗ trợ xác định số trường hợp nhầm lẫn thực tế.

## 9. Lưu báo cáo và ma trận ra CSV

Sau khi tính toán các chỉ số, Notebook gọi:

```python
paths = evaluate.save_evaluation_results(results, prefix='test')
print(paths)
```

Hàm `save_evaluation_results()` tạo hai bảng:

### 9.1. Báo cáo phân loại

Tệp được lưu tại:

```text
outputs/tables/classification_report_test.csv
```

Các cột gồm:

| Cột | Ý nghĩa |
|---|---|
| `class` | Tên lớp hoặc dòng tổng hợp |
| `precision` | Precision |
| `recall` | Recall |
| `f1_score` | F1-score |
| `support` | Số lượng ảnh thật thuộc lớp |

Bảng chứa các dòng cho 10 lớp, `macro avg`, `weighted avg` và `accuracy`. Các chỉ số được làm tròn đến 4 chữ số thập phân trong bảng xuất.

### 9.2. Bảng Confusion Matrix

Tệp được lưu tại:

```text
outputs/tables/confusion_matrix_test.csv
```

Bảng có một cột `actual` thể hiện lớp thật và các cột `pred_<tên lớp>` thể hiện số ảnh được dự đoán vào từng lớp. Dữ liệu trong bảng lấy trực tiếp từ ma trận nhầm lẫn đã tính.

Các bảng được lưu thông qua `utils.save_table()`, sử dụng định dạng CSV mã hóa `utf-8-sig` để thuận tiện khi mở bằng Excel.

## 10. Trích xuất và trực quan hóa ảnh dự đoán sai

### 10.1. Hàm `get_misclassified()`

Hàm `get_misclassified(model, loader, device=None, max_samples=16)` tìm các ảnh mà nhãn dự đoán khác nhãn thật. Hàm trả về ba danh sách:

- `images`: các ảnh bị dự đoán sai
- `trues`: nhãn thật tương ứng
- `preds`: nhãn dự đoán tương ứng

Hàm đặt mô hình ở chế độ `eval()` và dùng `torch.no_grad()` vì không cần gradient. Tham số `max_samples=16` giới hạn số ảnh sai được lấy ra, tránh tạo một hình quá lớn.

### 10.2. Hiển thị ảnh sai trong Notebook

```python
images, trues, preds = evaluate.get_misclassified(
    model,
    test_loader,
    device,
    max_samples=16
)

titles = [
    f'T: {config.CLASS_NAMES[t]}\nP: {config.CLASS_NAMES[p]}'
    for t, p in zip(trues, preds)
]

print(f'Số ảnh sai lấy ra: {len(images)}')

fig = utils.plot_image_grid(
    images,
    titles,
    ncols=8,
    save_name='03_misclassified'
)
plt.show()
```

Trong tiêu đề mỗi ảnh:

- `T` là nhãn thật (True)
- `P` là nhãn dự đoán (Predicted)

Kết quả được lưu tại:

```text
outputs/figures/03_misclassified.png
```

Quan sát các ảnh sai giúp xác định các trường hợp khó phân biệt về hình dạng, ví dụ các loại áo có cấu trúc gần giống nhau. Đây là bước phân tích định tính bổ sung cho các chỉ số định lượng; không nên chỉ dựa vào một vài ảnh sai để kết luận về toàn bộ mô hình.

## 11. Dự đoán một ảnh riêng lẻ

### 11.1. Hàm `predict_single()`

Hàm `predict_single()` nhận một ảnh có kích thước `(28, 28)` hoặc `(1, 28, 28)` và trả về:

```text
(idx, name, probs)
```

Trong đó:

- `idx`: chỉ số lớp được dự đoán
- `name`: tên lớp tương ứng
- `probs`: vector xác suất gồm 10 phần tử, mỗi phần tử ứng với một lớp

Quy trình trong hàm:

1. Chuyển ảnh đầu vào thành tensor kiểu `float32`
2. Đưa ảnh về kích thước `(1, 28, 28)`
3. Nếu `already_normalized=False`, chuẩn hóa ảnh theo `MEAN` và `STD`
4. Thêm chiều batch để có dạng `(1, 1, 28, 28)`
5. Đưa ảnh lên thiết bị tính toán
6. Chuyển mô hình sang chế độ `eval()`
7. Tính logits và dùng `softmax` để chuyển thành phân phối xác suất
8. Chọn lớp có xác suất cao nhất và trả về kết quả

Tham số `already_normalized` giúp tránh chuẩn hóa hai lần. Nếu ảnh đã được chuẩn hóa đúng theo công thức của dự án, cần đặt tham số này thành `True`.

### 11.2. Ví dụ sử dụng trong Notebook

```python
X_train, y_train, X_test, y_test = data.load_raw_arrays()

i = np.random.randint(len(X_test))
image01 = X_test[i] / 255.0  # về khoảng [0, 1]

pred_idx, pred_name, probs = evaluate.predict_single(
    model,
    image01,
    device
)

print(f'Ảnh test thứ {i}')
print(f'Nhãn thật  : {config.CLASS_NAMES[y_test[i]]}')
print(f'Dự đoán    : {pred_name} (xác suất {probs[pred_idx]:.2%})')
```

Ở ví dụ này, ảnh được chia cho 255 để đưa pixel về khoảng `[0, 1]`. Vì `predict_single()` đang được gọi với `already_normalized=False`, hàm tiếp tục chuẩn hóa theo `MEAN` và `STD` bên trong.

Không truyền ảnh đã chuẩn hóa theo công thức đầy đủ vào hàm với mặc định `already_normalized=False`, vì thao tác đó sẽ gây chuẩn hóa hai lần.

### 11.3. Biểu đồ phân phối xác suất

```python
fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(config.CLASS_NAMES, probs, color='tab:blue')
ax.set_xticks(range(len(config.CLASS_NAMES)))
ax.set_xticklabels(config.CLASS_NAMES, rotation=30, ha='right')
ax.set_ylabel('Xác suất')
ax.set_title(f'Phân phối xác suất dự đoán - kết quả: {pred_name}')
fig.tight_layout()

utils.save_figure(fig, '03_prediction_example')
plt.show()
```

Biểu đồ hiển thị xác suất mà mô hình gán cho từng lớp. Lớp có xác suất lớn nhất là lớp được chọn làm kết quả dự đoán. Các xác suất này được tính từ logits bằng hàm `softmax`.

Hình được lưu tại:

```text
outputs/figures/03_prediction_example.png
```

Xác suất cao thể hiện mức độ ưu tiên của mô hình đối với lớp đó trong phân phối đầu ra, nhưng không tự động bảo đảm dự đoán chắc chắn đúng.

## 12. Kết quả đánh giá trong Notebook hiện tại

Notebook `03_evaluation_and_inference.ipynb` đã ghi nhận kết quả chạy như sau:

| Thông tin | Giá trị |
|---|---:|
| Thiết bị đánh giá | CUDA |
| Epoch tốt nhất được nạp | 15 |
| Validation Loss của checkpoint | 0.1793 |
| Validation Accuracy của checkpoint | 0.9377 |
| Số ảnh Test | 10.000 |
| Accuracy trên Test | 93.57% |

Báo cáo phân loại được ghi nhận:

| Lớp | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| T-shirt/top | 0.8758 | 0.9030 | 0.8892 | 1000 |
| Trouser | 0.9910 | 0.9950 | 0.9930 | 1000 |
| Pullover | 0.9409 | 0.8760 | 0.9073 | 1000 |
| Dress | 0.9072 | 0.9680 | 0.9366 | 1000 |
| Coat | 0.8912 | 0.9170 | 0.9039 | 1000 |
| Sandal | 0.9949 | 0.9740 | 0.9843 | 1000 |
| Shirt | 0.8381 | 0.7870 | 0.8118 | 1000 |
| Sneaker | 0.9495 | 0.9780 | 0.9635 | 1000 |
| Bag | 0.9930 | 0.9910 | 0.9920 | 1000 |
| Ankle boot | 0.9758 | 0.9680 | 0.9719 | 1000 |
| Macro average | 0.9358 | 0.9357 | 0.9354 | 10000 |
| Weighted average | 0.9358 | 0.9357 | 0.9354 | 10000 |

### 12.1. Nhận xét từ kết quả

Accuracy trên tập Test đạt **93.57%**, nghĩa là mô hình dự đoán đúng khoảng 9.357 trong tổng số 10.000 ảnh Test theo kết quả đã ghi trong Notebook.

Các lớp có F1-score cao trong lần chạy này gồm `Trouser` (0.9930), `Bag` (0.9920), `Sandal` (0.9843) và `Ankle boot` (0.9719). Ngược lại, `Shirt` có F1-score thấp nhất (0.8118), với Recall 0.7870. Điều này cho thấy mô hình còn gặp khó khăn trong việc nhận diện một số ảnh Shirt và có thể nhầm chúng với các lớp trang phục có hình dáng gần nhau.

`T-shirt/top`, `Pullover`, `Coat` và `Shirt` là những nhóm cần quan sát thêm qua Confusion Matrix và ảnh dự đoán sai. Việc phân tích trực quan giúp giải thích các lỗi, trong khi các chỉ số trên cung cấp căn cứ định lượng.

Kết quả ở phần này là kết quả của phiên chạy Notebook được đính kèm. Nếu huấn luyện lại, thay đổi môi trường hoặc checkpoint, các con số có thể thay đổi.

## 13. Trình tự thực hiện đánh giá hoàn chỉnh

Quy trình đánh giá được tổ chức theo thứ tự sau để bảo đảm các phần trong dự án liên kết logic:

1. Hoàn thành khám phá và xử lý dữ liệu trong `01_data_exploration.ipynb` bằng các hàm thuộc `src/data.py`
2. Huấn luyện mô hình CNN trong `02_model_training.ipynb` bằng `src/model.py` và `src/trainer.py`
3. Lưu checkpoint có `val_loss` tốt nhất tại `models/best_model.pth`
4. Mở `03_evaluation_and_inference.ipynb` và nạp checkpoint bằng `load_trained_model()`
5. Tạo `test_loader` không sử dụng Data Augmentation
6. Thu thập `y_true`, `y_pred` bằng `collect_predictions()`
7. Tính Accuracy, Precision, Recall, F1-score và Confusion Matrix bằng `evaluate_classification()`
8. Vẽ và lưu ma trận nhầm lẫn, xuất báo cáo và ma trận sang CSV
9. Lấy ảnh dự đoán sai để phân tích trực quan
10. Thử dự đoán một ảnh riêng lẻ và xem phân phối xác suất

Có thể tóm tắt luồng liên kết giữa các module như sau:

```text
data.py ──► DataLoader Test ──────────────┐
                                          │
model.py ──► Kiến trúc FashionCNN          │
                                          ▼
trainer.py ──► best_model.pth ──► Nạp model
                                          │
                                          ▼
                                  evaluate.py
                              ┌───────────┼───────────┐
                              ▼           ▼           ▼
                         Chỉ số       Confusion    Dự đoán
                        đánh giá       Matrix      ảnh riêng
                              │           │           │
                              └───────────┼───────────┘
                                          ▼
                                      utils.py
                              Lưu CSV và hình ảnh đầu ra
```

## 14. Kết luận

Giai đoạn Evaluation là bước kiểm tra mô hình CNN sau khi hoàn tất huấn luyện. Dựa trên checkpoint tốt nhất được lựa chọn từ tập Validation, chương trình đánh giá mô hình trên tập Test độc lập, tính các chỉ số tổng quan và theo từng lớp, đồng thời sử dụng Confusion Matrix để làm rõ các dạng nhầm lẫn.

Các hàm `collect_predictions()`, `evaluate_classification()`, `save_evaluation_results()`, `get_misclassified()` và `predict_single()` trong `src/evaluate.py` được Notebook `03_evaluation_and_inference.ipynb` phối hợp sử dụng. Kết quả được lưu thành bảng CSV và hình PNG trong thư mục `outputs/`, tạo cơ sở cho việc trình bày, phân tích và đối chiếu hiệu quả của mô hình.

Trong lần chạy được ghi nhận, mô hình đạt Accuracy 93.57% trên tập Test. Tuy nhiên, kết quả theo từng lớp cho thấy vẫn còn sự khác biệt về khả năng nhận diện, đặc biệt ở lớp `Shirt`. Vì vậy, cần kết hợp chỉ số tổng thể với phân tích Confusion Matrix và các ảnh dự đoán sai để đánh giá đầy đủ hơn.
