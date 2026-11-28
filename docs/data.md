# Data — Dữ liệu và tiền xử lý

Tài liệu mô tả bộ dữ liệu Big Cats, cách tổ chức thư mục, kết quả EDA, pipeline tiền xử lý/augmentation và cách chia train/val/test. Code tương ứng nằm trong `src/dataset.py`, kết quả chạy lấy từ `notebooks/01_data_exploration.ipynb`.

---

## 1. Bài toán

Phân loại ảnh **4 loài mèo lớn** (bài toán multi-class classification, mỗi ảnh đúng 1 nhãn):

| Label (index) | Class | Đặc điểm nhận dạng chính |
|---|---|---|
| 0 | `cheetah` (báo săn) | Đốm đen tròn đặc, thân mảnh, vệt "nước mắt" đen từ mắt xuống mép |
| 1 | `leopard` (báo hoa mai) | Đốm dạng hoa hồng (rosette) rỗng giữa, thân chắc hơn |
| 2 | `lion` (sư tử) | Lông vàng trơn không hoa văn, con đực có bờm |
| 3 | `tiger` (hổ) | Vằn sọc đen trên nền cam |

Thứ tự index do `ImageFolder` gán **theo thứ tự alphabet của tên thư mục**, trùng với `config.CLASS_NAMES`:

```
{'cheetah': 0, 'leopard': 1, 'lion': 2, 'tiger': 3}
```

> ⚠️ Nếu đổi tên thư mục hoặc thêm class, phải cập nhật `CLASS_NAMES` trong `config.py` cho khớp, nếu không tên class in ra trong report sẽ bị lệch.

---

## 2. Cấu trúc thư mục dữ liệu

```
data/
├── train/
│   ├── cheetah/
│   ├── leopard/
│   ├── lion/
│   └── tiger/
└── test/
    ├── cheetah/
    ├── leopard/
    ├── lion/
    └── tiger/
```

Hàm `create_datasets()` kiểm tra trước khi tạo dataset: nó duyệt `os.walk` để đếm file có đuôi hợp lệ (`.jpg .jpeg .png .ppm .bmp .pgm .tif .tiff .webp`). Nếu train hoặc test có 0 ảnh thì báo `FileNotFoundError` kèm hướng dẫn đặt dữ liệu đúng cấu trúc, tránh lỗi khó hiểu từ `ImageFolder`.

---

## 3. Thống kê dữ liệu (EDA)

### 3.1 Số lượng ảnh

| Class | Train | Test |
|---|---|---|
| cheetah | 241 | 24 |
| leopard | 195 | 30 |
| lion | 237 | 30 |
| tiger | 203 | 30 |
| **Tổng** | **876** | **114** |

Hình: `outputs/class_distribution.png`

### 3.2 Độ cân bằng

Tỉ lệ lớn nhất / nhỏ nhất trên tập train:

```
241 / 195 = 1.24  < 1.5  → CÂN BẰNG
```

Ngưỡng 1.5 được dùng trong notebook làm quy ước. Với mức chênh 1.24, không cần dùng class weights hay oversampling. Tập test cũng gần cân bằng (cheetah ít hơn một chút: 24 so với 30).

### 3.3 Nhận xét về quy mô

- Dataset **nhỏ** (876 ảnh train, ~220 ảnh/class). Train một CNN từ đầu với lượng dữ liệu này sẽ overfit nặng → đây là lý do dùng **Transfer Learning** từ ImageNet.
- ImageNet đã có sẵn các class `cheetah`, `leopard`, `lion`, `tiger` → features học từ ImageNet rất phù hợp với domain này.
- Tập test chỉ 114 ảnh → **mỗi ảnh tương đương ~0.88% accuracy**. Hai model chênh nhau dưới ~1% thực chất chỉ khác nhau 1 ảnh, cần lưu ý khi so sánh.

### 3.4 Ảnh mẫu

`show_sample_images()` lấy `num_images` ảnh đầu tiên, **denormalize** (`img * std + mean`, rồi `clip` về [0, 1]) để hiển thị đúng màu. Hình: `outputs/sample_images.png`.

> Lưu ý: vì `ImageFolder` sắp xếp file theo class, 8 ảnh đầu tiên đều thuộc class `cheetah`. Muốn xem đủ 4 loài nên lấy index ngẫu nhiên.

---

## 4. Tiền xử lý & Data Augmentation

### 4.1 Pipeline cho tập train — `get_train_transforms()`

```python
transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
```

| Bước | Tác dụng | Lý do chọn |
|---|---|---|
| `Resize((224,224))` | Đưa mọi ảnh về 224×224 | Kích thước chuẩn đầu vào của các model pre-trained trên ImageNet |
| `RandomHorizontalFlip(0.5)` | Lật ngang 50% số ảnh | Con vật quay trái hay phải vẫn là cùng loài |
| `RandomRotation(15)` | Xoay ngẫu nhiên trong khoảng [-15°, 15°] | Mô phỏng góc chụp nghiêng; giới hạn 15° để không làm méo ảnh |
| `ColorJitter` | Thay đổi độ sáng/tương phản/bão hòa ±20%, hue ±0.1 | Mô phỏng điều kiện ánh sáng khác nhau |
| `ToTensor()` | PIL → Tensor `[C,H,W]`, giá trị [0,1] | Định dạng PyTorch yêu cầu |
| `Normalize(...)` | Chuẩn hóa theo mean/std của ImageNet | Bắt buộc để khớp phân phối dữ liệu model đã học |

> ⚠️ `hue=0.1` có thể làm lệch màu lông (vàng → hơi xanh/đỏ). Với bài toán mà **màu lông** là đặc trưng quan trọng (lion vàng trơn và tiger cam), nên cân nhắc giảm hue xuống 0.02–0.05.

### 4.2 Pipeline cho tập test — `get_test_transforms()`

```python
transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])
```

Không augmentation, để kết quả đánh giá **ổn định và lặp lại được**.

### 4.3 Vì sao phải dùng mean/std của ImageNet?

Các model pre-trained được train trên ảnh ImageNet đã chuẩn hóa bằng đúng bộ mean/std này. Nếu đưa vào ảnh chuẩn hóa khác, phân phối đầu vào lệch đi và các feature học được sẽ kém hiệu quả.

Sau khi chuẩn hóa, giá trị pixel nằm trong khoảng xấp xỉ:

```
min = (0 - 0.485) / 0.229 = -2.118
max = (1 - 0.406) / 0.225 =  2.640
```

Kết quả kiểm tra batch thực tế trong Notebook 1 cho đúng `Value range: [-2.118, 2.640]` → pipeline hoạt động đúng.

---

## 5. Chia train / validation / test

### 5.1 Cách chia

```python
train_subset, val_subset = split_train_val(train_dataset, val_ratio=0.2)
```

- Dùng `torch.utils.data.random_split` với `Generator().manual_seed(42)`.
- Seed cố định → **Notebook 2 và Notebook 3 có cùng một split**, so sánh giữa các model là công bằng.

| Tập | Số ảnh | Nguồn | Dùng để |
|---|---|---|---|
| Train | 701 | 80% của `data/train` | Cập nhật trọng số |
| Validation | 175 | 20% của `data/train` | Chọn best checkpoint + early stopping |
| Test | 114 | `data/test` | Đánh giá cuối cùng, không tham gia vào quá trình train |

### 5.2 ⚠️ Hạn chế: tập validation đang bị augmentation

`random_split` chỉ chia **index**, còn transform vẫn là của `train_dataset` gốc, tức là `get_train_transforms()`. Do đó ảnh validation **cũng bị lật/xoay/đổi màu ngẫu nhiên** mỗi lần đánh giá. Hậu quả:

- `val_acc` dao động nhiều giữa các epoch (xem log trong [training.md](training.md)).
- `val_acc` thường **thấp hơn** `test_acc` (ví dụ ResNet50 FE: val 81.14% nhưng test 86.84%).
- Early stopping và việc chọn best checkpoint dựa trên một tín hiệu bị nhiễu.

**Cách sửa đề xuất:** tạo thêm một `ImageFolder` dùng test transforms, rồi dùng chung index của split:

```python
from torch.utils.data import Subset

train_full = datasets.ImageFolder(TRAIN_DIR, transform=get_train_transforms())
val_full   = datasets.ImageFolder(TRAIN_DIR, transform=get_test_transforms())

train_idx, val_idx = random_split(range(len(train_full)), [701, 175],
                                  generator=torch.Generator().manual_seed(42))
train_subset = Subset(train_full, train_idx.indices)
val_subset   = Subset(val_full,   val_idx.indices)
```

### 5.3 Lưu ý thêm

- `random_split` **không chia theo tỉ lệ class (stratify)**. Với dataset gần cân bằng thì ảnh hưởng nhỏ, nhưng có thể dùng `sklearn.model_selection.train_test_split(..., stratify=targets)` để chắc chắn mỗi class đều có đúng 20% trong val.

---

## 6. DataLoader

```python
dataloaders = create_dataloaders(train_subset, val_subset, test_dataset, batch_size=32)
```

| Loader | Batch size | Số batch | `shuffle` |
|---|---|---|---|
| train | 32 | 22 (701/32, batch cuối 29 ảnh) | True |
| val | 32 | 6 | False |
| test | 32 | 4 | False |

Các tham số khác:

- `num_workers = config.NUM_WORKERS` (0 trên Windows).
- `pin_memory=True`: tăng tốc copy CPU → GPU. Nếu chạy CPU thì PyTorch sẽ cảnh báo nhưng vẫn chạy được.

Kiểm tra 1 batch train:

```
Images shape : torch.Size([32, 3, 224, 224])  (B, C, H, W)
Labels shape : torch.Size([32])
Image dtype  : torch.float32
Value range  : [-2.118, 2.640]
Labels[:8]   : [3, 1, 2, 2, 2, 0, 0, 2]   ← đã được shuffle, lẫn các class
```

---

## 7. Hàm `get_class_distribution()`

Hàm hoạt động với cả 2 loại dataset:

- `ImageFolder` → đọc trực tiếp `dataset.targets`.
- `Subset` (sau khi split) → lấy `dataset.dataset.targets[i] for i in dataset.indices`.

Nhờ vậy có thể gọi lên `val_subset` để kiểm tra phân bố class của tập validation sau khi chia.
