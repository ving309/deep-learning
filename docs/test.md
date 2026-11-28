# Test — Kiểm thử project

Tài liệu mô tả cách kiểm thử project **Big Cats Image Classification**: kiểm tra môi trường, kiểm tra từng module (`config`, `dataset`, `model`, `train`, `evaluate`, `utils`), kiểm thử tích hợp toàn bộ pipeline, kiểm tra trên tập test, và bảng **giá trị mong đợi** lấy từ lần chạy thực tế để đối chiếu.

Mục tiêu: trước khi train lâu (~10 phút/model) hoặc trước khi nộp bài, chạy một bộ kiểm tra nhanh để chắc chắn code không lỗi, dữ liệu đúng cấu trúc và kết quả đánh giá có thể lặp lại.

---

## 1. Các mức kiểm thử

| Mức | Kiểm tra gì | Thời gian | Khi nào chạy |
|---|---|---|---|
| 1. Môi trường | Python, PyTorch, torchvision, CUDA, thư viện phụ | vài giây | Lần đầu cài đặt, khi đổi máy |
| 2. Dữ liệu | Thư mục `data/`, số ảnh, nhãn, transform, DataLoader | ~10 giây | Sau khi chép dataset |
| 3. Unit test từng module | Từng hàm trong `src/` trả về đúng kiểu, đúng shape, đúng số tham số | ~1 phút | Mỗi lần sửa code trong `src/` |
| 4. Smoke test training | Train 1 epoch trên vài batch, kiểm tra loss giảm, checkpoint được lưu | ~1–2 phút | Trước khi train thật |
| 5. Kiểm tra trên tập test | Load checkpoint, đánh giá, so với kết quả đã ghi nhận | ~10 giây/model | Sau khi train, trước khi nộp |
| 6. Kiểm tra dự đoán 1 ảnh | Chạy `predict.py` trên ảnh có nhãn đã biết | vài giây | Khi demo |

---

## 2. Kiểm tra môi trường

### 2.1 Lệnh kiểm tra

```bash
python -c "import torch, torchvision; print('torch', torch.__version__); print('torchvision', torchvision.__version__); print('cuda', torch.cuda.is_available())"
python -c "import sklearn, matplotlib, seaborn, tqdm, pandas, tensorboard; print('OK')"
python src/config.py
```

### 2.2 Kết quả mong đợi

| Mục | Giá trị trên máy đã chạy | Điều kiện đạt |
|---|---|---|
| `torch.__version__` | 2.7.1+cu118 | ≥ 2.0 |
| `torchvision.__version__` | 0.22.1+cu118 | ≥ 0.13 (bắt buộc để dùng `weights="DEFAULT"`) |
| `torch.cuda.is_available()` | True | True nếu có GPU NVIDIA; False vẫn chạy được nhưng chậm |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU, 4.29 GB | — |
| Thư viện phụ | `OK` | Không có `ModuleNotFoundError` |
| `python src/config.py` | In bảng cấu hình, `Device : cuda` | Không lỗi |

> torchvision < 0.13 không có tham số `weights=`, khi đó `load_pretrained_model()` sẽ lỗi `TypeError: ... unexpected keyword argument 'weights'`.

---

## 3. Kiểm tra dữ liệu

### 3.1 Test case

| ID | Mô tả | Cách kiểm tra | Kết quả mong đợi |
|---|---|---|---|
| D1 | Thư mục train tồn tại, có đủ 4 class | `os.listdir(config.TRAIN_DIR)` | `['cheetah', 'leopard', 'lion', 'tiger']` |
| D2 | Thư mục test tồn tại, có đủ 4 class | `os.listdir(config.TEST_DIR)` | `['cheetah', 'leopard', 'lion', 'tiger']` |
| D3 | Số ảnh train | `len(train_dataset)` | 876 |
| D4 | Số ảnh test | `len(test_dataset)` | 114 |
| D5 | Ánh xạ nhãn | `train_dataset.class_to_idx` | `{'cheetah': 0, 'leopard': 1, 'lion': 2, 'tiger': 3}` |
| D6 | Nhãn khớp `config.CLASS_NAMES` | `train_dataset.classes == config.CLASS_NAMES` | True |
| D7 | Phân bố train | `get_class_distribution(train_dataset)` | cheetah 241, leopard 195, lion 237, tiger 203 |
| D8 | Phân bố test | `get_class_distribution(test_dataset)` | cheetah 24, leopard 30, lion 30, tiger 30 |
| D9 | Split train/val | `split_train_val(train_dataset, 0.2)` | 701 / 175 |
| D10 | Split lặp lại được | Chạy split 2 lần, so `indices` | Giống hệt nhau (seed 42) |
| D11 | Shape 1 batch train | `next(iter(loader))` | images `[32, 3, 224, 224]`, labels `[32]` |
| D12 | Kiểu dữ liệu | `images.dtype`, `labels.dtype` | `torch.float32`, `torch.int64` |
| D13 | Miền giá trị sau Normalize | `images.min()`, `images.max()` | xấp xỉ `[-2.118, 2.640]` |
| D14 | Số batch | `len(loader)` | train 22, val 6, test 4 |
| D15 | Test transform không ngẫu nhiên | Lấy `test_dataset[0]` 2 lần, so tensor | Giống hệt nhau |
| D16 | Train transform có ngẫu nhiên | Lấy `train_dataset[0]` 2 lần, so tensor | Khác nhau (do augmentation) |
| D17 | Báo lỗi khi thiếu dữ liệu | `create_datasets(train_dir="thu_muc_rong")` | `FileNotFoundError` có hướng dẫn |

### 3.2 Giải thích các giá trị

- **D13:** sau `Normalize`, pixel 0 thành `(0 − 0.485)/0.229 = −2.118` (kênh R), pixel 1 thành `(1 − 0.406)/0.225 = 2.640` (kênh B). Nếu thấy miền `[0, 1]` là **quên Normalize**; nếu thấy `[0, 255]` là **quên ToTensor**.
- **D14:** `ceil(701/32) = 22`, `ceil(175/32) = 6`, `ceil(114/32) = 4`.
- **D16:** đây là kiểm tra để phát hiện lỗi **tập validation bị augmentation** (xem `data.md` §5.2). Lấy cùng một phần tử của `val_subset` 2 lần: nếu 2 tensor khác nhau thì val đang dùng train transform.

```python
v1, _ = val_subset[0]
v2, _ = val_subset[0]
print(torch.equal(v1, v2))   # Code hiện tại: False  → val bị augmentation (lỗi)
                             # Sau khi sửa:   True
```

---

## 4. Unit test từng module

### 4.1 `config.py`

| ID | Kiểm tra | Mong đợi |
|---|---|---|
| C1 | `config.NUM_CLASSES` | 4 |
| C2 | `config.NUM_CLASSES == len(config.CLASS_NAMES)` | True |
| C3 | `config.MODEL_NAME in config.SUPPORTED_MODELS` | True |
| C4 | `config.BASE_DIR` trỏ đúng thư mục gốc project | Chứa `src/`, `main.py` |
| C5 | `config.NUM_WORKERS` trên Windows | 0 |
| C6 | `len(config.IMAGENET_MEAN) == len(config.IMAGENET_STD) == 3` | True |

### 4.2 `model.py`

**Số tham số mong đợi** (lấy từ output thực tế của Notebook 1, 2, 3):

| ID | Model | Chế độ | Total | Trainable | Frozen |
|---|---|---|---|---|---|
| M1 | ResNet50 (gốc, 1000 class) | chưa freeze | 25,557,032 | 25,557,032 | 0 |
| M2 | VGG16 (gốc) | chưa freeze | 138,357,544 | 138,357,544 | 0 |
| M3 | DenseNet121 (gốc) | chưa freeze | 7,978,856 | 7,978,856 | 0 |
| M4 | ResNet50, 4 class | Feature Extraction | 23,516,228 | 8,196 | 23,508,032 |
| M5 | ResNet50, 4 class | Fine-tuning (2 layer) | 23,516,228 | 22,071,300 | 1,444,928 |
| M6 | VGG16, 4 class | Feature Extraction | 134,276,932 | 16,388 | 134,260,544 |
| M7 | DenseNet121, 4 class | Feature Extraction | 6,957,956 | 4,100 | 6,953,856 |

**Kiểm tra lớp phân loại:**

| ID | Kiểm tra | Mong đợi |
|---|---|---|
| M8 | `resnet.fc` sau `replace_classifier` | `Linear(in_features=2048, out_features=4)` |
| M9 | `vgg.classifier[6]` sau `replace_classifier` | `Linear(in_features=4096, out_features=4)` |
| M10 | `densenet.classifier` sau `replace_classifier` | `Linear(in_features=1024, out_features=4)` |
| M11 | Output shape với input `[2, 3, 224, 224]` | `[2, 4]` cho cả 3 model |
| M12 | FE: chỉ lớp cuối có `requires_grad=True` | Tên các tham số trainable chỉ gồm `fc.*` / `classifier.6.*` / `classifier.*` |
| M13 | FT ResNet50: các tham số trainable | Chỉ gồm `layer3.*`, `layer4.*`, `fc.*` |
| M14 | Tên model sai | `load_pretrained_model("alexnet")` báo `ValueError` |
| M15 | Model nằm đúng device | `next(model.parameters()).device.type == config.DEVICE.type` |

**Cách tính kiểm tra tay** (để giải thích khi thuyết trình):

```
ResNet50 fc mới    = 2048 × 4 + 4 = 8,196
VGG16 classifier[6]= 4096 × 4 + 4 = 16,388
DenseNet121 cls    = 1024 × 4 + 4 = 4,100
ResNet50 total     = 25,557,032 − (2048×1000 + 1000) + 8,196 = 23,516,228
```

> Kiểm tra M1–M7 nên dùng `weights=None` để khỏi tải weights (số tham số không phụ thuộc vào weights).

### 4.3 `train.py` — `EarlyStopping`

Kiểm tra bằng một chuỗi `val_acc` giả, không cần train.

| ID | Chuỗi val_acc đưa vào (patience = 3) | Mong đợi |
|---|---|---|
| E1 | 70, 75, 80, 85 | Không dừng, `counter = 0`, `best = 85` |
| E2 | 80, 79, 78, 77 | Dừng ở lần gọi thứ 4 (`counter = 3`) |
| E3 | 80, 80, 80, 80 | Dừng ở lần gọi thứ 4: bằng best **không** tính là cải thiện |
| E4 | 80, 79, 81, 80, 79, 78 | `counter` reset khi gặp 81; dừng ở lần gọi thứ 6 |
| E5 | `min_delta = 1.0`: 80, 80.5, 80.9, 81.0 | Dừng ở lần gọi thứ 4 (tăng < 1.0 không tính) |
| E6 | `mode='min'` (theo dõi loss): 0.9, 0.8, 0.85, 0.86, 0.87 | Dừng ở lần gọi thứ 5 |

**Kiểm tra với log thật** (patience = 5): đưa chuỗi val_acc của ResNet50 FE vào, phải dừng đúng ở epoch 15.

```python
fe_val = [72.00, 74.86, 78.86, 77.14, 78.86, 80.00, 80.00, 74.86,
          79.43, 81.14, 79.43, 80.57, 81.14, 81.14, 77.14]
es = EarlyStopping(patience=5, verbose=False)
stop_epoch = next(i + 1 for i, v in enumerate(fe_val) if es(v))
assert stop_epoch == 15
assert es.best_score == 81.14
```

Tương tự cho các thí nghiệm khác (mong đợi lấy từ `training.md` §7):

| Thí nghiệm | Epoch dừng mong đợi | Best val acc |
|---|---|---|
| ResNet50 FE | 15 | 81.14 |
| ResNet50 FT | 14 | 90.29 |
| VGG16 FE | 17 | 82.86 |
| DenseNet121 FE | 16 | 85.14 |

### 4.4 `train.py` — `train_one_epoch` / `validate`

| ID | Kiểm tra | Mong đợi |
|---|---|---|
| T1 | `train_one_epoch` trả về tuple 2 số | `(loss: float, acc: float)` |
| T2 | Accuracy nằm trong khoảng | `0 ≤ acc ≤ 100` |
| T3 | Loss ban đầu với model chưa train | xấp xỉ `ln(4) = 1.386` (thực tế epoch 1: 1.17–1.19) |
| T4 | `validate` không thay đổi trọng số | So `state_dict` trước và sau: giống hệt |
| T5 | `train_one_epoch` có thay đổi trọng số trainable | Trọng số `fc` khác trước |
| T6 | FE: trọng số backbone không đổi sau 1 epoch | `conv1.weight` giống hệt trước |
| T7 | FE: BatchNorm running stats | **Bị thay đổi** với code hiện tại (xem `model.md` §4.1) |
| T8 | Optimizer chỉ chứa tham số trainable | Số tham số trong `optimizer.param_groups` = số trainable |

T7 dùng để phát hiện hạn chế đã biết: `requires_grad=False` không ngăn `running_mean` của BatchNorm cập nhật khi `model.train()`.

```python
before = model.bn1.running_mean.clone()
train_one_epoch(model, small_loader, criterion, optimizer)
print(torch.equal(before, model.bn1.running_mean))  # Code hiện tại: False
```

### 4.5 `utils.py`

| ID | Kiểm tra | Mong đợi |
|---|---|---|
| U1 | `set_seed(42)` rồi `torch.rand(3)` hai lần (mỗi lần set seed lại) | Giống hệt nhau |
| U2 | `count_parameters(model)` | Khớp bảng M1–M7 |
| U3 | `save_checkpoint` tạo file | File tồn tại, có đủ khóa `model_state_dict`, `optimizer_state_dict`, `epoch`, `val_acc`, `model_name`, `num_classes` |
| U4 | `load_checkpoint` khôi phục đúng trọng số | Output của model mới load = model gốc trên cùng input |
| U5 | `load_checkpoint` với đường dẫn không tồn tại | Trả về `None`, in cảnh báo, không crash |
| U6 | `plot_training_history` với `save_path` | Tạo file `.png` |
| U7 | `plot_confusion_matrix` với `save_path` | Tạo file `.png` |
| U8 | `ensure_dirs()` | Tạo `models/`, `outputs/`, `outputs/tensorboard_logs/` |
| U9 | `model_name` trong checkpoint VGG16 | Code hiện tại ghi `"resnet50"` (lỗi đã biết); mong đợi đúng là `"vgg16"` |

### 4.6 `evaluate.py`

| ID | Kiểm tra | Mong đợi |
|---|---|---|
| V1 | `evaluate` trả về | `(y_true, y_pred, acc)`, `len(y_true) == len(y_pred) == 114` |
| V2 | Model ở chế độ eval | `model.training == False` sau khi gọi |
| V3 | Chạy 2 lần trên cùng checkpoint | Accuracy giống hệt nhau |
| V4 | `generate_report` | Chuỗi chứa đủ 4 tên class, `accuracy`, `macro avg`, `weighted avg` |
| V5 | Tổng confusion matrix | `cm.sum() == 114`; tổng mỗi hàng = support (24, 30, 30, 30) |
| V6 | Đường chéo confusion matrix | `trace(cm) / 114 × 100 == acc` |

---

## 5. Smoke test — chạy thử pipeline trong 1–2 phút

Mục đích: phát hiện lỗi ở bất kỳ bước nào **trước khi** train thật 10 phút.

```bash
python main.py --mode train --model resnet50 --freeze --epochs 1 --batch_size 8
python main.py --mode eval  --model resnet50
```

| Bước | Dấu hiệu chạy đúng |
|---|---|
| In cấu hình | `Num Epochs (max) : 1`, `Batch Size : 8`, `Freeze Backbone : True` |
| Tạo dataset | `Train dataset: 876 images`, `Test dataset : 114 images` |
| Split | `701` / `175` |
| DataLoader | `Train batches : 88` (`ceil(701/8)`), `Val batches : 22`, `Test batches : 15` |
| Khởi tạo model | `Replaced ResNet50 fc layer: 2048 -> 4`, `Backbone FROZEN` |
| Train 1 epoch | Có dòng `Train Loss: ... | Train Acc: ...`, loss < 1.386 |
| Checkpoint | `★ New best model saved!`, file `models/best_model.pth` tồn tại |
| Kết thúc | `✅ Đã chạy hết 1 epochs` |
| Biểu đồ | `outputs/training_history.png` được tạo |
| Eval | In classification report, tạo `outputs/confusion_matrix.png` |

> Smoke test ghi đè `models/best_model.pth`. Nếu đang giữ checkpoint thật ở file này, hãy đổi tên trước khi chạy.

---

## 6. Kiểm tra trên tập test (đối chiếu kết quả)

### 6.1 Quy trình

1. Load checkpoint đúng kiến trúc.
2. Chạy `evaluate()` trên `dataloaders['test']` (114 ảnh, test transform).
3. So accuracy và confusion matrix với bảng mong đợi bên dưới.

```python
import os
from src import config
from src.model import get_model
from src.utils import load_checkpoint
from src.evaluate import evaluate

cases = [
    ("resnet50",    "best_model_fe.pth",          86.84),
    ("resnet50",    "best_model_ft.pth",          94.74),
    ("vgg16",       "best_model_vgg16.pth",       87.72),
    ("densenet121", "best_model_densenet121.pth", 90.35),
]
for name, ckpt, expected in cases:
    m = get_model(name, num_classes=config.NUM_CLASSES, freeze=True, weights=None)
    load_checkpoint(m, path=os.path.join(config.MODELS_DIR, ckpt))
    _, _, acc = evaluate(m, dataloaders["test"])
    status = "PASS" if abs(acc - expected) < 0.01 else "FAIL"
    print(f"{status}  {name:<12} {ckpt:<28} {acc:.2f}% (mong đợi {expected}%)")
```

### 6.2 Kết quả mong đợi

| ID | Checkpoint | Epoch lưu | Val acc lưu | Test acc mong đợi | Số ảnh đúng |
|---|---|---|---|---|---|
| R1 | `best_model_fe.pth` (ResNet50 FE) | 10 | 81.1429 | 86.84% | 99/114 |
| R2 | `best_model_ft.pth` (ResNet50 FT) | 9 | 90.2857 | 94.74% | 108/114 |
| R3 | `best_model_vgg16.pth` | 12 | 82.8571 | 87.72% | 100/114 |
| R4 | `best_model_densenet121.pth` | 11 | 85.1429 | 90.35% | 103/114 |

Confusion matrix mong đợi (hàng = thật, cột = dự đoán, thứ tự cheetah, leopard, lion, tiger):

```
R1 ResNet50 FE          R3 VGG16 FE             R4 DenseNet121 FE
[[19  3  2  0]          [[20  1  3  0]          [[23  1  0  0]
 [ 2 26  1  1]           [ 2 25  2  1]           [ 1 28  0  1]
 [ 3  1 25  1]           [ 3  0 25  2]           [ 3  2 25  0]
 [ 0  0  1 29]]          [ 0  0  0 30]]          [ 1  1  1 27]]
```

R2 (ResNet50 FT) chưa có confusion matrix vì Notebook 2 chỉ gọi `evaluate()`; chạy `generate_report(ft_y_true, ft_y_pred)` để có (xem `evaluation.md` §3.2).

### 6.3 Nếu kết quả lệch

| Hiện tượng | Nguyên nhân có thể | Cách xử lý |
|---|---|---|
| Lệch đúng 0 | — | PASS |
| Lệch vài phần trăm | Đã train lại (checkpoint mới), hoặc GPU non-deterministic | Kiểm tra `epoch`, `val_acc` in ra khi load có khớp cột "Epoch lưu" không |
| Accuracy ~25% | Load sai checkpoint / không load được, model đang là trọng số ngẫu nhiên | Kiểm tra log `[Checkpoint] Model loaded from` |
| `Error(s) in loading state_dict` | Sai tên kiến trúc so với checkpoint | Dùng đúng cặp model ↔ file trong bảng 6.2 |
| Tổng confusion matrix ≠ 114 | Thư mục test bị thêm/bớt ảnh | Chạy lại kiểm tra D4, D8 |

---

## 7. Kiểm tra dự đoán một ảnh

Dùng `predict.py` (code trong `demo.md` §6) với các ảnh lấy từ `data/test/` (đã biết nhãn đúng).

| ID | Ảnh đầu vào | Mong đợi |
|---|---|---|
| P1 | Một ảnh trong `data/test/tiger/` | Nhãn `tiger` (tiger là class model nhận đúng nhiều nhất) |
| P2 | Một ảnh trong `data/test/cheetah/` | Nhãn `cheetah` |
| P3 | Tổng 4 xác suất | = 100% (± sai số làm tròn) |
| P4 | Chạy 2 lần cùng ảnh | Kết quả giống hệt (test transform không ngẫu nhiên, model ở `eval()`) |
| P5 | Ảnh PNG có kênh alpha (RGBA) | Không lỗi (code dùng `.convert("RGB")`) |
| P6 | Ảnh xám (1 kênh) | Không lỗi (cũng nhờ `.convert("RGB")`) |
| P7 | Đường dẫn ảnh không tồn tại | `FileNotFoundError` |
| P8 | Checkpoint không tồn tại | `FileNotFoundError: Không tìm thấy checkpoint` |
| P9 | Ảnh không phải mèo lớn (ví dụ mèo nhà) | Vẫn ra 1 trong 4 nhãn, xác suất cao nhất thường thấp hơn bình thường; đây là giới hạn của model 4 class, không phải lỗi |

---

## 8. File `test_project.py`

Project đã có sẵn file `test_project.py` ở thư mục gốc để kiểm tra nhanh. Chạy:

```bash
python test_project.py
```

Có thể bổ sung các test case ở mục 3–7 vào file này, hoặc tách thành bộ test dùng `pytest`:

```
tests/
├── test_config.py      # C1–C6
├── test_dataset.py     # D1–D17
├── test_model.py       # M1–M15
├── test_train.py       # E1–E6, T1–T8
├── test_utils.py       # U1–U9
└── test_evaluate.py    # V1–V6, R1–R4
```

```bash
pip install pytest
pytest tests/ -v
```

Ví dụ một file test hoàn chỉnh cho model (chạy được ngay, không cần dữ liệu, không cần tải weights):

```python
# tests/test_model.py
import os, sys
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.model import get_model, load_pretrained_model


def count(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


@pytest.mark.parametrize("name, freeze, total, trainable", [
    ("resnet50",    True,  23_516_228,      8_196),
    ("resnet50",    False, 23_516_228, 22_071_300),
    ("vgg16",       True,  134_276_932,    16_388),
    ("densenet121", True,  6_957_956,       4_100),
])
def test_param_counts(name, freeze, total, trainable):
    m = get_model(name, num_classes=4, freeze=freeze, weights=None)
    assert count(m) == (total, trainable)


@pytest.mark.parametrize("name", ["resnet50", "vgg16", "densenet121"])
def test_output_shape(name):
    m = get_model(name, num_classes=4, freeze=True, weights=None).eval()
    device = next(m.parameters()).device
    with torch.no_grad():
        out = m(torch.randn(2, 3, 224, 224, device=device))
    assert out.shape == (2, 4)


def test_finetune_only_last_groups():
    m = get_model("resnet50", num_classes=4, freeze=False, weights=None)
    names = {n.split(".")[0] for n, p in m.named_parameters() if p.requires_grad}
    assert names == {"layer3", "layer4", "fc"}


def test_unknown_model():
    with pytest.raises(ValueError):
        load_pretrained_model("alexnet", weights=None)
```

```python
# tests/test_train.py
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.train import EarlyStopping


def run(values, **kw):
    es = EarlyStopping(verbose=False, **kw)
    for i, v in enumerate(values, 1):
        if es(v):
            return i, es
    return None, es


def test_no_stop_when_improving():
    stop, es = run([70, 75, 80, 85], patience=3)
    assert stop is None and es.counter == 0 and es.best_score == 85


def test_equal_is_not_improvement():
    stop, _ = run([80, 80, 80, 80], patience=3)
    assert stop == 4


def test_real_logs():
    logs = {
        "resnet50_fe": ([72.00, 74.86, 78.86, 77.14, 78.86, 80.00, 80.00, 74.86,
                         79.43, 81.14, 79.43, 80.57, 81.14, 81.14, 77.14], 15, 81.14),
        "resnet50_ft": ([79.43, 84.57, 84.57, 86.86, 85.14, 86.29, 86.86, 87.43,
                         90.29, 89.14, 85.71, 89.14, 88.57, 86.86], 14, 90.29),
        "vgg16_fe":    ([76.57, 79.43, 78.86, 72.57, 78.29, 76.00, 80.57, 80.57,
                         82.29, 80.00, 80.57, 82.86, 81.14, 78.29, 82.29, 80.57,
                         80.00], 17, 82.86),
        "densenet_fe": ([68.57, 72.57, 74.86, 76.00, 79.43, 79.43, 77.14, 74.86,
                         79.43, 81.71, 85.14, 80.57, 83.43, 81.14, 80.00, 82.29],
                        16, 85.14),
    }
    for name, (vals, expected_stop, expected_best) in logs.items():
        stop, es = run(vals, patience=5)
        assert stop == expected_stop, name
        assert es.best_score == expected_best, name
```

Kết quả mong đợi khi chạy: tất cả test `PASSED`.

---

## 9. Tổng hợp test case liên quan đến lỗi đã biết

Các test dưới đây **cố ý** để lộ hạn chế của code hiện tại. Với code hiện tại chúng cho kết quả "lỗi"; sau khi sửa theo hướng dẫn, chúng phải đổi sang kết quả đúng.

| Test | Code hiện tại | Sau khi sửa | Tài liệu sửa |
|---|---|---|---|
| D16 (val lấy 2 lần giống nhau?) | False | True | `data.md` §5.2 |
| T7 (BN running stats không đổi ở FE?) | False | True | `model.md` §4.1 |
| U9 (`model_name` trong checkpoint VGG16) | `"resnet50"` | `"vgg16"` | `training.md` §4 |
| TensorBoard: mỗi thí nghiệm một run riêng | Không (chung 1 thư mục) | Có | `training.md` §5.3 |

---

## 10. Checklist trước khi nộp bài

- [ ] Kiểm tra môi trường (mục 2) không lỗi
- [ ] D3, D4: đúng 876 ảnh train, 114 ảnh test
- [ ] M4–M7: số tham số trainable đúng như bảng
- [ ] Smoke test (mục 5) chạy hết không lỗi
- [ ] Đủ 4 checkpoint trong `models/`
- [ ] R1–R4: test accuracy khớp bảng 6.2
- [ ] `outputs/` có đủ biểu đồ history, confusion matrix, so sánh model
- [ ] TensorBoard mở được, có đường Loss và Accuracy
- [ ] `predict.py` dự đoán đúng ít nhất một ảnh mỗi class
- [ ] Bảng so sánh trong Notebook 3 đã sửa dòng ResNet50 (không còn "-" / "No")
