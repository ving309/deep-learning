# Design — Thiết kế hệ thống phân loại Big Cats

Tài liệu mô tả **thiết kế** của project Lab 2: kiến trúc tổng thể, luồng dữ liệu, thiết kế từng module và giao diện hàm, thiết kế mô hình, huấn luyện, thí nghiệm, đánh giá, lưu trữ, cấu hình, các quyết định thiết kế và điểm cần cải thiện. Có **bảng training loss và accuracy** của cả 4 thí nghiệm.

Phần định nghĩa bài toán (What, Why, When, Where, Which, How) nằm trong `lab2.md`.

---

## 1. Mục tiêu thiết kế

| # | Mục tiêu | Cách đáp ứng trong thiết kế |
|---|---|---|
| 1 | Dùng lại model pre-trained cho bài toán 4 class | Hàm `get_model()` load weights ImageNet và thay lớp phân loại |
| 2 | Đổi model chỉ bằng 1 tham số | Tên model (`resnet50` / `vgg16` / `densenet121`) truyền vào; mỗi hàm tự xử lý theo kiến trúc |
| 3 | Đổi giữa Feature Extraction và Fine-tuning dễ dàng | Một cờ `freeze=True/False` |
| 4 | Đổi hyperparameter không cần sửa code | Mọi tham số ở `config.py`, ghi đè bằng argparse trong `main.py` hoặc dict trong notebook |
| 5 | Không train thừa, giữ model tốt nhất | Early stopping + tự lưu best checkpoint |
| 6 | Theo dõi được quá trình train | TensorBoard + biểu đồ history |
| 7 | So sánh công bằng giữa các thí nghiệm | Seed cố định 42, cùng split, cùng batch size, cùng số epoch tối đa |
| 8 | Chạy được cả bằng notebook và dòng lệnh | Code trong `src/`, notebook và `main.py` chỉ gọi lại |

---

## 2. Kiến trúc tổng thể

### 2.1 Các tầng của hệ thống

```
┌─────────────────────────────────────────────────────────────────────┐
│ TẦNG GIAO DIỆN                                                      │
│   main.py (dòng lệnh, argparse)      notebooks/01, 02, 03 (Jupyter) │
└───────────────────────────────┬─────────────────────────────────────┘
                                │ gọi
┌───────────────────────────────▼─────────────────────────────────────┐
│ TẦNG XỬ LÝ (src/)                                                   │
│   dataset.py   model.py   train.py   evaluate.py                    │
└───────────────────────────────┬─────────────────────────────────────┘
                                │ dùng
┌───────────────────────────────▼─────────────────────────────────────┐
│ TẦNG NỀN                                                            │
│   config.py (tham số)        utils.py (seed, checkpoint, vẽ hình)   │
└───────────────────────────────┬─────────────────────────────────────┘
                                │ đọc / ghi
┌───────────────────────────────▼─────────────────────────────────────┐
│ TẦNG LƯU TRỮ                                                        │
│   data/  (ảnh)    models/ (.pth)    outputs/ (.png, tensorboard)    │
└─────────────────────────────────────────────────────────────────────┘
```

### 2.2 Phụ thuộc giữa các module

```
                         config.py
       ┌──────────┬──────────┼──────────┬───────────┐
       ▼          ▼          ▼          ▼           ▼
   utils.py  dataset.py  model.py   train.py   evaluate.py
       ▲                                │           │
       └────────────────────────────────┴───────────┘

   main.py / notebooks ──► config, dataset, model, train, evaluate, utils
```

- `config.py` không phụ thuộc module nào, là gốc.
- `train.py` dùng `utils.save_checkpoint`, `utils.ensure_dirs`.
- `evaluate.py` dùng `utils.plot_confusion_matrix`, `utils.load_checkpoint`.
- Không có phụ thuộc vòng.

---

## 3. Luồng dữ liệu (Data Flow)

### 3.1 Từ file ảnh đến dự đoán

```
File .jpg trên đĩa (kích thước bất kỳ)
   │  ImageFolder: đọc ảnh PIL + gán nhãn theo tên thư mục
   ▼
Ảnh PIL RGB  +  nhãn int (0..3)
   │  transforms: Resize(224,224) → [augmentation nếu là train] → ToTensor → Normalize
   ▼
Tensor [3, 224, 224], float32, giá trị trong [-2.118, 2.640]
   │  DataLoader: gom batch 32, shuffle (train)
   ▼
Batch images [32, 3, 224, 224]   labels [32]
   │  .to("cuda")
   ▼
Backbone (conv layers)  →  feature vector
   │     ResNet50: [32, 2048]   VGG16: [32, 4096]   DenseNet121: [32, 1024]
   ▼
Lớp phân loại mới  Linear(·, 4)
   ▼
Logits [32, 4]
   │  train: CrossEntropyLoss(logits, labels) → backward → optimizer.step
   │  eval : argmax(dim=1)
   ▼
Dự đoán [32]  (0=cheetah, 1=leopard, 2=lion, 3=tiger)
```

### 3.2 Shape qua từng khối của ResNet50 (1 ảnh)

| Khối | Output shape | Ghi chú |
|---|---|---|
| Input | 3 × 224 × 224 | |
| conv1 + bn1 + relu | 64 × 112 × 112 | Conv 7×7, stride 2 |
| maxpool | 64 × 56 × 56 | |
| layer1 | 256 × 56 × 56 | 3 bottleneck |
| layer2 | 512 × 28 × 28 | 4 bottleneck |
| layer3 | 1024 × 14 × 14 | 6 bottleneck — mở khi Fine-tuning |
| layer4 | 2048 × 7 × 7 | 3 bottleneck — mở khi Fine-tuning |
| avgpool | 2048 × 1 × 1 → 2048 | Global Average Pooling |
| fc (mới) | 4 | Linear(2048 → 4) |

---

## 4. Thiết kế module và giao diện hàm

### 4.1 `config.py`

| Nhóm | Biến | Giá trị |
|---|---|---|
| Đường dẫn | `DATA_DIR`, `TRAIN_DIR`, `TEST_DIR` | `data/`, `data/train/`, `data/test/` |
| | `MODELS_DIR`, `BEST_MODEL_PATH` | `models/`, `models/best_model.pth` |
| | `OUTPUTS_DIR`, `TENSORBOARD_LOG_DIR` | `outputs/`, `outputs/tensorboard_logs/` |
| Nhãn | `CLASS_NAMES`, `NUM_CLASSES` | `["cheetah","leopard","lion","tiger"]`, 4 |
| Model | `MODEL_NAME`, `SUPPORTED_MODELS` | `"resnet50"`, 3 model |
| Train | `LEARNING_RATE`, `BATCH_SIZE`, `NUM_EPOCHS`, `OPTIMIZER` | 0.001, 32, 30, `"adam"` |
| Early stop | `USE_EARLY_STOPPING`, `EARLY_STOPPING_PATIENCE`, `EARLY_STOPPING_MIN_DELTA` | True, 5, 0.0 |
| Chế độ | `FREEZE_BACKBONE`, `NUM_UNFREEZE_LAYERS` | True, 2 |
| Ảnh | `IMAGE_SIZE`, `IMAGENET_MEAN`, `IMAGENET_STD` | 224, ImageNet mean/std |
| Khác | `DEVICE`, `SEED`, `NUM_WORKERS` | `cuda`/`cpu`, 42, 0 (Windows) |

### 4.2 `dataset.py`

| Hàm | Đầu vào | Đầu ra |
|---|---|---|
| `get_train_transforms()` | — | `transforms.Compose` có augmentation |
| `get_test_transforms()` | — | `transforms.Compose` không augmentation |
| `create_datasets(train_dir=None, test_dir=None)` | Đường dẫn (mặc định từ config) | `(train_dataset, test_dataset)` kiểu `ImageFolder`; báo `FileNotFoundError` nếu không có ảnh |
| `split_train_val(train_dataset, val_ratio=0.2)` | Dataset, tỉ lệ | `(train_subset, val_subset)` kiểu `Subset` |
| `create_dataloaders(train, val, test, batch_size=None)` | 3 dataset | `{"train": DataLoader, "val": ..., "test": ...}` |
| `show_sample_images(dataset, ...)` | Dataset | Hiển thị/lưu hình |
| `get_class_distribution(dataset)` | `ImageFolder` hoặc `Subset` | `{class_name: count}` |

### 4.3 `model.py`

| Hàm | Đầu vào | Đầu ra |
|---|---|---|
| `load_pretrained_model(model_name, weights="DEFAULT")` | Tên model | Model gốc 1000 class; `ValueError` nếu tên sai |
| `replace_classifier(model, model_name, num_classes)` | Model, tên, số class | Model có lớp cuối mới |
| `freeze_backbone(model, model_name)` | Model, tên | Model chỉ mở lớp cuối |
| `unfreeze_last_layers(model, model_name, num_layers)` | Model, tên, số khối | Model mở `num_layers` khối cuối + classifier |
| `get_model(model_name, num_classes, freeze, weights)` | Tên, số class, cờ freeze | Model sẵn sàng train, đã chuyển lên device |
| `print_model_summary(model, model_name)` | Model | In cấu trúc; trả `{"total","trainable","frozen"}` |

### 4.4 `train.py`

| Thành phần | Đầu vào | Đầu ra |
|---|---|---|
| `EarlyStopping(patience, min_delta, mode, verbose)` | Cấu hình | Đối tượng gọi được: `stopper(score) → bool` |
| `train_one_epoch(model, loader, criterion, optimizer, device)` | | `(loss trung bình, accuracy %)` |
| `validate(model, loader, criterion, device)` | | `(loss trung bình, accuracy %)` |
| `train(model, dataloaders, num_epochs, learning_rate, optimizer_name, save_path, log_dir, patience, min_delta, use_early_stopping)` | | `history` dict |

Cấu trúc `history`:

```python
{
    "train_loss": [float, ...],   "val_loss": [float, ...],
    "train_acc":  [float, ...],   "val_acc":  [float, ...],
    "best_val_acc": float,
    "stopped_epoch": int,
    "early_stopped": bool,
}
```

### 4.5 `evaluate.py`

| Hàm | Đầu vào | Đầu ra |
|---|---|---|
| `evaluate(model, dataloader, device)` | Model, test loader | `(y_true, y_pred, accuracy %)` |
| `generate_report(y_true, y_pred, class_names)` | Nhãn thật, dự đoán | Chuỗi classification report; in thêm confusion matrix |
| `full_evaluation(model, test_loader, class_names, save_dir)` | | `{"accuracy","report","y_true","y_pred"}` + lưu `confusion_matrix.png` |

### 4.6 `utils.py`

| Hàm | Chức năng |
|---|---|
| `set_seed(seed)` | Cố định seed cho `random`, `numpy`, `torch`, CUDA; bật `cudnn.deterministic` |
| `count_parameters(model)` | Đếm tham số total / trainable / frozen |
| `save_checkpoint(model, optimizer, epoch, val_acc, path)` | Lưu file `.pth` |
| `load_checkpoint(model, optimizer=None, path=None)` | Nạp file `.pth`; trả `None` nếu không có |
| `plot_training_history(history, save_path)` | Vẽ 2 biểu đồ Loss, Accuracy |
| `plot_confusion_matrix(y_true, y_pred, class_names, save_path)` | Vẽ heatmap |
| `ensure_dirs()` | Tạo `models/`, `outputs/`, `outputs/tensorboard_logs/` |

---

## 5. Thiết kế dữ liệu

### 5.1 Tổ chức thư mục

```
data/
├── train/
│   ├── cheetah/   241 ảnh
│   ├── leopard/   195 ảnh
│   ├── lion/      237 ảnh
│   └── tiger/     203 ảnh
└── test/
    ├── cheetah/    24 ảnh
    ├── leopard/    30 ảnh
    ├── lion/       30 ảnh
    └── tiger/      30 ảnh
```

Nhãn được gán theo **tên thư mục**, sắp theo alphabet: `cheetah=0, leopard=1, lion=2, tiger=3`. Không cần file nhãn riêng.

### 5.2 Chia tập

| Tập | Số ảnh | Nguồn | Transform | Shuffle | Số batch (bs 32) |
|---|---|---|---|---|---|
| Train | 701 | 80% `data/train` | Train transform | Có | 22 |
| Validation | 175 | 20% `data/train` | Train transform (hạn chế, xem mục 12) | Không | 6 |
| Test | 114 | `data/test` | Test transform | Không | 4 |

### 5.3 Pipeline biến đổi ảnh

| Bước | Train | Test | Mục đích |
|---|---|---|---|
| `Resize((224, 224))` | ✓ | ✓ | Kích thước chuẩn ImageNet |
| `RandomHorizontalFlip(0.5)` | ✓ | | Con vật quay trái/phải vẫn cùng loài |
| `RandomRotation(15)` | ✓ | | Mô phỏng góc chụp nghiêng |
| `ColorJitter(0.2, 0.2, 0.2, 0.1)` | ✓ | | Mô phỏng ánh sáng khác nhau |
| `ToTensor()` | ✓ | ✓ | PIL → Tensor [0, 1] |
| `Normalize(mean, std)` | ✓ | ✓ | Khớp phân phối dữ liệu ImageNet |

---

## 6. Thiết kế mô hình

### 6.1 Thay lớp phân loại

| Model | Vị trí | Trước | Sau | Tham số lớp mới | Tổng tham số sau khi thay |
|---|---|---|---|---|---|
| ResNet50 | `model.fc` | Linear(2048 → 1000) | Linear(2048 → 4) | 8,196 | 23,516,228 |
| VGG16 | `model.classifier[6]` | Linear(4096 → 1000) | Linear(4096 → 4) | 16,388 | 134,276,932 |
| DenseNet121 | `model.classifier` | Linear(1024 → 1000) | Linear(1024 → 4) | 4,100 | 6,957,956 |

### 6.2 Thiết kế freeze / unfreeze

**ResNet50:**

```
Khối:        conv1  bn1  layer1  layer2  layer3  layer4  fc
FE:           🔒    🔒    🔒      🔒      🔒      🔒     🔓
FT (2 khối):  🔒    🔒    🔒      🔒      🔓      🔓     🔓
```

**VGG16** (`features` gồm 5 block, `classifier` gồm 3 lớp Linear):

```
Khối:        block1  block2  block3  block4  block5  cls[0]  cls[3]  cls[6]
FE:            🔒      🔒      🔒      🔒      🔒      🔒      🔒      🔓
FT (2 khối):   🔒      🔒      🔒      🔓      🔓      🔓      🔓      🔓
```

**DenseNet121:**

```
Khối:        conv0  db1  tr1  db2  tr2  db3  tr3  db4  norm5  classifier
FE:           🔒    🔒   🔒   🔒   🔒   🔒   🔒   🔒    🔒       🔓
FT (2 khối):  🔒    🔒   🔒   🔒   🔒   🔒   🔓   🔓    🔒       🔓
```

(db = denseblock, tr = transition)

### 6.3 Số tham số theo chiến lược

| Model | Chiến lược | Trainable | Frozen | Tỉ lệ trainable |
|---|---|---|---|---|
| ResNet50 | FE | 8,196 | 23,508,032 | 0.03% |
| ResNet50 | FT | 22,071,300 | 1,444,928 | 93.86% |
| VGG16 | FE | 16,388 | 134,260,544 | 0.01% |
| DenseNet121 | FE | 4,100 | 6,953,856 | 0.06% |

### 6.4 Pipeline tạo model — `get_model()`

```
get_model(model_name, num_classes=4, freeze=True/False)
   │
   ├─ 1. load_pretrained_model(model_name, weights="DEFAULT")
   ├─ 2. replace_classifier(model, model_name, num_classes)
   ├─ 3. freeze=True  → freeze_backbone(model, model_name)
   │     freeze=False → unfreeze_last_layers(model, model_name, NUM_UNFREEZE_LAYERS=2)
   └─ 4. model.to(DEVICE)
```

---

## 7. Thiết kế huấn luyện

### 7.1 Thành phần

| Thành phần | Thiết kế | Lý do |
|---|---|---|
| Loss | `nn.CrossEntropyLoss()` | Chuẩn cho phân loại nhiều lớp; model chỉ cần trả logits |
| Optimizer | Adam (mặc định) hoặc SGD momentum 0.9 | Adam hội tụ nhanh, ít phải chỉnh |
| Tham số đưa vào optimizer | Chỉ các tham số `requires_grad=True` | Không tốn bộ nhớ cho tham số bị freeze |
| Learning rate | 0.001 (FE), 0.0001 (FT) | FT cần LR nhỏ để không phá feature pre-trained |
| Batch size | 32 | Vừa GPU 4GB |
| Số epoch | Tối đa 30 | Giới hạn trên, early stopping quyết định điểm dừng thật |

### 7.2 Trình tự mỗi epoch

```
for epoch in 1..30:
   ┌─────────────────────────────────────────────────────────┐
   │ 1. train_one_epoch                                       │
   │    model.train()                                         │
   │    for batch: forward → loss → zero_grad → backward → step│
   │    → train_loss, train_acc                               │
   ├─────────────────────────────────────────────────────────┤
   │ 2. validate                                              │
   │    model.eval(), torch.no_grad()                         │
   │    → val_loss, val_acc                                   │
   ├─────────────────────────────────────────────────────────┤
   │ 3. TensorBoard: Loss, Accuracy, Learning_Rate            │
   ├─────────────────────────────────────────────────────────┤
   │ 4. val_acc > best? → save_checkpoint  ★                  │
   ├─────────────────────────────────────────────────────────┤
   │ 5. early_stopper(val_acc)? → break                       │
   └─────────────────────────────────────────────────────────┘
```

### 7.3 Máy trạng thái của Early Stopping

```
            ┌──────────────┐
  lần đầu   │ best = score │
 ─────────► │ counter = 0  │
            └──────┬───────┘
                   │ mỗi epoch
                   ▼
       score > best + min_delta ?
          │ có                 │ không
          ▼                    ▼
   best = score          counter += 1
   counter = 0                 │
          │                    ▼
          │          counter >= patience ?
          │             │ có        │ không
          │             ▼           │
          │        DỪNG TRAIN       │
          └─────────────────────────┘ tiếp tục epoch sau
```

Vì checkpoint và early stopping cùng dùng điều kiện `val_acc > best`, nên epoch dừng luôn bằng epoch best cuối cùng cộng `patience`.

---

## 8. Thiết kế thí nghiệm

### 8.1 Ma trận thí nghiệm

| # | Model | Chiến lược | LR | Biến được thay đổi so với #1 | Checkpoint |
|---|---|---|---|---|---|
| 1 | ResNet50 | FE | 0.001 | — (baseline) | `best_model_fe.pth` |
| 2 | ResNet50 | FT | 0.0001 | Chiến lược + LR | `best_model_ft.pth` |
| 3 | VGG16 | FE | 0.001 | Kiến trúc | `best_model_vgg16.pth` |
| 4 | DenseNet121 | FE | 0.001 | Kiến trúc | `best_model_densenet121.pth` |

### 8.2 Các yếu tố được giữ cố định

| Yếu tố | Giá trị |
|---|---|
| Dữ liệu và split | 701 / 175 / 114, seed 42 |
| Batch size | 32 |
| Optimizer | Adam |
| Max epochs | 30 |
| Patience | 5 |
| Transform | Giống nhau cho mọi thí nghiệm |
| Phần cứng | RTX 3050 Laptop 4GB |

### 8.3 Câu hỏi mỗi so sánh trả lời

| So sánh | Câu hỏi |
|---|---|
| #1 vs #2 | Fine-tuning có tốt hơn Feature Extraction trên cùng kiến trúc không? |
| #1 vs #3 vs #4 | Kiến trúc nào trích đặc trưng tốt nhất khi chỉ train lớp cuối? |
| #3 vs #4 | Model to (138M) có tốt hơn model nhỏ (8M) không? |

---

## 9. Bảng Training Loss và Accuracy

### 9.1 Tổng hợp

| Thí nghiệm | Epochs chạy | Train Loss epoch 1 | Train Loss epoch cuối | Min Val Loss | Max Train Acc | Best Val Acc (epoch) | Thời gian |
|---|---|---|---|---|---|---|---|
| ResNet50 FE | 15 | 1.1811 | 0.3347 | 0.4862 | 90.73% | 81.14% (10) | 9.4 phút |
| ResNet50 FT | 14 | 1.1687 | 0.0274 | **0.2629** | 99.29% | **90.29%** (9) | 10.2 phút |
| VGG16 FE | 17 | 0.7954 | 0.3221 | 0.4691 | 89.44% | 82.86% (12) | 12.8 phút |
| DenseNet121 FE | 16 | 1.1947 | 0.4046 | 0.4549 | 85.73% | 85.14% (11) | 9.9 phút |

### 9.2 Thí nghiệm 1 — ResNet50 Feature Extraction (LR 0.001)

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Ghi chú |
|---|---|---|---|---|---|
| 1 | 1.1811 | 54.78% | 0.9927 | 72.00% | ★ lưu |
| 2 | 0.8651 | 77.60% | 0.8228 | 74.86% | ★ lưu |
| 3 | 0.7198 | 79.74% | 0.7222 | 78.86% | ★ lưu |
| 4 | 0.5929 | 84.45% | 0.6382 | 77.14% | 1/5 |
| 5 | 0.5465 | 85.31% | 0.6457 | 78.86% | 2/5 |
| 6 | 0.4982 | 87.16% | 0.5613 | 80.00% | ★ lưu |
| 7 | 0.4869 | 85.02% | 0.5969 | 80.00% | 1/5 |
| 8 | 0.4450 | 88.16% | 0.5605 | 74.86% | 2/5 |
| 9 | 0.4296 | 88.02% | 0.5258 | 79.43% | 3/5 |
| 10 | 0.4027 | 88.30% | 0.5408 | **81.14%** | ★ lưu (best) |
| 11 | 0.3967 | 88.73% | 0.5363 | 79.43% | 1/5 |
| 12 | 0.3767 | 89.44% | 0.5311 | 80.57% | 2/5 |
| 13 | 0.3595 | 89.44% | 0.5447 | 81.14% | 3/5 |
| 14 | 0.3370 | 90.73% | 0.4862 | 81.14% | 4/5 |
| 15 | 0.3347 | 90.16% | 0.5482 | 77.14% | 5/5 → dừng |

### 9.3 Thí nghiệm 2 — ResNet50 Fine-tuning (LR 0.0001)

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Ghi chú |
|---|---|---|---|---|---|
| 1 | 1.1687 | 60.34% | 0.7385 | 79.43% | ★ lưu |
| 2 | 0.5349 | 85.59% | 0.4485 | 84.57% | ★ lưu |
| 3 | 0.3040 | 90.58% | 0.3654 | 84.57% | 1/5 |
| 4 | 0.2167 | 92.58% | 0.3220 | 86.86% | ★ lưu |
| 5 | 0.1562 | 95.01% | 0.3433 | 85.14% | 1/5 |
| 6 | 0.1514 | 95.58% | 0.3466 | 86.29% | 2/5 |
| 7 | 0.0983 | 97.15% | 0.4379 | 86.86% | 3/5 |
| 8 | 0.0597 | 98.72% | 0.4171 | 87.43% | ★ lưu |
| 9 | 0.0361 | 98.86% | 0.3218 | **90.29%** | ★ lưu (best) |
| 10 | 0.0781 | 98.00% | 0.2803 | 89.14% | 1/5 |
| 11 | 0.0531 | 98.43% | 0.3267 | 85.71% | 2/5 |
| 12 | 0.0455 | 98.72% | 0.3664 | 89.14% | 3/5 |
| 13 | 0.0375 | 98.72% | 0.2629 | 88.57% | 4/5 |
| 14 | 0.0274 | 99.29% | 0.4190 | 86.86% | 5/5 → dừng |

### 9.4 Thí nghiệm 3 — VGG16 Feature Extraction (LR 0.001)

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Ghi chú |
|---|---|---|---|---|---|
| 1 | 0.7954 | 65.62% | 0.5709 | 76.57% | ★ lưu |
| 2 | 0.4468 | 80.74% | 0.5756 | 79.43% | ★ lưu |
| 3 | 0.4056 | 84.74% | 0.5365 | 78.86% | 1/5 |
| 4 | 0.4047 | 84.74% | 0.5675 | 72.57% | 2/5 |
| 5 | 0.3746 | 86.59% | 0.5075 | 78.29% | 3/5 |
| 6 | 0.3858 | 84.17% | 0.5977 | 76.00% | 4/5 |
| 7 | 0.3540 | 87.02% | 0.5320 | 80.57% | ★ lưu |
| 8 | 0.3742 | 83.59% | 0.6025 | 80.57% | 1/5 |
| 9 | 0.3487 | 86.16% | 0.4691 | 82.29% | ★ lưu |
| 10 | 0.3346 | 86.45% | 0.4990 | 80.00% | 1/5 |
| 11 | 0.3372 | 86.45% | 0.4739 | 80.57% | 2/5 |
| 12 | 0.3599 | 85.16% | 0.4869 | **82.86%** | ★ lưu (best) |
| 13 | 0.3412 | 86.16% | 0.4737 | 81.14% | 1/5 |
| 14 | 0.3874 | 85.31% | 0.5664 | 78.29% | 2/5 |
| 15 | 0.3362 | 89.44% | 0.5145 | 82.29% | 3/5 |
| 16 | 0.3527 | 85.45% | 0.5829 | 80.57% | 4/5 |
| 17 | 0.3221 | 86.88% | 0.5323 | 80.00% | 5/5 → dừng |

### 9.5 Thí nghiệm 4 — DenseNet121 Feature Extraction (LR 0.001)

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Ghi chú |
|---|---|---|---|---|---|
| 1 | 1.1947 | 48.93% | 0.9587 | 68.57% | ★ lưu |
| 2 | 0.8704 | 70.04% | 0.7739 | 72.57% | ★ lưu |
| 3 | 0.7287 | 75.46% | 0.6967 | 74.86% | ★ lưu |
| 4 | 0.6587 | 79.17% | 0.6467 | 76.00% | ★ lưu |
| 5 | 0.6081 | 78.32% | 0.6066 | 79.43% | ★ lưu |
| 6 | 0.5697 | 80.60% | 0.5924 | 79.43% | 1/5 |
| 7 | 0.5517 | 79.46% | 0.5649 | 77.14% | 2/5 |
| 8 | 0.4958 | 83.02% | 0.6044 | 74.86% | 3/5 |
| 9 | 0.4852 | 82.17% | 0.5787 | 79.43% | 4/5 |
| 10 | 0.4706 | 84.74% | 0.5146 | 81.71% | ★ lưu |
| 11 | 0.4595 | 83.17% | 0.4762 | **85.14%** | ★ lưu (best) |
| 12 | 0.4756 | 81.74% | 0.5483 | 80.57% | 1/5 |
| 13 | 0.4367 | 85.02% | 0.4722 | 83.43% | 2/5 |
| 14 | 0.4510 | 84.45% | 0.4549 | 81.14% | 3/5 |
| 15 | 0.4090 | 85.31% | 0.4850 | 80.00% | 4/5 |
| 16 | 0.4046 | 85.73% | 0.4746 | 82.29% | 5/5 → dừng |

### 9.6 Nhận xét

- **ResNet50 FT học nhanh nhất:** ngay epoch 1 val acc đã 79.43%, ngang mức ResNet50 FE đạt được sau 6 epoch.
- **ResNet50 FT overfit rõ nhất:** train acc 99.29%, train loss 0.03, nhưng val acc chỉ quanh 85–90%. Val loss bắt đầu dao động từ epoch 5.
- **VGG16 khởi động tốt nhất** (train loss epoch 1 là 0.80, thấp nhất trong 4 thí nghiệm) nhưng chững lại sớm ở khoảng 84–89% train acc.
- **DenseNet121 khởi động chậm nhất** (epoch 1 chỉ 48.93% train acc) nhưng tăng đều. Train acc và val acc gần bằng nhau (khoảng 85%), nên gần như không overfit.
- Val acc của mọi thí nghiệm dao động nhiều giữa các epoch, một phần do tập validation đang bị augmentation (xem mục 12).

---

## 10. Thiết kế đánh giá

### 10.1 Quy trình

```
Best checkpoint (.pth)
   │ load_checkpoint
   ▼
Model ở chế độ eval()
   │ evaluate() trên test loader (114 ảnh, test transform)
   ▼
y_true, y_pred
   ├─► accuracy_score              → Test Accuracy
   ├─► classification_report       → precision, recall, F1 từng class
   └─► confusion_matrix            → bảng số + heatmap .png
```

### 10.2 Chỉ số

| Chỉ số | Công thức | Dùng để |
|---|---|---|
| Accuracy | Đúng / Tổng | Chỉ số chính (dữ liệu gần cân bằng) |
| Precision | TP / (TP + FP) | Model gán nhãn này có đáng tin không |
| Recall | TP / (TP + FN) | Model có bỏ sót ảnh của class này không |
| F1 | 2PR / (P + R) | Cân bằng P và R |
| Confusion matrix | Ma trận đếm | Biết nhầm class nào thành class nào |

### 10.3 Kết quả theo thiết kế

| Model | Chiến lược | Test Acc | Ảnh đúng | Macro F1 |
|---|---|---|---|---|
| ResNet50 | FE | 86.84% | 99/114 | 0.8642 |
| ResNet50 | **FT** | **94.74%** | **108/114** | — |
| VGG16 | FE | 87.72% | 100/114 | 0.8737 |
| DenseNet121 | FE | 90.35% | 103/114 | 0.9029 |

---

## 11. Thiết kế lưu trữ và cấu hình

### 11.1 Định dạng checkpoint

```python
{
    "model_state_dict":     ...,   # trọng số
    "optimizer_state_dict": ...,   # trạng thái optimizer (để train tiếp)
    "epoch":       int,            # epoch được lưu
    "val_acc":     float,          # val acc tại epoch đó
    "model_name":  str,            # tên kiến trúc
    "num_classes": int,            # 4
}
```

### 11.2 File đầu ra

| Thư mục | File | Sinh ra bởi |
|---|---|---|
| `models/` | `best_model_fe.pth`, `best_model_ft.pth` | Notebook 2 |
| | `best_model_vgg16.pth`, `best_model_densenet121.pth` | Notebook 3 |
| | `best_model.pth` | `main.py` |
| `outputs/` | `class_distribution.png`, `sample_images.png`, `model_comparison.png`, `training_modes.png` | Notebook 1 |
| | `history_feature_extraction.png`, `history_fine_tuning.png`, `fe_vs_ft_comparison.png`, `final_comparison.png` | Notebook 2 |
| | `history_vgg16.png`, `history_densenet121.png`, `cm_resnet50.png`, `cm_vgg16.png`, `cm_densenet121.png`, `model_test_comparison.png` | Notebook 3 |
| | `training_history.png`, `confusion_matrix.png` | `main.py` |
| `outputs/tensorboard_logs/` | Event files | Mọi lần train |

### 11.3 Ba cách đặt cấu hình

| Cách | Ví dụ | Phạm vi |
|---|---|---|
| Sửa `config.py` | `LEARNING_RATE = 0.0001` | Mặc định cho mọi lần chạy |
| Tham số dòng lệnh | `python main.py --lr 0.0001 --batch_size 16` | Một lần chạy `main.py` |
| Dict trong notebook | `EXPERIMENT_CONFIG = {...}` | Một notebook |

Tham số dòng lệnh của `main.py`: `--mode`, `--model`, `--lr`, `--batch_size`, `--epochs`, `--optimizer`, `--freeze`, `--patience`, `--no_early_stopping`.

---

## 12. Quyết định thiết kế và điểm cần cải thiện

### 12.1 Các quyết định chính

| Quyết định | Phương án chọn | Phương án khác | Lý do chọn |
|---|---|---|---|
| Cách học | Transfer Learning | Train từ đầu | Dữ liệu chỉ 876 ảnh |
| Model chính | ResNet50 | VGG16, DenseNet121 | Cân bằng độ chính xác và tốc độ, phổ biến |
| Phần fine-tune | `layer3` + `layer4` | Chỉ `layer4`; toàn bộ | Đủ để chỉnh đặc trưng texture/đốm, vẫn giữ các lớp đầu |
| LR fine-tune | 0.0001 | 0.001 | Không phá feature pre-trained |
| Chọn model | Theo val acc cao nhất | Theo val loss thấp nhất | Accuracy là chỉ số chính của đề |
| Điểm dừng | Early stopping, patience 5 | Chạy cố định 30 epoch | Tiết kiệm khoảng một nửa thời gian |
| Tổ chức code | Module trong `src/` | Viết hết trong notebook | Dùng lại được cho cả notebook và dòng lệnh |

### 12.2 Điểm thiết kế cần cải thiện

| # | Vấn đề | Ảnh hưởng | Thiết kế đề xuất |
|---|---|---|---|
| 1 | Validation dùng train transform (có augmentation) | Val acc nhiễu, thấp hơn test acc khoảng 5% | Tạo `ImageFolder` thứ hai với test transform, dùng chung index split |
| 2 | BatchNorm vẫn cập nhật ở chế độ FE | Backbone không freeze hoàn toàn | Sau `model.train()`, đặt mọi `BatchNorm2d` của backbone về `eval()` |
| 3 | TensorBoard dùng chung một thư mục | Các đường bị chồng lên nhau | Mỗi thí nghiệm một `log_dir` con, ví dụ `tensorboard_logs/resnet50_ft` |
| 4 | `save_checkpoint` lấy tên model từ `config.MODEL_NAME` | Checkpoint VGG16 / DenseNet121 bị ghi "resnet50" | Truyền `model_name` vào hàm |
| 5 | `history` chỉ nằm trong RAM | Notebook 3 không đọc được kết quả Notebook 2 | Lưu `history` ra `outputs/history_<tên>.json` |
| 6 | `main.py` luôn ghi `best_model.pth` | Lần train sau ghi đè lần trước | Đặt tên file theo model và chiến lược |
| 7 | Chưa có script dự đoán ảnh | Khó demo | Thêm `predict.py` (code mẫu trong `demo.md`) |
| 8 | Không có LR scheduler | Cuối quá trình train val acc dao động | Thêm `ReduceLROnPlateau` |
