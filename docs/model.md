# Model — Kiến trúc mô hình và Transfer Learning

Tài liệu mô tả 3 kiến trúc pre-trained được dùng (ResNet50, VGG16, DenseNet121), cách load từ `torchvision.models`, cách thay lớp phân loại cho 4 class, và 2 chiến lược Transfer Learning: **Feature Extraction** và **Fine-tuning**. Code nằm trong `src/model.py`, số liệu lấy từ output của Notebook 1, 2, 3.

Phần này tương ứng với **Step 2 (Load a Pre-trained Model)**, **Step 3 (Explore the Model Architecture)**, **Step 4 (Adapt the Model)** và **Exercise 1 (Experiment with different pre-trained models)** của đề Lab 2.

---

## 1. Load pre-trained model từ `torchvision.models`

### 1.1 Cách load

```python
from torchvision import models

model = models.resnet50(weights="DEFAULT")
model = models.vgg16(weights="DEFAULT")
model = models.densenet121(weights="DEFAULT")
```

Hàm `load_pretrained_model(model_name, weights="DEFAULT")` trong `src/model.py` bọc 3 lệnh trên theo tên model.

### 1.2 `weights="DEFAULT"` và `pretrained=True`

Đề bài dùng `pretrained=True`. Từ torchvision 0.13, tham số này đã **bị deprecated** và được thay bằng `weights=...`:

| Cách cũ | Cách mới (project dùng) | Ý nghĩa |
|---|---|---|
| `pretrained=True` | `weights="DEFAULT"` | Load trọng số tốt nhất đã train trên ImageNet |
| `pretrained=False` | `weights=None` | Khởi tạo ngẫu nhiên, không tải weights |

Project dùng torchvision 0.22.1, nên phải dùng `weights=`. Ý nghĩa giống hệt yêu cầu "load weights pre-trained on the ImageNet dataset" của đề.

Lần đầu load, weights được tải về cache (`~/.cache/torch/hub/checkpoints/`):

| Model | File weights | Dung lượng |
|---|---|---|
| ResNet50 | `resnet50-11ad3fa6.pth` | 97.8 MB |
| VGG16 | `vgg16-397923af.pth` | 528 MB |
| DenseNet121 | `densenet121-a639ec97.pth` | 30.8 MB |

`weights=None` hữu ích khi chỉ cần load lại checkpoint đã train (không cần tải weights ImageNet), ví dụ trong script demo.

---

## 2. Khám phá kiến trúc (Explore the Model Architecture)

Đề yêu cầu *"Print the model to examine its structure"* và *"Identify the layers and parameters"*. Project làm việc này bằng:

- `print(model)` — in toàn bộ cấu trúc (trong `print_model_summary()`).
- `model.named_children()` — liệt kê các module cấp cao nhất.
- `count_parameters()` — đếm số tham số.

### 2.1 ResNet50

**Ý tưởng chính:** *Residual connection* (skip connection). Mỗi khối học phần dư `F(x)` rồi cộng với đầu vào: `y = F(x) + x`. Gradient đi thẳng qua đường tắt nên mạng sâu 50 lớp vẫn train được, không bị vanishing gradient.

Các module cấp cao (in từ Notebook 1):

```
conv1    : Conv2d          ← conv 7×7, stride 2
bn1      : BatchNorm2d
relu     : ReLU
maxpool  : MaxPool2d
layer1   : Sequential      ← 3 bottleneck blocks, 256 channels
layer2   : Sequential      ← 4 bottleneck blocks, 512 channels
layer3   : Sequential      ← 6 bottleneck blocks, 1024 channels
layer4   : Sequential      ← 3 bottleneck blocks, 2048 channels
avgpool  : AdaptiveAvgPool2d  → vector 2048 chiều
fc       : Linear(2048 → 1000)   ← lớp phân loại cần thay
```

- Tổng tham số (bản gốc 1000 class): **25,557,032**

### 2.2 VGG16

**Ý tưởng chính:** kiến trúc đơn giản, chồng liên tiếp các conv 3×3 + MaxPool. Gồm 13 conv + 3 FC = 16 lớp có trọng số.

```
features   : Sequential (31 module)
   Block 1: [0..4]   conv64  ×2 + maxpool
   Block 2: [5..9]   conv128 ×2 + maxpool
   Block 3: [10..16] conv256 ×3 + maxpool
   Block 4: [17..23] conv512 ×3 + maxpool
   Block 5: [24..30] conv512 ×3 + maxpool
avgpool    : AdaptiveAvgPool2d(7×7)  → 512×7×7 = 25088
classifier : Sequential(
   (0): Linear(25088 → 4096)
   (1): ReLU
   (2): Dropout(0.5)
   (3): Linear(4096 → 4096)
   (4): ReLU
   (5): Dropout(0.5)
   (6): Linear(4096 → 1000)    ← lớp phân loại cần thay
)
```

- Tổng tham số: **138,357,544**, nặng nhất trong 3 model.
- Phần lớn tham số nằm ở `classifier[0]`: 25088 × 4096 ≈ 102.8M.

### 2.3 DenseNet121

**Ý tưởng chính:** *Dense connection*. Mỗi lớp nhận **concat** feature map của tất cả các lớp trước trong cùng block. Feature được tái sử dụng nhiều lần nên cần ít tham số.

```
features:
   conv0, norm0, relu0, pool0
   denseblock1 (6 layers)  → transition1
   denseblock2 (12 layers) → transition2
   denseblock3 (24 layers) → transition3
   denseblock4 (16 layers)
   norm5
classifier : Linear(1024 → 1000)   ← lớp phân loại cần thay
```

- Mỗi dense layer = BN → ReLU → Conv1×1 (128) → BN → ReLU → Conv3×3 (growth rate 32).
- Tổng tham số: **7,978,856**, nhẹ nhất.

### 2.4 Bảng so sánh 3 kiến trúc

| Model | Tổng params (gốc) | Lớp phân loại | In features | Đặc trưng kiến trúc |
|---|---|---|---|---|
| ResNet50 | 25.6M | `fc` | 2048 | Skip connection (cộng) |
| VGG16 | 138.4M | `classifier[6]` | 4096 | Conv 3×3 chồng tuần tự, FC lớn |
| DenseNet121 | 8.0M | `classifier` | 1024 | Dense connection (concat) |

Hình: `outputs/model_comparison.png`

---

## 3. Thay lớp phân loại (Adapt the Model)

Các model pre-trained có lớp cuối xuất **1000 logits** (1000 class ImageNet). Bài toán chỉ có 4 class nên phải thay bằng lớp `Linear(in_features, 4)` mới, được **khởi tạo ngẫu nhiên**.

Mỗi kiến trúc đặt lớp cuối ở một vị trí khác nhau. `replace_classifier()` xử lý từng trường hợp:

```python
# ResNet50
in_f = model.fc.in_features                  # 2048
model.fc = nn.Linear(in_f, 4)

# VGG16 — chỉ thay phần tử cuối của Sequential, giữ 2 lớp FC 4096 phía trước
in_f = model.classifier[6].in_features       # 4096
model.classifier[6] = nn.Linear(in_f, 4)

# DenseNet121
in_f = model.classifier.in_features          # 1024
model.classifier = nn.Linear(in_f, 4)
```

Kết quả sau khi thay (Notebook 1):

```
ResNet50     fc           : Linear(in_features=2048, out_features=4, bias=True)
VGG16        classifier[6]: Linear(in_features=4096, out_features=4, bias=True)
DenseNet121  classifier   : Linear(in_features=1024, out_features=4, bias=True)
```

Số tham số của lớp mới = `in_features × 4 + 4` (bias):

| Model | Tham số lớp mới | Tổng params sau khi thay |
|---|---|---|
| ResNet50 | 2048×4 + 4 = **8,196** | 23,516,228 |
| VGG16 | 4096×4 + 4 = **16,388** | 134,276,932 |
| DenseNet121 | 1024×4 + 4 = **4,100** | 6,957,956 |

Tổng params giảm so với bản gốc vì lớp 1000 class (ví dụ ResNet: 2048×1000 + 1000 = 2,049,000) được thay bằng lớp 4 class.

---

## 4. Hai chiến lược Transfer Learning

### 4.1 Feature Extraction (freeze backbone)

**Ý tưởng:** coi backbone pre-trained như một bộ trích đặc trưng cố định, chỉ train lớp phân loại mới.

```python
def freeze_backbone(model, model_name):
    for p in model.parameters():
        p.requires_grad = False          # khóa tất cả
    for p in model.fc.parameters():      # (hoặc classifier[6] / classifier)
        p.requires_grad = True           # mở lại lớp cuối
```

Optimizer chỉ nhận các tham số có `requires_grad=True`:

```python
trainable_params = filter(lambda p: p.requires_grad, model.parameters())
optimizer = torch.optim.Adam(trainable_params, lr=0.001)
```

| Model | Trainable | Frozen | Tỉ lệ trainable |
|---|---|---|---|
| ResNet50 | 8,196 | 23,508,032 | 0.03% |
| VGG16 | 16,388 | 134,260,544 | 0.01% |
| DenseNet121 | 4,100 | 6,953,856 | 0.06% |

> **Lưu ý VGG16:** project chỉ mở `classifier[6]`. Hai lớp FC 4096 (`classifier[0]`, `classifier[3]`) vẫn bị khóa, nên VGG16 ở chế độ FE chỉ train 16K tham số.

**Ưu điểm:** train nhanh, tốn ít bộ nhớ cho gradient, khó overfit, hợp với dataset nhỏ.
**Nhược điểm:** feature không được điều chỉnh cho domain mới, nên accuracy bị giới hạn.

> ⚠️ **Hạn chế kỹ thuật:** `requires_grad=False` chỉ ngăn gradient. Khi gọi `model.train()`, các lớp **BatchNorm** trong backbone vẫn cập nhật `running_mean`/`running_var` theo dữ liệu mới. Như vậy backbone không "đông cứng" hoàn toàn. Muốn freeze tuyệt đối, sau `model.train()` cần thêm:
> ```python
> for m in model.modules():
>     if isinstance(m, nn.BatchNorm2d):
>         m.eval()
> ```
> (VGG16 không có BatchNorm nên không bị ảnh hưởng.)

### 4.2 Fine-tuning (unfreeze vài lớp cuối)

**Ý tưởng:** các lớp đầu học feature chung (cạnh, màu, texture) nên giữ nguyên. Các lớp cuối học feature trừu tượng gần với class ImageNet, nên mở ra để tinh chỉnh cho bài toán mới.

`unfreeze_last_layers(model, model_name, num_layers=2)`:

| Model | Phần được mở khi `num_layers=2` |
|---|---|
| ResNet50 | `layer3`, `layer4`, `fc` |
| VGG16 | Block 4, Block 5 của `features` + **toàn bộ** `classifier` |
| DenseNet121 | 2 module cuối trong danh sách (denseblock/transition) = `transition3`, `denseblock4` + `classifier` |

Số liệu ResNet50 Fine-tuning (Notebook 1 và 2):

```
Unfrozen  : ['layer3', 'layer4', 'fc']
Total     : 23,516,228
Trainable : 22,071,300   (93.86%)
Frozen    :  1,444,928   (conv1, bn1, layer1, layer2)
```

Gần 94% tham số được train vì `layer3` và `layer4` là 2 khối nặng nhất của ResNet50 (nhiều kênh nhất).

**Learning rate cho fine-tuning:** dùng **0.0001**, nhỏ hơn FE 10 lần. Backbone đã có feature tốt, LR lớn sẽ làm hỏng chúng (*catastrophic forgetting*). LR nhỏ giúp chỉ "chỉnh nhẹ".

Hình so sánh số tham số trainable/frozen: `outputs/training_modes.png`

### 4.3 So sánh 2 chiến lược

| Tiêu chí | Feature Extraction | Fine-tuning |
|---|---|---|
| Phần được train | Chỉ lớp cuối | Vài khối cuối + lớp cuối |
| Số tham số train (ResNet50) | 8,196 | 22,071,300 |
| Learning rate | 0.001 | 0.0001 |
| Nguy cơ overfit | Thấp | Cao hơn (train acc lên 99%) |
| Kết quả test (ResNet50) | 86.84% | **94.74%** |
| Phù hợp khi | Dữ liệu ít, giống ImageNet, máy yếu | Cần accuracy cao, có GPU |

> Notebook 2 có ghi Fine-tuning dành cho dataset > 10k ảnh. Nhưng thực nghiệm trên 876 ảnh cho thấy FT vẫn thắng rõ (+7.9% test acc). Lý do: dùng LR nhỏ, có early stopping, và domain mèo lớn rất gần ImageNet nên chỉ cần tinh chỉnh nhẹ.

---

## 5. Hàm `get_model()` — pipeline tạo model

```python
model = get_model(model_name='resnet50', num_classes=4, freeze=True)
```

1. `load_pretrained_model()` — load weights ImageNet
2. `replace_classifier()` — 1000 → 4 class
3. `freeze_backbone()` nếu `freeze=True`, ngược lại `unfreeze_last_layers()`
4. `.to(config.DEVICE)` — chuyển lên GPU nếu có

Khi **đánh giá** từ checkpoint, giá trị `freeze` không quan trọng vì `load_state_dict` ghi đè toàn bộ trọng số. Chỉ cần đúng `model_name` và `num_classes` để cấu trúc khớp với checkpoint.

---

## 6. Hàm `print_model_summary()`

In `print(model)` rồi in bảng thống kê:

```
------------------------------------------------------------
  THỐNG KÊ THAM SỐ MÔ HÌNH
------------------------------------------------------------
  Total Parameters     :   23,516,228
  Trainable Parameters :        8,196
  Frozen Parameters    :   23,508,032
  Trainable Ratio      : 0.03%
------------------------------------------------------------
```

Hàm trả về dict `{"total", "trainable", "frozen"}` để notebook dùng vẽ biểu đồ.
