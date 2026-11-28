# Lab 2 — Hands-on practice with pre-trained neural network architectures

**Đề tài áp dụng:** Phân loại ảnh 4 loài mèo lớn (Cheetah, Leopard, Lion, Tiger) bằng Transfer Learning với PyTorch.

---

## 1. Preview — Tổng quan

### 1.1 Bài lab yêu cầu gì

**Objective của đề:**

- Làm quen với việc load và sử dụng các model pre-trained từ `torchvision.models`.
- Hiểu cách điều chỉnh (adapt) và fine-tune model pre-trained cho một bài toán cụ thể.

**Steps của đề:**

1. **Environment Setup:** cài PyTorch và torchvision.
2. **Load a Pre-trained Model:** dùng `torchvision.models` (ResNet, VGG, DenseNet...) với weights pre-trained trên ImageNet.
3. **Explore the Model Architecture:** in model ra để xem cấu trúc; xác định các lớp và tham số.
4. **Adapt the Model for a Specific Task:** thay lớp phân loại cuối cho khớp số class; freeze các lớp đầu, hoặc unfreeze vài lớp cuối để fine-tune.
5. **Prepare the Data:** load dataset; tiền xử lý bằng `torchvision.transforms`; tạo batch bằng `DataLoader`.
6. **Train the Model:** định nghĩa loss và optimizer; viết vòng lặp train.
7. **Evaluate the Model:** đánh giá trên tập test.

**Exercises của đề:**

1. Thử nghiệm với nhiều model pre-trained khác nhau (VGG, DenseNet...).
2. Điều chỉnh hyperparameter (learning rate, batch size...).
3. Dùng TensorBoard để theo dõi quá trình train.

### 1.2 Nhóm đã làm gì

- Dùng 3 model pre-trained trên ImageNet: **ResNet50, VGG16, DenseNet121**.
- Thay lớp phân loại 1000 class thành 4 class.
- So sánh 2 chiến lược: **Feature Extraction** (freeze backbone) và **Fine-tuning** (mở `layer3`, `layer4`).
- Chạy **4 thí nghiệm**, mỗi thí nghiệm tối đa 30 epoch, có early stopping và log TensorBoard.
- Đánh giá trên tập test bằng accuracy, precision, recall, F1 và confusion matrix.

### 1.3 Kết quả chính

| Model | Chiến lược | Best Val Acc | **Test Acc** | Epochs chạy |
|---|---|---|---|---|
| ResNet50 | Feature Extraction | 81.14% | 86.84% | 15/30 |
| ResNet50 | **Fine-tuning** | **90.29%** | **94.74%** | 14/30 |
| VGG16 | Feature Extraction | 82.86% | 87.72% | 17/30 |
| DenseNet121 | Feature Extraction | 85.14% | 90.35% | 16/30 |

**Kết luận ngắn:** ResNet50 Fine-tuning tốt nhất (94.74%). Trong nhóm Feature Extraction, DenseNet121 tốt nhất (90.35%) dù nhẹ nhất.

---

## 2. Define — Định nghĩa bài toán

### 2.1 What — Bài toán là gì?

**Bài toán:** phân loại ảnh nhiều lớp (multi-class image classification). Mỗi ảnh có đúng 1 nhãn trong 4 nhãn.

| Thành phần | Mô tả |
|---|---|
| Đầu vào | Ảnh màu RGB, resize về `3 × 224 × 224` |
| Đầu ra | 1 trong 4 nhãn: `cheetah` (0), `leopard` (1), `lion` (2), `tiger` (3) |
| Dữ liệu | 876 ảnh train, 114 ảnh test, tổ chức theo thư mục `data/train/<class>/`, `data/test/<class>/` |
| Phương pháp | Transfer Learning từ model pre-trained trên ImageNet |
| Tiêu chí đánh giá | Accuracy trên tập test; thêm precision, recall, F1, confusion matrix |

**Đặc điểm nhận dạng 4 loài:**

| Class | Đặc điểm | Dễ nhầm với |
|---|---|---|
| cheetah (báo săn) | Đốm đen tròn đặc, thân mảnh, vệt đen từ mắt xuống mép | leopard |
| leopard (báo hoa mai) | Đốm hình hoa hồng rỗng giữa, thân chắc | cheetah |
| lion (sư tử) | Lông vàng trơn, con đực có bờm | cheetah (sư tử cái, sư tử non) |
| tiger (hổ) | Vằn sọc đen trên nền cam | ít bị nhầm |

**Transfer Learning là gì?** Là lấy một model đã được train trên tập dữ liệu lớn (ImageNet: khoảng 1.28 triệu ảnh, 1000 class), giữ lại phần trích đặc trưng, rồi thay và train lại phần phân loại cho bài toán mới.

### 2.2 Why — Tại sao làm như vậy?

**Tại sao dùng Transfer Learning thay vì train từ đầu?**

| Lý do | Giải thích |
|---|---|
| Dữ liệu ít | Chỉ khoảng 220 ảnh/class. Train ResNet50 (23.5M tham số) từ đầu chắc chắn overfit |
| Domain giống ImageNet | ImageNet có sẵn cả 4 class cheetah, leopard, lion, tiger, nên feature học từ đó dùng được ngay |
| Tiết kiệm tài nguyên | Train ImageNet từ đầu cần nhiều GPU trong nhiều ngày. Ở đây mỗi thí nghiệm chỉ khoảng 10 phút trên GPU laptop |
| Kết quả tốt | Cả 4 thí nghiệm đều đạt trên 86% test acc |

**Tại sao phải thay lớp phân loại?** Lớp cuối của model gốc xuất 1000 giá trị (1000 class ImageNet). Bài toán chỉ có 4 class, nên phải thay bằng lớp mới xuất 4 giá trị.

**Tại sao so sánh 2 chiến lược?**

- **Feature Extraction** an toàn, nhanh, ít overfit, nhưng feature không được chỉnh cho bài toán mới.
- **Fine-tuning** chỉnh lại các lớp cuối cho hợp với đặc trưng của mèo lớn (đốm, vằn), nên thường chính xác hơn nhưng dễ overfit hơn.
- So sánh trên cùng một model (ResNet50) để thấy rõ ảnh hưởng của chiến lược.

**Tại sao thử 3 kiến trúc?** Để trả lời Exercise 1 và để xem model to hơn có tốt hơn không: VGG16 có 138M tham số, ResNet50 25.6M, DenseNet121 chỉ 8M.

**Tại sao dùng early stopping?** Để tự động dừng khi val acc không còn tăng, tránh overfit và tiết kiệm thời gian, không cần đoán trước số epoch.

### 2.3 When — Khi nào dùng cái gì?

**Khi nào dùng Feature Extraction, khi nào dùng Fine-tuning?**

| | Dữ liệu ít | Dữ liệu nhiều |
|---|---|---|
| **Domain giống ImageNet** | Feature Extraction (an toàn) hoặc Fine-tune vài lớp cuối với LR nhỏ | Fine-tune một phần hoặc toàn bộ |
| **Domain khác ImageNet** (ảnh y tế, vệ tinh) | Fine-tune vài lớp, cẩn thận overfit | Fine-tune toàn bộ |

Bài này thuộc ô "dữ liệu ít, domain giống". Thực nghiệm cho thấy fine-tune `layer3` + `layer4` với LR 0.0001 tốt hơn Feature Extraction 7.9%.

**Khi nào dừng train?** Khi val acc không cải thiện trong 5 epoch liên tiếp (patience = 5). Thực tế:

| Thí nghiệm | Best epoch | Dừng ở epoch |
|---|---|---|
| ResNet50 FE | 10 | 15 |
| ResNet50 FT | 9 | 14 |
| VGG16 FE | 12 | 17 |
| DenseNet121 FE | 11 | 16 |

**Khi nào lưu checkpoint?** Mỗi khi val acc của epoch hiện tại cao hơn best trước đó.

**Thứ tự thực hiện:**

1. Notebook 1: khám phá dữ liệu và kiến trúc (không train).
2. Notebook 2: train ResNet50 FE và FT, đánh giá test.
3. Notebook 3: train VGG16 và DenseNet121, đánh giá đầy đủ cả 3 model và so sánh.

### 2.4 Where — Làm ở đâu?

**Môi trường chạy:**

| Thành phần | Giá trị |
|---|---|
| Hệ điều hành | Windows |
| Python + IDE | Jupyter Notebook / VS Code |
| PyTorch | 2.7.1+cu118 |
| Torchvision | 0.22.1+cu118 |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU, 4.29 GB VRAM |
| Device | `cuda` |

**Vị trí trong project:**

| Nội dung | Nằm ở đâu |
|---|---|
| Cấu hình, hyperparameter | `src/config.py` |
| Xử lý dữ liệu | `src/dataset.py` |
| Load model, thay classifier, freeze | `src/model.py` |
| Vòng lặp train, early stopping, TensorBoard | `src/train.py` |
| Đánh giá | `src/evaluate.py` |
| Hàm tiện ích (seed, checkpoint, vẽ biểu đồ) | `src/utils.py` |
| Chạy bằng dòng lệnh | `main.py` |
| Notebook | `notebooks/01_...`, `02_...`, `03_...` |
| Dữ liệu | `data/train/`, `data/test/` |
| Checkpoint | `models/best_model_fe.pth`, `best_model_ft.pth`, `best_model_vgg16.pth`, `best_model_densenet121.pth` |
| Biểu đồ, log TensorBoard | `outputs/`, `outputs/tensorboard_logs/` |

**Weights pre-trained lấy ở đâu?** Tải tự động từ `download.pytorch.org` lần đầu, lưu vào cache `~/.cache/torch/hub/checkpoints/`:

| Model | File | Dung lượng |
|---|---|---|
| ResNet50 | `resnet50-11ad3fa6.pth` | 97.8 MB |
| VGG16 | `vgg16-397923af.pth` | 528 MB |
| DenseNet121 | `densenet121-a639ec97.pth` | 30.8 MB |

### 2.5 Which — Chọn cái gì?

**Chọn model nào?**

| Model | Tổng tham số | Lớp phân loại | Lý do chọn |
|---|---|---|---|
| ResNet50 | 25.6M | `fc` (2048 → 4) | Model chuẩn, cân bằng giữa độ chính xác và tốc độ; dùng làm model chính để so FE và FT |
| VGG16 | 138.4M | `classifier[6]` (4096 → 4) | Kiến trúc đơn giản, nặng nhất; đề bài nêu tên |
| DenseNet121 | 8.0M | `classifier` (1024 → 4) | Nhẹ nhất, dùng lại feature tốt; đề bài nêu tên |

**Chọn chiến lược nào cho từng model?**

| # | Model | Chiến lược | Phần được train | Trainable params |
|---|---|---|---|---|
| 1 | ResNet50 | Feature Extraction | Chỉ `fc` | 8,196 (0.03%) |
| 2 | ResNet50 | Fine-tuning | `layer3`, `layer4`, `fc` | 22,071,300 (93.86%) |
| 3 | VGG16 | Feature Extraction | Chỉ `classifier[6]` | 16,388 (0.01%) |
| 4 | DenseNet121 | Feature Extraction | Chỉ `classifier` | 4,100 (0.06%) |

**Chọn hyperparameter nào?**

| Hyperparameter | Giá trị | Lý do |
|---|---|---|
| Learning rate (FE) | 0.001 | Mức chuẩn cho Adam khi chỉ train lớp cuối |
| Learning rate (FT) | 0.0001 | Nhỏ hơn 10 lần để không phá feature pre-trained |
| Batch size | 32 | Vừa với GPU 4GB |
| Optimizer | Adam | Tự điều chỉnh bước học, hội tụ nhanh |
| Loss | CrossEntropyLoss | Chuẩn cho phân loại nhiều lớp |
| Max epochs | 30 | Giới hạn trên |
| Early stopping patience | 5 | Đủ để bỏ qua dao động ngắn của val acc |
| Image size | 224 × 224 | Kích thước chuẩn của model ImageNet |
| Train/val split | 80/20 (701/175) | Tách tập val để chọn checkpoint |
| Seed | 42 | Kết quả lặp lại được, các model dùng cùng split |

**Chọn chỉ số đánh giá nào?** Accuracy là chỉ số chính, vì dữ liệu gần cân bằng (tỉ lệ max/min = 1.24). Thêm precision, recall, F1 và confusion matrix để biết model hay nhầm class nào.

### 2.6 How — Làm như thế nào?

Quy trình 7 bước theo đề:

**Bước 1: Environment Setup**

```bash
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

**Bước 2: Load pre-trained model**

```python
from torchvision import models
model = models.resnet50(weights="DEFAULT")   # thay cho pretrained=True (đã cũ)
```

**Bước 3: Explore architecture**

```python
print(model)                                  # xem cấu trúc
for name, module in model.named_children():   # các khối chính
    print(name, type(module).__name__)
count_parameters(model)                       # tổng / trainable / frozen
```

**Bước 4: Adapt model**

```python
model.fc = nn.Linear(2048, 4)                 # thay lớp cuối 1000 → 4

# Feature Extraction
for p in model.parameters():
    p.requires_grad = False
for p in model.fc.parameters():
    p.requires_grad = True

# Fine-tuning: mở thêm layer3, layer4
for p in model.layer3.parameters(): p.requires_grad = True
for p in model.layer4.parameters(): p.requires_grad = True
```

**Bước 5: Prepare data**

```python
train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
train_dataset = datasets.ImageFolder("data/train", transform=train_tf)
train_subset, val_subset = random_split(train_dataset, [701, 175],
                                        generator=torch.Generator().manual_seed(42))
train_loader = DataLoader(train_subset, batch_size=32, shuffle=True)
```

**Bước 6: Train**

```python
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=0.001)

for epoch in range(1, 31):
    train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
    val_loss, val_acc     = validate(model, val_loader, criterion)
    writer.add_scalars("Loss",     {"train": train_loss, "val": val_loss}, epoch)
    writer.add_scalars("Accuracy", {"train": train_acc,  "val": val_acc},  epoch)
    if val_acc > best_val_acc:
        save_checkpoint(...)
    if early_stopper(val_acc):
        break
```

**Bước 7: Evaluate**

```python
load_checkpoint(model, path="models/best_model_ft.pth")
y_true, y_pred, acc = evaluate(model, test_loader)
generate_report(y_true, y_pred)
plot_confusion_matrix(y_true, y_pred, CLASS_NAMES)
```

**Cách chạy:**

```bash
# Dòng lệnh
python main.py --mode train --model resnet50 --freeze --lr 0.001
python main.py --mode train --model resnet50 --lr 0.0001          # fine-tuning
python main.py --mode eval  --model resnet50

# TensorBoard
tensorboard --logdir=outputs/tensorboard_logs
```

Hoặc chạy lần lượt Notebook 1, 2, 3 trong thư mục `notebooks/`.

---

## 3. Kết quả

### 3.1 Kết quả trên tập test

| Model | Chiến lược | Best Val Acc | **Test Acc** | Ảnh đúng | Macro F1 |
|---|---|---|---|---|---|
| ResNet50 | Feature Extraction | 81.14% | 86.84% | 99/114 | 0.8642 |
| ResNet50 | **Fine-tuning** | **90.29%** | **94.74%** | **108/114** | — |
| VGG16 | Feature Extraction | 82.86% | 87.72% | 100/114 | 0.8737 |
| DenseNet121 | Feature Extraction | 85.14% | 90.35% | 103/114 | 0.9029 |

### 3.2 F1-score từng class (3 model Feature Extraction)

| Class | ResNet50 | VGG16 | DenseNet121 |
|---|---|---|---|
| cheetah | 0.79 | 0.82 | **0.88** |
| leopard | 0.87 | 0.89 | **0.90** |
| lion | 0.85 | 0.83 | **0.89** |
| tiger | 0.95 | **0.95** | 0.93 |

### 3.3 Các cặp hay nhầm (cộng dồn 3 model FE)

| Nhầm (thật → dự đoán) | Tổng số ảnh |
|---|---|
| lion → cheetah | 9 (mỗi model 3) |
| cheetah → leopard | 5 |
| leopard → cheetah | 5 |
| cheetah → lion | 5 |

Phân tích chi tiết từng model: `evaluation.md`. Thiết kế hệ thống và bảng training loss/accuracy từng epoch: `design.md`.

---

## 4. Kết luận

1. **Transfer Learning hiệu quả với dữ liệu ít:** chỉ 876 ảnh train, cả 4 thí nghiệm đều đạt trên 86% test acc, mỗi lần train khoảng 10 phút.
2. **Fine-tuning tốt nhất (94.74%)**, hơn Feature Extraction cùng kiến trúc 7.9%. LR nhỏ (0.0001) và early stopping giúp hạn chế overfit.
3. **DenseNet121 tốt nhất trong nhóm Feature Extraction (90.35%)** dù nhẹ nhất (7M tham số).
4. **Model to hơn không chắc tốt hơn:** VGG16 (134M tham số) chỉ hơn ResNet50 FE 1 ảnh.
5. **Lỗi tập trung ở các loài lông vàng** (lion ↔ cheetah, cheetah ↔ leopard). **Tiger** dễ nhận diện nhất nhờ vằn sọc.
6. **Early stopping tiết kiệm khoảng một nửa thời gian:** dừng ở epoch 14–17 thay vì 30.

### 4.1 Đối chiếu với đề bài

| Yêu cầu | Đã làm |
|---|---|
| Step 1 — Environment | PyTorch 2.7.1, torchvision 0.22.1, CUDA |
| Step 2 — Load pre-trained | ResNet50, VGG16, DenseNet121 với `weights="DEFAULT"` |
| Step 3 — Explore | `print(model)`, liệt kê khối, đếm tham số, bảng so sánh |
| Step 4 — Adapt | Thay classifier 1000 → 4; FE và FT |
| Step 5 — Prepare data | `ImageFolder`, transforms, split 80/20, `DataLoader` |
| Step 6 — Train | CrossEntropy, Adam, vòng lặp, early stopping, checkpoint |
| Step 7 — Evaluate | Accuracy, classification report, confusion matrix |
| Exercise 1 — Nhiều model | 3 kiến trúc |
| Exercise 2 — Hyperparameter | Learning rate 0.001 / 0.0001; chỉnh được mọi tham số qua `config.py` và `main.py` |
| Exercise 3 — TensorBoard | Log Loss, Accuracy, Learning_Rate mỗi epoch |

---

## 5. Hạn chế và hướng phát triển

### 5.1 Hạn chế

| # | Hạn chế | Ảnh hưởng | Cách sửa |
|---|---|---|---|
| 1 | Tập validation dùng chung transform có augmentation với tập train | Val acc bị nhiễu, thấp hơn test acc khoảng 5% | Tạo `ImageFolder` riêng với test transform cho val |
| 2 | BatchNorm trong backbone vẫn cập nhật thống kê ở chế độ FE | Backbone không được freeze hoàn toàn | Đặt `BatchNorm2d.eval()` sau `model.train()` |
| 3 | Mọi thí nghiệm ghi chung một thư mục TensorBoard | Các đường bị chồng lên nhau | Mỗi thí nghiệm một `log_dir` riêng |
| 4 | Checkpoint ghi `model_name` từ `config.MODEL_NAME` | Checkpoint VGG16 / DenseNet121 bị ghi tên "resnet50" | Truyền `model_name` vào `save_checkpoint()` |
| 5 | Bảng so sánh Notebook 3 thiếu số liệu ResNet50 | Bảng ghi "-" và "Early Stopped: No" | Lưu `history` ra file JSON ở Notebook 2 |
| 6 | Tập test chỉ 114 ảnh | 1 ảnh = 0.88%, chênh lệch nhỏ chưa đủ tin cậy | Chạy nhiều seed hoặc k-fold |
| 7 | Hyperparameter mới thử learning rate | Chưa có so sánh batch size, optimizer | Chạy thêm với `--batch_size`, `--optimizer` |

### 5.2 Hướng phát triển

- Fine-tune DenseNet121 để so với ResNet50 FT.
- Thêm LR scheduler (`ReduceLROnPlateau`), tăng patience lên 7–10 cho fine-tuning.
- Augmentation phù hợp hơn: `RandomResizedCrop`, giảm `hue` để giữ màu lông.
- Grad-CAM để xem model nhìn vào con vật hay nhìn vào nền.
- Thử kiến trúc mới hơn: EfficientNet, ConvNeXt, Vision Transformer.

---

## 6. Danh mục tài liệu

| File | Nội dung |
|---|---|
| `lab2.md` | Báo cáo tổng: Preview, Define (What, Why, When, Where, Which, How), kết quả, kết luận |
| `design.md` | Thiết kế: pipeline, module, dữ liệu, mô hình, huấn luyện, thí nghiệm, bảng training loss và accuracy, đánh giá |
| `chapter_2_big_cats.md` | Cơ sở lý thuyết: CNN, Transfer Learning, 3 kiến trúc |
| `file_guide.md` | Cấu trúc thư mục, vai trò từng file |
| `data.md` | Dataset, EDA, transforms, split, DataLoader |
| `model.md` | Load model, khám phá kiến trúc, thay classifier, FE và FT |
| `training.md` | Loss, optimizer, vòng lặp, early stopping, TensorBoard, hyperparameter, log |
| `evaluation.md` | Kết quả test, classification report, confusion matrix, phân tích |
| `demo.md` | Cài đặt, lệnh chạy, dự đoán ảnh mới, xử lý lỗi |
| `test.md` | Kiểm thử từng module, đối chiếu kết quả, checklist trước khi nộp |
