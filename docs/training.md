# Training — Huấn luyện mô hình

Tài liệu mô tả hàm loss, optimizer, vòng lặp huấn luyện, early stopping, cách lưu checkpoint, cách dùng TensorBoard, các hyperparameter đã dùng và **log huấn luyện thực tế** của 4 thí nghiệm. Code nằm trong `src/train.py`. Log lấy từ Notebook 2 và Notebook 3.

Phần này tương ứng với **Step 6 (Train the Model)**, **Exercise 2 (Adjust the hyperparameters)** và **Exercise 3 (Use TensorBoard to monitor the training process)** của đề Lab 2.

---

## 1. Hàm loss và optimizer

### 1.1 Loss: `nn.CrossEntropyLoss()`

Dùng cho phân loại nhiều lớp. Hàm này gộp `LogSoftmax` + `NLLLoss`, nên model chỉ cần xuất **logits thô** (không qua softmax).

```
Loss = -log( exp(z_y) / Σ_j exp(z_j) )
```

Trong đó `z` là vector 4 logits, `y` là nhãn đúng. Loss ban đầu với 4 class đoán ngẫu nhiên ≈ `ln(4) = 1.386`. Log epoch 1 cho train loss ~1.17–1.19, đúng mức kỳ vọng.

### 1.2 Optimizer

```python
trainable_params = filter(lambda p: p.requires_grad, model.parameters())

if optimizer_name == "adam":
    optimizer = torch.optim.Adam(trainable_params, lr=learning_rate)
elif optimizer_name == "sgd":
    optimizer = torch.optim.SGD(trainable_params, lr=learning_rate, momentum=0.9)
```

- Chỉ đưa vào optimizer các tham số **không bị freeze**.
- **Adam** (mặc định): learning rate thích nghi theo từng tham số, hội tụ nhanh, ít phải chỉnh.
- **SGD + momentum 0.9**: có thể dùng qua `--optimizer sgd`, thường cần LR lớn hơn (0.01).

---

## 2. Vòng lặp huấn luyện

### 2.1 `train_one_epoch()`

```python
model.train()                         # bật Dropout, BatchNorm dùng batch statistics
for images, labels in dataloader:
    images, labels = images.to(device), labels.to(device)
    outputs = model(images)           # 1. forward
    loss = criterion(outputs, labels) # 2. tính loss
    optimizer.zero_grad()             # 3. xóa gradient cũ
    loss.backward()                   # 4. backprop
    optimizer.step()                  # 5. cập nhật trọng số

    running_loss += loss.item() * images.size(0)
    _, predicted = torch.max(outputs, 1)
    correct += (predicted == labels).sum().item()
```

- Loss được nhân `images.size(0)` rồi chia tổng số mẫu, để ra **loss trung bình theo mẫu** (batch cuối nhỏ hơn vẫn tính đúng).
- `tqdm` hiển thị loss/acc ngay trong lúc chạy.

### 2.2 `validate()`

Giống train nhưng:

- `model.eval()` — tắt Dropout, BatchNorm dùng running statistics.
- `with torch.no_grad()` — không lưu gradient, tiết kiệm bộ nhớ và nhanh hơn.
- Không gọi `backward()` / `step()`.

### 2.3 `train()` — vòng lặp chính

Mỗi epoch thực hiện 5 bước:

```
for epoch in 1..num_epochs:
    1. train_one_epoch()        → train_loss, train_acc
    2. validate()               → val_loss,   val_acc
    3. Log TensorBoard          → Loss, Accuracy, Learning_Rate
    4. Nếu val_acc > best       → save_checkpoint()   ★ New best model saved!
    5. early_stopper(val_acc)   → nếu True thì break
```

Hàm trả về `history`:

```python
{
    "train_loss": [...], "val_loss": [...],
    "train_acc":  [...], "val_acc":  [...],
    "best_val_acc": float,
    "stopped_epoch": int,
    "early_stopped": bool,
}
```

---

## 3. Early Stopping

### 3.1 Cơ chế

`class EarlyStopping(patience=5, min_delta=0.0, mode='max')` theo dõi `val_acc`:

| Tình huống | Hành động |
|---|---|
| Lần gọi đầu tiên | `best_score = val_acc` |
| `val_acc > best_score + min_delta` | Cập nhật best, `counter = 0` |
| Ngược lại (bằng hoặc thấp hơn) | `counter += 1` |
| `counter >= patience` | `early_stop = True` → dừng train |

Điều kiện là **lớn hơn hẳn** (`>`), nên val_acc **bằng** best cũ vẫn tính là không cải thiện.

### 3.2 Vì sao cần early stopping?

- `num_epochs=30` chỉ là **giới hạn trên**, không phải số epoch thật sự chạy.
- Khi val_acc ngừng tăng, train tiếp chỉ làm model overfit và tốn thời gian.
- Kết hợp với lưu best checkpoint: model cuối cùng là bản ở epoch có val_acc cao nhất, không phải epoch cuối.

### 3.3 Mối quan hệ giữa best checkpoint và điểm dừng

Hai cơ chế cùng dùng điều kiện `val_acc > best`, nên **luôn đồng bộ**: epoch dừng = epoch best cuối cùng + `patience`.

| Thí nghiệm | Best epoch | Dừng ở epoch | = best + 5 |
|---|---|---|---|
| ResNet50 FE | 10 | 15 | ✓ |
| ResNet50 FT | 9 | 14 | ✓ |
| VGG16 FE | 12 | 17 | ✓ |
| DenseNet121 FE | 11 | 16 | ✓ |

---

## 4. Lưu checkpoint

```python
checkpoint = {
    "model_state_dict":     model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "epoch":       epoch,
    "val_acc":     val_acc,
    "model_name":  config.MODEL_NAME,
    "num_classes": config.NUM_CLASSES,
}
torch.save(checkpoint, path)
```

- Lưu cả `optimizer_state_dict` để có thể **train tiếp** từ checkpoint.
- Notebook đổi đường dẫn lưu bằng cách gán tạm `cfg.BEST_MODEL_PATH`, train xong thì trả lại giá trị cũ. Nhờ vậy 4 thí nghiệm không ghi đè lên nhau:

| Thí nghiệm | File |
|---|---|
| ResNet50 FE | `models/best_model_fe.pth` |
| ResNet50 FT | `models/best_model_ft.pth` |
| VGG16 FE | `models/best_model_vgg16.pth` |
| DenseNet121 FE | `models/best_model_densenet121.pth` |
| Chạy bằng `main.py` | `models/best_model.pth` |

> ⚠️ `model_name` trong checkpoint lấy từ `config.MODEL_NAME`. Notebook không cập nhật biến này, nên checkpoint VGG16 và DenseNet121 đều ghi `"resnet50"`. Trọng số vẫn đúng, chỉ phần metadata sai. Cách sửa: truyền `model_name` vào `save_checkpoint()` như một tham số.

---

## 5. TensorBoard (Exercise 3)

### 5.1 Những gì được log

```python
writer = SummaryWriter(log_dir=config.TENSORBOARD_LOG_DIR)
writer.add_scalars("Loss",     {"train": train_loss, "val": val_loss}, epoch)
writer.add_scalars("Accuracy", {"train": train_acc,  "val": val_acc},  epoch)
writer.add_scalar("Learning_Rate", learning_rate, epoch)
writer.close()
```

| Tag | Nội dung | Dùng để |
|---|---|---|
| `Loss/train`, `Loss/val` | Loss theo epoch | Phát hiện overfit: val loss tăng trong khi train loss giảm |
| `Accuracy/train`, `Accuracy/val` | Accuracy theo epoch | Theo dõi tiến độ, so khoảng cách train–val |
| `Learning_Rate` | LR (hằng số) | Sẵn sàng khi thêm LR scheduler |

### 5.2 Cách mở

```bash
# Từ thư mục gốc project
tensorboard --logdir=outputs/tensorboard_logs
# Mở trình duyệt: http://localhost:6006
```

Hoặc trong Jupyter:

```python
%load_ext tensorboard
%tensorboard --logdir ../outputs/tensorboard_logs/
```

### 5.3 ⚠️ Hạn chế: tất cả thí nghiệm dùng chung 1 thư mục log

Cả 4 lần train đều ghi vào `outputs/tensorboard_logs/`. Trên TensorBoard, các đường của FE, FT, VGG16, DenseNet121 bị **chồng lên nhau** trong cùng một run, khó phân biệt. Cách sửa là truyền `log_dir` riêng cho mỗi thí nghiệm:

```python
history_fe = train(model_fe, dataloaders, ...,
                   log_dir=os.path.join(config.TENSORBOARD_LOG_DIR, "resnet50_fe"))
history_ft = train(model_ft, dataloaders, ...,
                   log_dir=os.path.join(config.TENSORBOARD_LOG_DIR, "resnet50_ft"))
```

TensorBoard sẽ hiển thị mỗi thư mục con là một run riêng, có màu riêng, bật/tắt được.

---

## 6. Hyperparameters (Exercise 2)

### 6.1 Cấu hình đã dùng

| Hyperparameter | ResNet50 FE | ResNet50 FT | VGG16 FE | DenseNet121 FE |
|---|---|---|---|---|
| Learning rate | 0.001 | **0.0001** | 0.001 | 0.001 |
| Batch size | 32 | 32 | 32 | 32 |
| Max epochs | 30 | 30 | 30 | 30 |
| Optimizer | Adam | Adam | Adam | Adam |
| Early stopping patience | 5 | 5 | 5 | 5 |
| Image size | 224 | 224 | 224 | 224 |
| Seed | 42 | 42 | 42 | 42 |

Giữa FE và FT, ngoài chiến lược freeze, project đã chỉnh **learning rate** (0.001 → 0.0001) vì fine-tuning cần LR nhỏ để không phá feature pre-trained.

### 6.2 Ý nghĩa và ảnh hưởng của từng hyperparameter

| Tham số | Tăng lên thì | Giảm xuống thì |
|---|---|---|
| Learning rate | Hội tụ nhanh hơn nhưng dễ dao động / phân kỳ, FT dễ phá feature | Ổn định hơn nhưng chậm, dễ kẹt |
| Batch size | Gradient ổn định hơn, tốn VRAM, có thể generalize kém hơn | Gradient nhiễu hơn (có tác dụng regularize), ít VRAM |
| Patience | Cho model thêm thời gian, nguy cơ overfit | Dừng sớm, có thể dừng khi model vẫn đang cải thiện chậm |
| Max epochs | Chỉ là giới hạn trên khi có early stopping | Có thể cắt ngang trước khi hội tụ |

### 6.3 Cách thử hyperparameter khác

**Bằng dòng lệnh** (`main.py` ghi đè `config` từ argparse):

```bash
python main.py --mode train --model resnet50 --freeze --lr 0.01  --batch_size 32
python main.py --mode train --model resnet50 --freeze --lr 0.0001 --batch_size 32
python main.py --mode train --model resnet50 --freeze --lr 0.001 --batch_size 16
python main.py --mode train --model resnet50 --freeze --lr 0.001 --batch_size 64
python main.py --mode train --model resnet50 --freeze --optimizer sgd --lr 0.01
python main.py --mode train --model resnet50 --lr 0.0001 --patience 10        # FT, patience lớn hơn
```

**Trong notebook:** sửa dict `EXPERIMENT_CONFIG` (Notebook 2) hoặc `CONFIG` (Notebook 3).

> Với GPU RTX 3050 4GB, `batch_size=64` có thể bị thiếu VRAM khi fine-tuning ResNet50 hoặc chạy VGG16. Nếu gặp lỗi `CUDA out of memory`, hãy giảm batch size.

---

## 7. Log huấn luyện thực tế

### 7.1 Experiment 1 — ResNet50 Feature Extraction (LR 0.001)

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Ghi chú |
|---|---|---|---|---|---|
| 1 | 1.1811 | 54.78% | 0.9927 | 72.00% | ★ best |
| 2 | 0.8651 | 77.60% | 0.8228 | 74.86% | ★ best |
| 3 | 0.7198 | 79.74% | 0.7222 | 78.86% | ★ best |
| 4 | 0.5929 | 84.45% | 0.6382 | 77.14% | 1/5 |
| 5 | 0.5465 | 85.31% | 0.6457 | 78.86% | 2/5 |
| 6 | 0.4982 | 87.16% | 0.5613 | 80.00% | ★ best |
| 7 | 0.4869 | 85.02% | 0.5969 | 80.00% | 1/5 |
| 8 | 0.4450 | 88.16% | 0.5605 | 74.86% | 2/5 |
| 9 | 0.4296 | 88.02% | 0.5258 | 79.43% | 3/5 |
| 10 | 0.4027 | 88.30% | 0.5408 | **81.14%** | ★ best |
| 11 | 0.3967 | 88.73% | 0.5363 | 79.43% | 1/5 |
| 12 | 0.3767 | 89.44% | 0.5311 | 80.57% | 2/5 |
| 13 | 0.3595 | 89.44% | 0.5447 | 81.14% | 3/5 |
| 14 | 0.3370 | 90.73% | 0.4862 | 81.14% | 4/5 |
| 15 | 0.3347 | 90.16% | 0.5482 | 77.14% | 5/5 → 🛑 stop |

- Thời gian: **563.8s (9.4 phút)**, ~37s/epoch
- Hình: `outputs/history_feature_extraction.png`

**Nhận xét:** Train loss giảm đều nhưng val acc chững lại ở khoảng 79–81% từ epoch 6. Model chỉ có 8K tham số học được nên năng lực bị giới hạn bởi feature cố định của backbone. Khoảng cách train–val khoảng 9%, chưa overfit nặng.

### 7.2 Experiment 2 — ResNet50 Fine-tuning (LR 0.0001)

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Ghi chú |
|---|---|---|---|---|---|
| 1 | 1.1687 | 60.34% | 0.7385 | 79.43% | ★ best |
| 2 | 0.5349 | 85.59% | 0.4485 | 84.57% | ★ best |
| 3 | 0.3040 | 90.58% | 0.3654 | 84.57% | 1/5 |
| 4 | 0.2167 | 92.58% | 0.3220 | 86.86% | ★ best |
| 5 | 0.1562 | 95.01% | 0.3433 | 85.14% | 1/5 |
| 6 | 0.1514 | 95.58% | 0.3466 | 86.29% | 2/5 |
| 7 | 0.0983 | 97.15% | 0.4379 | 86.86% | 3/5 |
| 8 | 0.0597 | 98.72% | 0.4171 | 87.43% | ★ best |
| 9 | 0.0361 | 98.86% | 0.3218 | **90.29%** | ★ best |
| 10 | 0.0781 | 98.00% | 0.2803 | 89.14% | 1/5 |
| 11 | 0.0531 | 98.43% | 0.3267 | 85.71% | 2/5 |
| 12 | 0.0455 | 98.72% | 0.3664 | 89.14% | 3/5 |
| 13 | 0.0375 | 98.72% | 0.2629 | 88.57% | 4/5 |
| 14 | 0.0274 | 99.29% | 0.4190 | 86.86% | 5/5 → 🛑 stop |

- Thời gian: **613.4s (10.2 phút)**
- Hình: `outputs/history_fine_tuning.png`

**Nhận xét:**

- Học **nhanh hơn rất nhiều**: ngay epoch 1 val acc đã 79.43%, ngang mức FE đạt sau 6 epoch.
- Train acc lên tới 99.29%, train loss ~0.03 → model gần như thuộc lòng tập train. Khoảng cách train–val khoảng 9–13%, có dấu hiệu **overfit**. Dù vậy val acc vẫn cao hơn hẳn FE.
- Val loss thấp nhất là 0.2629 (epoch 13), so với 0.4862 của FE.

### 7.3 Experiment 3 — VGG16 Feature Extraction (LR 0.001)

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Ghi chú |
|---|---|---|---|---|---|
| 1 | 0.7954 | 65.62% | 0.5709 | 76.57% | ★ best |
| 2 | 0.4468 | 80.74% | 0.5756 | 79.43% | ★ best |
| 3 | 0.4056 | 84.74% | 0.5365 | 78.86% | 1/5 |
| 4 | 0.4047 | 84.74% | 0.5675 | 72.57% | 2/5 |
| 5 | 0.3746 | 86.59% | 0.5075 | 78.29% | 3/5 |
| 6 | 0.3858 | 84.17% | 0.5977 | 76.00% | 4/5 |
| 7 | 0.3540 | 87.02% | 0.5320 | 80.57% | ★ best |
| 8 | 0.3742 | 83.59% | 0.6025 | 80.57% | 1/5 |
| 9 | 0.3487 | 86.16% | 0.4691 | 82.29% | ★ best |
| 10 | 0.3346 | 86.45% | 0.4990 | 80.00% | 1/5 |
| 11 | 0.3372 | 86.45% | 0.4739 | 80.57% | 2/5 |
| 12 | 0.3599 | 85.16% | 0.4869 | **82.86%** | ★ best |
| 13 | 0.3412 | 86.16% | 0.4737 | 81.14% | 1/5 |
| 14 | 0.3874 | 85.31% | 0.5664 | 78.29% | 2/5 |
| 15 | 0.3362 | 89.44% | 0.5145 | 82.29% | 3/5 |
| 16 | 0.3527 | 85.45% | 0.5829 | 80.57% | 4/5 |
| 17 | 0.3221 | 86.88% | 0.5323 | 80.00% | 5/5 → 🛑 stop |

- Thời gian: **768.4s (12.8 phút)**
- Hình: `outputs/history_vgg16.png`

**Nhận xét:** VGG16 khởi động nhanh nhất (epoch 1 train loss 0.80, thấp hơn hẳn 2 model kia). Nguyên nhân là lớp classifier 4096 → 4 nhận feature đã qua 2 lớp FC pre-trained. Tuy nhiên train acc **đi ngang ở khoảng 84–89%** từ epoch 3. Dropout 0.5 trong 2 lớp FC vẫn hoạt động ở chế độ train, làm feature đầu vào của lớp cuối bị nhiễu, nên train acc dao động.

### 7.4 Experiment 4 — DenseNet121 Feature Extraction (LR 0.001)

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Ghi chú |
|---|---|---|---|---|---|
| 1 | 1.1947 | 48.93% | 0.9587 | 68.57% | ★ best |
| 2 | 0.8704 | 70.04% | 0.7739 | 72.57% | ★ best |
| 3 | 0.7287 | 75.46% | 0.6967 | 74.86% | ★ best |
| 4 | 0.6587 | 79.17% | 0.6467 | 76.00% | ★ best |
| 5 | 0.6081 | 78.32% | 0.6066 | 79.43% | ★ best |
| 6 | 0.5697 | 80.60% | 0.5924 | 79.43% | 1/5 |
| 7 | 0.5517 | 79.46% | 0.5649 | 77.14% | 2/5 |
| 8 | 0.4958 | 83.02% | 0.6044 | 74.86% | 3/5 |
| 9 | 0.4852 | 82.17% | 0.5787 | 79.43% | 4/5 |
| 10 | 0.4706 | 84.74% | 0.5146 | 81.71% | ★ best |
| 11 | 0.4595 | 83.17% | 0.4762 | **85.14%** | ★ best |
| 12 | 0.4756 | 81.74% | 0.5483 | 80.57% | 1/5 |
| 13 | 0.4367 | 85.02% | 0.4722 | 83.43% | 2/5 |
| 14 | 0.4510 | 84.45% | 0.4549 | 81.14% | 3/5 |
| 15 | 0.4090 | 85.31% | 0.4850 | 80.00% | 4/5 |
| 16 | 0.4046 | 85.73% | 0.4746 | 82.29% | 5/5 → 🛑 stop |

- Thời gian: **591.3s (9.9 phút)**
- Hình: `outputs/history_densenet121.png`

**Nhận xét:** DenseNet121 khởi động chậm nhất (epoch 1 chỉ 48.93% train acc), vì lớp cuối chỉ có 4,100 tham số với 1024 feature. Tuy vậy model cải thiện đều và đạt val acc cao nhất trong nhóm FE (85.14%). Train acc (~85%) xấp xỉ val acc, nên gần như **không overfit**.

### 7.5 Tổng hợp quá trình train

| Thí nghiệm | Epochs chạy | Best epoch | Best Val Acc | Max Train Acc | Min Val Loss | Thời gian |
|---|---|---|---|---|---|---|
| ResNet50 FE | 15/30 | 10 | 81.14% | 90.73% | 0.4862 | 9.4 phút |
| ResNet50 FT | 14/30 | 9 | **90.29%** | 99.29% | **0.2629** | 10.2 phút |
| VGG16 FE | 17/30 | 12 | 82.86% | 89.44% | 0.4691 | 12.8 phút |
| DenseNet121 FE | 16/30 | 11 | 85.14% | 85.73% | 0.4549 | 9.9 phút |

Cả 4 thí nghiệm đều **kích hoạt early stopping** trong khoảng epoch 14–17, tiết kiệm khoảng 45–53% số epoch so với chạy đủ 30.

Hình so sánh FE và FT: `outputs/fe_vs_ft_comparison.png`

### 7.6 Về thời gian mỗi epoch

Thời gian thông thường mỗi epoch: VGG16 ~28s, DenseNet121 ~26s, ResNet50 ~37–40s. Một số epoch lên tới 100–117s là do máy bị chậm tạm thời (laptop chạy tác vụ khác, GPU hạ xung), không phải do model.

Ở chế độ FE, backbone vẫn phải chạy forward đầy đủ cho mỗi ảnh, nên thời gian/epoch **không giảm tương ứng** với số tham số train. Do đó các nhận định trong notebook kiểu "VGG16 chậm hơn 5 lần" hay "DenseNet nhanh hơn 3 lần" không đúng với số đo thực tế. Nút thắt chính là đọc ảnh và augmentation trên CPU (`num_workers=0` trên Windows).

---

## 8. Reproducibility

`set_seed(42)` cố định:

```python
random.seed(42); np.random.seed(42)
torch.manual_seed(42); torch.cuda.manual_seed_all(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```

Seed giữ cho split train/val, thứ tự shuffle và khởi tạo lớp classifier giống nhau giữa các lần chạy. Kết quả vẫn có thể lệch nhẹ do một số phép toán GPU không hoàn toàn deterministic.
