# Evaluation — Đánh giá và so sánh mô hình

Tài liệu trình bày cách đánh giá mô hình trên tập test, kết quả chi tiết của từng model (accuracy, precision, recall, F1, confusion matrix), bảng so sánh tổng hợp và phân tích. Code nằm trong `src/evaluate.py` và `src/utils.py`. Số liệu lấy từ Notebook 2 và Notebook 3.

Phần này tương ứng với **Step 7 (Evaluate the Model)** và phần so sánh của **Exercise 1** trong đề Lab 2.

---

## 1. Quy trình đánh giá

### 1.1 Load lại best checkpoint

```python
model = get_model('densenet121', num_classes=4, freeze=True)
load_checkpoint(model, path='models/best_model_densenet121.pth')
```

Phải load lại checkpoint vì sau khi train xong, model trong RAM đang ở **epoch cuối** (epoch bị early stop), không phải epoch tốt nhất. Ví dụ ResNet50 FE dừng ở epoch 15 với val acc 77.14%, nhưng checkpoint lưu epoch 10 với val acc 81.14%.

Log load checkpoint thực tế:

```
best_model_fe.pth           (Epoch 10, Val Acc: 81.1429)
best_model_ft.pth           (Epoch 9,  Val Acc: 90.2857)
best_model_vgg16.pth        (Epoch 12, Val Acc: 82.8571)
best_model_densenet121.pth  (Epoch 11, Val Acc: 85.1429)
```

### 1.2 `evaluate()` — inference trên test set

```python
model.eval()
with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images.to(device))
        _, predicted = torch.max(outputs, 1)     # lớp có logit lớn nhất
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
overall_acc = accuracy_score(all_labels, all_preds) * 100
```

Trả về `(y_true, y_pred, accuracy)`.

### 1.3 `generate_report()` — báo cáo chi tiết

Dùng `sklearn.metrics.classification_report(digits=4)` và in confusion matrix dạng số.

### 1.4 `plot_confusion_matrix()` — heatmap

Dùng `seaborn.heatmap(cmap="Blues", annot=True)`. Hàng là **nhãn thật**, cột là **nhãn dự đoán**.

### 1.5 `full_evaluation()`

Gộp 3 bước trên, dùng trong `main.py --mode eval`. Lưu hình vào `outputs/confusion_matrix.png`.

---

## 2. Các chỉ số đánh giá

Với một class `c`:

| Ký hiệu | Ý nghĩa |
|---|---|
| TP | Ảnh thuộc `c`, dự đoán đúng là `c` |
| FP | Ảnh **không** thuộc `c` nhưng bị dự đoán là `c` |
| FN | Ảnh thuộc `c` nhưng bị dự đoán thành class khác |

| Chỉ số | Công thức | Ý nghĩa |
|---|---|---|
| Accuracy | Đúng / Tổng | Tỉ lệ dự đoán đúng trên toàn bộ tập |
| Precision | TP / (TP + FP) | Khi model nói "là c", bao nhiêu % đúng |
| Recall | TP / (TP + FN) | Trong các ảnh thật sự là c, model bắt được bao nhiêu % |
| F1-score | 2·P·R / (P + R) | Trung bình điều hòa của P và R |
| Support | — | Số ảnh thật của class đó trong tập test |
| Macro avg | Trung bình cộng các class | Coi mọi class quan trọng như nhau |
| Weighted avg | Trung bình có trọng số theo support | Tính đến số lượng ảnh mỗi class |

Tập test có 114 ảnh: cheetah 24, leopard 30, lion 30, tiger 30.

---

## 3. Kết quả từng mô hình

### 3.1 ResNet50 — Feature Extraction

**Test Accuracy: 86.84%** (99/114 ảnh đúng)

```
              precision    recall  f1-score   support
     cheetah     0.7917    0.7917    0.7917        24
     leopard     0.8667    0.8667    0.8667        30
        lion     0.8621    0.8333    0.8475        30
       tiger     0.9355    0.9667    0.9508        30
    accuracy                         0.8684       114
   macro avg     0.8640    0.8646    0.8642       114
weighted avg     0.8678    0.8684    0.8680       114
```

Confusion matrix (hàng = thật, cột = dự đoán):

|  | cheetah | leopard | lion | tiger |
|---|---|---|---|---|
| **cheetah** | **19** | 3 | 2 | 0 |
| **leopard** | 2 | **26** | 1 | 1 |
| **lion** | 3 | 1 | **25** | 1 |
| **tiger** | 0 | 0 | 1 | **29** |

Hình: `outputs/cm_resnet50.png`

- Class yếu nhất: **cheetah** (F1 0.79). 3 ảnh cheetah bị nhầm thành leopard, 2 ảnh thành lion.
- Class tốt nhất: **tiger** (F1 0.95).

### 3.2 ResNet50 — Fine-tuning

**Test Accuracy: 94.74%** (108/114 ảnh đúng)

Notebook 2 chỉ chạy `evaluate()` cho model này (không gọi `generate_report()`), nên chưa có classification report và confusion matrix. Để bổ sung, chạy thêm:

```python
from src.evaluate import generate_report
from src.utils import plot_confusion_matrix
generate_report(ft_y_true, ft_y_pred)
plot_confusion_matrix(ft_y_true, ft_y_pred, config.CLASS_NAMES,
                      save_path=os.path.join(config.OUTPUTS_DIR, 'cm_resnet50_ft.png'))
```

Hình so sánh FE và FT trên test: `outputs/final_comparison.png`

### 3.3 VGG16 — Feature Extraction

**Test Accuracy: 87.72%** (100/114 ảnh đúng)

```
              precision    recall  f1-score   support
     cheetah     0.8000    0.8333    0.8163        24
     leopard     0.9615    0.8333    0.8929        30
        lion     0.8333    0.8333    0.8333        30
       tiger     0.9091    1.0000    0.9524        30
    accuracy                         0.8772       114
   macro avg     0.8760    0.8750    0.8737       114
weighted avg     0.8800    0.8772    0.8767       114
```

|  | cheetah | leopard | lion | tiger |
|---|---|---|---|---|
| **cheetah** | **20** | 1 | 3 | 0 |
| **leopard** | 2 | **25** | 2 | 1 |
| **lion** | 3 | 0 | **25** | 2 |
| **tiger** | 0 | 0 | 0 | **30** |

Hình: `outputs/cm_vgg16.png`

- **Tiger recall 100%**: không bỏ sót ảnh hổ nào. Nhưng precision tiger chỉ 0.91, vì có 3 ảnh khác (1 leopard, 2 lion) bị gán nhầm thành tiger.
- **Leopard precision 0.96** (cao nhất), nhưng recall 0.83. Model "thận trọng" khi gán nhãn leopard, nên bỏ sót 5 ảnh.

### 3.4 DenseNet121 — Feature Extraction

**Test Accuracy: 90.35%** (103/114 ảnh đúng)

```
              precision    recall  f1-score   support
     cheetah     0.8214    0.9583    0.8846        24
     leopard     0.8750    0.9333    0.9032        30
        lion     0.9615    0.8333    0.8929        30
       tiger     0.9643    0.9000    0.9310        30
    accuracy                         0.9035       114
   macro avg     0.9056    0.9062    0.9029       114
weighted avg     0.9100    0.9035    0.9039       114
```

|  | cheetah | leopard | lion | tiger |
|---|---|---|---|---|
| **cheetah** | **23** | 1 | 0 | 0 |
| **leopard** | 1 | **28** | 0 | 1 |
| **lion** | 3 | 2 | **25** | 0 |
| **tiger** | 1 | 1 | 1 | **27** |

Hình: `outputs/cm_densenet121.png`

- **Cheetah recall 95.83%**, cao nhất trong 3 model (chỉ sót 1/24).
- Các F1 đều từ 0.88 trở lên, **cân bằng nhất** giữa các class.
- Điểm yếu: lion recall 0.83 (5 ảnh lion bị nhầm sang cheetah/leopard). Tiger lần đầu bị nhầm sang 3 class khác.

---

## 4. Bảng so sánh tổng hợp

### 4.1 So sánh cả 4 thí nghiệm

| Model | Chiến lược | Trainable params | Best Val Acc | **Test Acc** | Macro F1 | Epochs | Thời gian train |
|---|---|---|---|---|---|---|---|
| ResNet50 | Feature Extraction | 8,196 | 81.14% | 86.84% | 0.8642 | 15 | 9.4 phút |
| ResNet50 | **Fine-tuning** | 22,071,300 | **90.29%** | **94.74%** | — | 14 | 10.2 phút |
| VGG16 | Feature Extraction | 16,388 | 82.86% | 87.72% | 0.8737 | 17 | 12.8 phút |
| DenseNet121 | Feature Extraction | 4,100 | 85.14% | 90.35% | 0.9029 | 16 | 9.9 phút |

Hình: `outputs/model_test_comparison.png` (3 model FE), `outputs/final_comparison.png` (FE và FT).

> ⚠️ **Lỗi trong bảng của Notebook 3:** dòng ResNet50 hiện Best Val Acc "-", Epochs Run "-" và **Early Stopped "No"**. Lý do là biến `history_fe` chỉ tồn tại trong Notebook 2. Số đúng là 81.14%, 15 epochs, Early Stopped **Yes (epoch 15)**, như bảng trên.

### 4.2 So sánh F1-score theo từng class (3 model Feature Extraction)

| Class | ResNet50 | VGG16 | DenseNet121 |
|---|---|---|---|
| cheetah | 0.7917 | 0.8163 | **0.8846** |
| leopard | 0.8667 | 0.8929 | **0.9032** |
| lion | 0.8475 | 0.8333 | **0.8929** |
| tiger | **0.9508** | 0.9524 | 0.9310 |

DenseNet121 tốt nhất ở 3/4 class. Riêng tiger, VGG16 và ResNet50 nhỉnh hơn.

---

## 5. Phân tích

### 5.1 Model nào tốt nhất?

- **Xét tổng thể:** **ResNet50 Fine-tuning** (94.74%) thắng rõ, hơn model FE tốt nhất khoảng 4.4% (5 ảnh).
- **Xét riêng Feature Extraction:** **DenseNet121** (90.35%) tốt nhất, dù có ít tham số nhất (7M tổng, 4K trainable).
- Notebook 3 kết luận "DenseNet121 tốt nhất" là **chỉ đúng trong nhóm FE**. Cần ghi rõ để không bỏ qua kết quả Fine-tuning.

### 5.2 Fine-tuning vs Feature Extraction

Cùng kiến trúc ResNet50, Fine-tuning tăng test acc từ 86.84% lên 94.74% (+7.9%), với thời gian train gần như bằng nhau (10.2 so với 9.4 phút). Lý do:

- Ở FE, chỉ một lớp tuyến tính (8K tham số) học trên feature cố định. Năng lực mô hình bị giới hạn, train acc cũng chỉ lên được ~90%.
- Ở FT, `layer3` và `layer4` được điều chỉnh để tập trung vào chi tiết phân biệt 4 loài, như kiểu đốm đặc (cheetah) hay đốm hoa hồng (leopard).
- Cái giá là FT overfit hơn (train 99.29%). Nhưng LR nhỏ cùng early stopping giữ cho val/test acc vẫn cao.

### 5.3 VGG16 — nặng nhất nhưng không tốt nhất

VGG16 có 134M tham số (gấp ~19 lần DenseNet121) nhưng test acc chỉ 87.72%, chênh ResNet50 FE đúng **1 ảnh**. Ở chế độ FE, "sức mạnh" của VGG16 không được dùng hết, vì chỉ lớp cuối cùng được train. Kiến trúc nặng còn đồng nghĩa file weights 528 MB và tốn VRAM.

### 5.4 Các cặp class hay nhầm

Cộng dồn 3 confusion matrix FE:

| Nhầm (thật → dự đoán) | ResNet50 | VGG16 | DenseNet121 | Tổng |
|---|---|---|---|---|
| **lion → cheetah** | 3 | 3 | 3 | **9** |
| cheetah → leopard | 3 | 1 | 1 | 5 |
| leopard → cheetah | 2 | 2 | 1 | 5 |
| cheetah → lion | 2 | 3 | 0 | 5 |
| leopard → lion | 1 | 2 | 0 | 3 |
| lion → tiger | 1 | 2 | 0 | 3 |

- **Lion → cheetah** là lỗi **ổn định nhất**: cả 3 model đều nhầm đúng 3 ảnh. Có thể đó là cùng một nhóm ảnh, như sư tử cái hoặc sư tử non (không có bờm, lông vàng giống báo săn), hoặc ảnh chụp xa trên nền thảo nguyên. Nên mở các ảnh này ra xem trực tiếp.
- **Cheetah ↔ leopard**: đúng như dự đoán, vì cả hai đều có lông vàng đốm đen. Sự khác biệt (đốm đặc hay đốm hoa hồng) là chi tiết nhỏ, khó thấy khi ảnh resize về 224×224.
- **Tiger** ít bị nhầm nhất ở cả 3 model, vì vằn sọc là đặc trưng rất riêng.

### 5.5 Vì sao test acc cao hơn val acc?

| Model | Best Val Acc | Test Acc | Chênh lệch |
|---|---|---|---|
| ResNet50 FE | 81.14% | 86.84% | +5.7% |
| ResNet50 FT | 90.29% | 94.74% | +4.5% |
| VGG16 FE | 82.86% | 87.72% | +4.9% |
| DenseNet121 FE | 85.14% | 90.35% | +5.2% |

Thông thường test acc **thấp hơn hoặc bằng** val acc. Ở đây ngược lại, nhất quán ở cả 4 model, vì 2 lý do:

1. **Tập validation bị áp augmentation** (lật, xoay, đổi màu ngẫu nhiên), trong khi tập test thì không. Ảnh val khó hơn ảnh test (chi tiết: [data.md](data.md), mục 5.2).
2. **Tập test nhỏ** (114 ảnh), có thể chứa nhiều ảnh dễ hơn trung bình.

### 5.6 Độ tin cậy của so sánh

Mỗi ảnh test = 0.88%. Một số chênh lệch thực ra rất nhỏ:

| So sánh | Chênh lệch | Số ảnh |
|---|---|---|
| VGG16 vs ResNet50 FE | 0.88% | 1 ảnh → **coi như ngang nhau** |
| DenseNet121 vs VGG16 | 2.63% | 3 ảnh |
| ResNet50 FT vs DenseNet121 | 4.39% | 5 ảnh |
| ResNet50 FT vs ResNet50 FE | 7.90% | 9 ảnh → khác biệt rõ |

Muốn kết luận chắc chắn hơn nên: chạy nhiều seed rồi lấy trung bình ± độ lệch chuẩn, hoặc dùng k-fold cross-validation.

---

## 6. Kết luận

1. **Transfer Learning hiệu quả với dataset nhỏ:** chỉ với 876 ảnh train, cả 4 cấu hình đều đạt trên 86% test acc, mỗi lần train dưới 13 phút trên GPU laptop.
2. **Fine-tuning > Feature Extraction:** ResNet50 FT đạt **94.74%**, cao nhất toàn bài.
3. **Trong nhóm FE, DenseNet121 hiệu quả nhất:** accuracy cao nhất (90.35%), F1 cân bằng nhất giữa các class, nhẹ nhất (7M params, file weights 30.8 MB).
4. **Model to hơn không có nghĩa là tốt hơn:** VGG16 có 134M params nhưng chỉ ngang ResNet50 FE.
5. **Lỗi chính** là nhầm giữa các loài lông vàng (lion ↔ cheetah, cheetah ↔ leopard). Tiger được nhận diện tốt nhất.

---

## 7. Hướng cải thiện

| Hướng | Mô tả | Kỳ vọng |
|---|---|---|
| Sửa val transform | Val dùng test transform | Val acc phản ánh đúng, chọn checkpoint chính xác hơn |
| Fine-tune DenseNet121 | Model FE tốt nhất, thêm FT với LR 1e-4 | Có thể vượt ResNet50 FT |
| Freeze BatchNorm khi FE | `bn.eval()` cho backbone | FE ổn định hơn |
| LR Scheduler | `ReduceLROnPlateau` hoặc `CosineAnnealingLR` | Hội tụ tốt hơn ở cuối |
| Tăng patience cho FT | 7–10 | FT có thêm thời gian, val acc vẫn đang dao động gần đỉnh |
| Augmentation phù hợp | `RandomResizedCrop`, giảm `hue` | Giữ màu lông, đa dạng hóa vị trí con vật |
| Grad-CAM | Xem model nhìn vào vùng nào | Kiểm tra model nhìn vào con vật hay nhìn vào nền |
| Nhiều seed / k-fold | Lặp lại thí nghiệm | Kết luận đáng tin hơn với tập test nhỏ |
