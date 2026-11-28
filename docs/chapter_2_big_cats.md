# Chapter 2 — Big Cats Classification với Pre-trained CNN

Chương này trình bày **cơ sở lý thuyết** cho Lab 2: mạng tích chập (CNN), học chuyển giao (Transfer Learning), ba kiến trúc ResNet50, VGG16, DenseNet121, và các kỹ thuật hỗ trợ huấn luyện được dùng trong project. Phần cài đặt và kết quả nằm ở các file [model.md](model.md), [training.md](training.md), [evaluation.md](evaluation.md).

---

## 1. Bài toán phân loại ảnh

**Đầu vào:** ảnh RGB, sau tiền xử lý là tensor `3 × 224 × 224`.
**Đầu ra:** một trong 4 nhãn `{cheetah, leopard, lion, tiger}`.

Model là một hàm `f(x; θ)` trả về vector **logits** `z ∈ ℝ⁴`. Logits được chuyển thành xác suất bằng softmax:

```
p_k = exp(z_k) / Σ_j exp(z_j)
```

Dự đoán là class có xác suất (hay logit) lớn nhất: `ŷ = argmax_k z_k`.

### 1.1 Vì sao bài toán này không tầm thường?

- **Khác biệt giữa các class nhỏ** (*fine-grained*): cheetah và leopard đều lông vàng đốm đen. Sư tử cái và báo săn cùng màu vàng nâu, cùng sống ở thảo nguyên.
- **Biến thể trong cùng class lớn:** tư thế, góc chụp, khoảng cách, ánh sáng, con non hay con trưởng thành, sư tử đực có bờm hay cái không bờm.
- **Nền ảnh** (thảo nguyên, rừng) có thể khiến model học theo nền thay vì học con vật.
- **Dữ liệu ít:** chỉ khoảng 200 ảnh/class.

---

## 2. Mạng nơ-ron tích chập (CNN)

### 2.1 Các thành phần cơ bản

| Lớp | Chức năng |
|---|---|
| **Convolution** | Trượt các bộ lọc (kernel) nhỏ, ví dụ 3×3, trên ảnh để phát hiện mẫu cục bộ: cạnh, góc, texture. Trọng số được dùng chung trên toàn ảnh nên số tham số ít |
| **ReLU** | Hàm kích hoạt `max(0, x)`, tạo tính phi tuyến |
| **Batch Normalization** | Chuẩn hóa đầu ra mỗi lớp theo mean/var của batch, giúp train ổn định và nhanh hơn |
| **Pooling** (Max / Average) | Giảm kích thước không gian, tăng vùng nhìn (receptive field), bất biến với dịch chuyển nhỏ |
| **Global Average Pooling** | Lấy trung bình mỗi feature map thành 1 số, biến `C×H×W` thành vector `C` chiều |
| **Fully Connected (Linear)** | Kết hợp các feature để ra logits cho từng class |
| **Dropout** | Tắt ngẫu nhiên một tỉ lệ nơ-ron khi train, chống overfit |

### 2.2 CNN học theo tầng (hierarchical features)

| Tầng | Feature học được | Ví dụ với mèo lớn |
|---|---|---|
| Đầu (layer1–2) | Cạnh, màu, gradient | Đường viền, mảng màu vàng/cam |
| Giữa (layer3) | Texture, mẫu lặp lại | Đốm tròn, đốm hoa hồng, vằn sọc |
| Cuối (layer4) | Bộ phận, khái niệm | Mặt mèo, bờm, thân hình |

Đây là cơ sở cho Transfer Learning: **tầng đầu mang tính tổng quát**, dùng lại được cho hầu hết các bài toán ảnh. **Tầng cuối mang tính đặc thù** cho bài toán gốc, nên cần điều chỉnh.

---

## 3. Transfer Learning

### 3.1 Khái niệm

Transfer Learning là dùng lại kiến thức một model đã học từ **bài toán nguồn** (source task) để giải **bài toán đích** (target task).

- **Nguồn:** ImageNet-1K, khoảng 1.28 triệu ảnh, 1000 class (trong đó có cả cheetah, leopard, lion, tiger).
- **Đích:** 876 ảnh, 4 class mèo lớn.

### 3.2 Vì sao hiệu quả?

1. **Dữ liệu ít:** train từ đầu một ResNet50 (23.5M tham số) trên 876 ảnh chắc chắn overfit. Pre-trained weights là một điểm khởi đầu rất tốt.
2. **Domain gần nhau:** cả hai đều là ảnh tự nhiên, feature ImageNet phù hợp ngay.
3. **Tiết kiệm tài nguyên:** train ImageNet từ đầu cần nhiều GPU trong nhiều ngày. Ở đây chỉ cần khoảng 10 phút trên GPU laptop.

### 3.3 Ba mức độ Transfer Learning

| Chiến lược | Phần train | Khi nào dùng |
|---|---|---|
| **Feature Extraction** | Chỉ lớp phân loại mới | Dữ liệu rất ít, domain giống nguồn, máy yếu |
| **Fine-tuning một phần** | Vài khối cuối + lớp phân loại | Dữ liệu vừa phải, muốn accuracy cao hơn |
| **Fine-tuning toàn bộ** | Tất cả các lớp | Dữ liệu nhiều, hoặc domain khác xa nguồn (ảnh y tế, vệ tinh) |

| | Dữ liệu ít | Dữ liệu nhiều |
|---|---|---|
| **Domain giống nguồn** | Feature Extraction | Fine-tune một phần / toàn bộ |
| **Domain khác nguồn** | Fine-tune vài lớp, cẩn thận overfit | Fine-tune toàn bộ |

Bài này thuộc ô **"dữ liệu ít, domain giống"**. Theo bảng thì Feature Extraction là lựa chọn an toàn. Nhưng thực nghiệm cho thấy fine-tune một phần với LR nhỏ còn tốt hơn (94.74% so với 86.84%).

### 3.4 Kỹ thuật freeze trong PyTorch

```python
for p in model.parameters():
    p.requires_grad = False        # không tính gradient, optimizer không cập nhật
```

- Tham số bị freeze thì không cần lưu gradient, nên tiết kiệm bộ nhớ và thời gian backward.
- Forward vẫn phải chạy qua toàn bộ mạng, nên thời gian mỗi epoch không giảm nhiều.
- BatchNorm có **running statistics** không phải là tham số học, nên không bị ảnh hưởng bởi `requires_grad`. Muốn giữ nguyên thì phải đặt BN về `eval()`.

### 3.5 Learning rate khi fine-tune

Weights pre-trained đã ở gần một điểm tối ưu tốt. LR lớn sẽ đẩy chúng đi xa, gây **catastrophic forgetting** (quên kiến thức cũ). Quy tắc thường dùng: LR fine-tune nhỏ hơn LR train từ đầu khoảng 10–100 lần. Project dùng 0.0001 cho FT và 0.001 cho FE.

---

## 4. Ba kiến trúc được sử dụng

### 4.1 VGG16 (Simonyan & Zisserman, 2014)

**Ý tưởng:** chỉ dùng conv 3×3 chồng liên tiếp. Hai conv 3×3 có vùng nhìn tương đương một conv 5×5 nhưng ít tham số hơn và có thêm một lớp phi tuyến.

```
Input 224×224×3
→ [conv3-64 ×2]  → maxpool → 112×112
→ [conv3-128 ×2] → maxpool → 56×56
→ [conv3-256 ×3] → maxpool → 28×28
→ [conv3-512 ×3] → maxpool → 14×14
→ [conv3-512 ×3] → maxpool → 7×7×512
→ FC 4096 → FC 4096 → FC 1000
```

- **Ưu:** đơn giản, dễ hiểu, feature mạnh, thường dùng làm baseline.
- **Nhược:** 138M tham số, trong đó khoảng 74% nằm ở lớp FC đầu tiên (25088×4096). Nặng, tốn bộ nhớ, dễ overfit. Không có skip connection nên khó làm sâu hơn.

### 4.2 ResNet50 (He et al., 2015)

**Vấn đề:** mạng càng sâu thì lẽ ra càng mạnh. Nhưng thực tế mạng thường rất sâu lại train kém hơn mạng nông (*degradation problem*) do gradient bị suy giảm khi lan ngược qua nhiều lớp.

**Giải pháp — Residual learning:**

```
y = F(x) + x
```

Thay vì học trực tiếp ánh xạ `H(x)`, khối chỉ học phần dư `F(x) = H(x) − x`. Nếu lớp đó không cần thiết, model chỉ cần đẩy `F(x) → 0` (ánh xạ đồng nhất). Đường tắt `+ x` cho gradient đi thẳng về các lớp đầu.

**Bottleneck block** (dùng trong ResNet50):

```
x → Conv1×1 (giảm kênh) → BN → ReLU
  → Conv3×3             → BN → ReLU
  → Conv1×1 (tăng kênh) → BN
  → (+ x) → ReLU
```

Cấu trúc: `conv1 → layer1 (3 block) → layer2 (4) → layer3 (6) → layer4 (3) → GAP → fc`.

- **Ưu:** sâu nhưng train ổn định; dùng GAP thay cho FC lớn nên ít tham số hơn VGG (25.6M); là lựa chọn mặc định phổ biến.
- **Nhược:** nặng hơn DenseNet; `layer3` và `layer4` chiếm phần lớn tham số.

### 4.3 DenseNet121 (Huang et al., 2017)

**Ý tưởng — Dense connectivity:** trong một dense block, lớp thứ `l` nhận **concat** đầu ra của tất cả các lớp trước:

```
x_l = H_l([x_0, x_1, ..., x_{l-1}])
```

- Mỗi lớp chỉ sinh thêm ít kênh (**growth rate** k = 32), vì nó đã có sẵn feature của các lớp trước.
- **Transition layer** (BN → Conv1×1 → AvgPool) giữa các block giúp giảm số kênh và kích thước.
- Cấu trúc DenseNet121: 4 dense block gồm 6, 12, 24, 16 lớp.

So sánh với ResNet: ResNet **cộng** (`+`) feature, DenseNet **nối** (concat) feature. Concat giữ nguyên thông tin từ các tầng trước, nên feature được tái sử dụng tối đa.

- **Ưu:** rất ít tham số (8M); gradient lan tốt; khó overfit; hiệu quả trên dữ liệu nhỏ.
- **Nhược:** concat liên tục tạo nhiều feature map trung gian, tốn bộ nhớ khi train; cấu trúc phức tạp hơn.

### 4.4 Tóm tắt

| | VGG16 | ResNet50 | DenseNet121 |
|---|---|---|---|
| Năm | 2014 | 2015 | 2017 |
| Độ sâu | 16 | 50 | 121 |
| Tham số | 138.4M | 25.6M | 8.0M |
| Kết nối đặc trưng | Tuần tự | Cộng (residual) | Nối (dense) |
| Đầu phân loại | 3 lớp FC (25088 → 4096 → 4096 → 1000) | GAP + 1 FC (2048 → 1000) | GAP + 1 FC (1024 → 1000) |
| Kết quả bài này (FE) | 87.72% | 86.84% | **90.35%** |
| Kết quả bài này (FT) | — | **94.74%** | — |

---

## 5. Kỹ thuật hỗ trợ huấn luyện

### 5.1 Data Augmentation

Tạo biến thể ngẫu nhiên của ảnh train trong mỗi epoch, để model gặp nhiều phiên bản khác nhau của cùng một ảnh. Đây là cách chống overfit khi dữ liệu ít. Nguyên tắc: phép biến đổi **không được làm đổi nhãn**.

- Lật ngang: hợp lý, vì con vật quay trái hay phải vẫn là cùng loài.
- Lật dọc: không hợp lý, vì ảnh động vật lộn ngược không xuất hiện trong thực tế.
- Đổi màu mạnh (hue): cần cẩn thận, vì màu lông là đặc trưng phân biệt.

### 5.2 Chuẩn hóa theo ImageNet

`x' = (x − mean) / std` với mean = `[0.485, 0.456, 0.406]`, std = `[0.229, 0.224, 0.225]`. Đầu vào cần cùng phân phối với dữ liệu model đã được train.

### 5.3 Cross-Entropy Loss

```
L = − Σ_k y_k · log(p_k) = − log(p_true)
```

Loss phạt nặng khi model tự tin dự đoán sai. Với 4 class, model đoán đều (`p = 0.25`) có loss `ln 4 ≈ 1.386`. Đây là mốc để kiểm tra loss ở epoch đầu.

### 5.4 Adam Optimizer

Adam kết hợp momentum (trung bình động của gradient) và RMSProp (trung bình động của bình phương gradient), nên mỗi tham số có một bước cập nhật riêng. Adam ít nhạy với LR ban đầu và hội tụ nhanh, phù hợp làm mặc định.

### 5.5 Train / Validation / Test

| Tập | Vai trò |
|---|---|
| Train | Cập nhật trọng số |
| Validation | Chọn checkpoint, quyết định early stopping, chỉnh hyperparameter |
| Test | Đánh giá **một lần** ở cuối, không được dùng để ra bất kỳ quyết định nào trong lúc train |

Nếu dùng tập test để chọn model, kết quả test sẽ lạc quan hơn thực tế (*data leakage*).

### 5.6 Overfitting và Early Stopping

**Overfitting:** model thuộc lòng tập train (train acc rất cao) nhưng kém trên dữ liệu mới (val acc thấp hơn nhiều hoặc giảm dần).

**Early stopping:** theo dõi val acc, dừng khi không cải thiện sau `patience` epoch, và giữ lại checkpoint tốt nhất. Đây là một dạng regularization, vì nó giới hạn số bước tối ưu.

### 5.7 Overfitting nhìn từ log của bài

| Model | Max Train Acc | Best Val Acc | Khoảng cách | Đánh giá |
|---|---|---|---|---|
| ResNet50 FE | 90.73% | 81.14% | 9.6% | Nhẹ |
| ResNet50 FT | 99.29% | 90.29% | 9.0% | Train acc gần 100%, có overfit nhưng val vẫn cao nhất |
| VGG16 FE | 89.44% | 82.86% | 6.6% | Nhẹ |
| DenseNet121 FE | 85.73% | 85.14% | 0.6% | Gần như không overfit |

> Val acc ở bài này bị kéo thấp do validation có augmentation, nên khoảng cách thật có thể nhỏ hơn (xem [data.md](data.md) §5.2).

---

## 6. Các chỉ số đánh giá

| Chỉ số | Công thức | Ý nghĩa |
|---|---|---|
| Accuracy | (số đúng) / (tổng) | Tổng quan, phù hợp khi các class cân bằng |
| Precision | TP / (TP + FP) | Độ "đáng tin" khi model gán một nhãn |
| Recall | TP / (TP + FN) | Khả năng "bắt" hết ảnh của một class |
| F1 | 2PR / (P + R) | Cân bằng P và R |
| Confusion Matrix | Ma trận đếm (thật × dự đoán) | Cho biết model nhầm class nào thành class nào |

Với tập test 114 ảnh, mỗi ảnh tương ứng khoảng 0.88% accuracy. Cần cẩn thận khi kết luận model nào hơn model nào nếu chênh lệch chỉ vài ảnh.

---

## 7. Tóm tắt chương

- CNN học feature theo tầng, từ chung (cạnh, màu) đến riêng (bộ phận, khái niệm).
- Transfer Learning dùng lại feature từ ImageNet, giải quyết vấn đề thiếu dữ liệu.
- Feature Extraction chỉ train lớp cuối, nhanh và an toàn. Fine-tuning tinh chỉnh thêm các tầng cuối với LR nhỏ, cho accuracy cao hơn.
- VGG16 đơn giản nhưng nặng; ResNet50 dùng skip connection để train mạng sâu; DenseNet121 nối feature, ít tham số mà hiệu quả.
- Augmentation, chuẩn hóa ImageNet, Cross-Entropy, Adam và Early Stopping là các thành phần chuẩn của pipeline.

---

## Tài liệu tham khảo

1. K. Simonyan, A. Zisserman. *Very Deep Convolutional Networks for Large-Scale Image Recognition*. ICLR 2015. arXiv:1409.1556.
2. K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition*. CVPR 2016. arXiv:1512.03385.
3. G. Huang, Z. Liu, L. van der Maaten, K. Q. Weinberger. *Densely Connected Convolutional Networks*. CVPR 2017. arXiv:1608.06993.
4. J. Deng et al. *ImageNet: A Large-Scale Hierarchical Image Database*. CVPR 2009.
5. J. Yosinski, J. Clune, Y. Bengio, H. Lipson. *How transferable are features in deep neural networks?* NeurIPS 2014. arXiv:1411.1792.
6. D. P. Kingma, J. Ba. *Adam: A Method for Stochastic Optimization*. ICLR 2015. arXiv:1412.6980.
7. S. Ioffe, C. Szegedy. *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*. ICML 2015.
8. PyTorch Documentation — `torchvision.models`: https://pytorch.org/vision/stable/models.html
9. PyTorch Tutorial — Transfer Learning for Computer Vision: https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html
