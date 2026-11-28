# TRAINING – HUẤN LUYỆN MÔ HÌNH CNN TRÊN FASHION-MNIST

## 1. Mục đích

Giai đoạn huấn luyện có nhiệm vụ cho mô hình `FashionCNN` học từ 54.000 ảnh Train, sau mỗi vòng học thì kiểm tra lại trên 6.000 ảnh Validation, và lưu lại phiên bản mô hình tốt nhất để dùng cho bước đánh giá. Toàn bộ quá trình được thực hiện trong Notebook `02_model_training.ipynb`, phần xử lý chính nằm ở tệp `src/trainer.py`.

Kết quả của giai đoạn này gồm một tệp trọng số `models/best_model.pth`, một bảng lịch sử huấn luyện `outputs/tables/02_training_history.csv` và biểu đồ đường cong học tập `outputs/figures/02_training_history.png`.

## 2. Các siêu tham số huấn luyện

Tất cả siêu tham số được khai báo trong tệp `src/config.py` để các notebook và `main.py` dùng chung:

```python
SEED = 42                 # Seed để tái lập kết quả
BATCH_SIZE = 64           # Kích thước batch
NUM_EPOCHS = 30           # Số epoch tối đa
LEARNING_RATE = 1e-3      # Learning rate khởi đầu (AdamW)
WEIGHT_DECAY = 1e-4       # Regularization L2 của AdamW
VAL_SPLIT = 0.1           # 10% tập train dùng làm tập validation
EARLY_STOP_PATIENCE = 5   # Dừng sớm nếu val_loss không giảm sau 5 epoch
```

Ý nghĩa của từng tham số như sau:

| Tham số | Giá trị | Ý nghĩa |
|---|---:|---|
| `SEED` | 42 | Cố định các phép ngẫu nhiên để chạy lại ra cùng kết quả |
| `BATCH_SIZE` | 64 | Mỗi lần cập nhật trọng số dùng 64 ảnh |
| `NUM_EPOCHS` | 30 | Số vòng học tối đa trên toàn bộ tập Train |
| `LEARNING_RATE` | 0,001 | Bước cập nhật trọng số ban đầu |
| `WEIGHT_DECAY` | 0,0001 | Hệ số phạt trọng số lớn, giúp chống overfitting |
| `VAL_SPLIT` | 0,1 | Tách 10% tập Train gốc làm Validation |
| `EARLY_STOP_PATIENCE` | 5 | Dừng sớm nếu 5 epoch liền không cải thiện |

Trong Notebook 02 có dùng hai tên `NUM_EPOCHS_EXTENDED` và `EARLY_STOP_PATIENCE_EXTENDED`. Đây là tên cũ được giữ lại để tương thích, giá trị của chúng trỏ về đúng `NUM_EPOCHS = 30` và `EARLY_STOP_PATIENCE = 5`.

## 3. Chuẩn bị trước khi huấn luyện

Mở Notebook `02_model_training.ipynb` và chạy cell đầu tiên:

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from IPython.display import display

from src import config, data, utils
from src.model import build_model
from src.trainer import Trainer, load_trained_model

utils.set_seed(config.SEED)
device = utils.get_device()
print('Thiết bị huấn luyện:', device)
```

Dòng `sys.path.insert(...)` thêm thư mục gốc của dự án vào đường dẫn tìm kiếm, nhờ đó notebook nằm trong `notebooks/` vẫn import được package `src`. Hàm `utils.set_seed(42)` cố định seed cho `random`, `numpy` và `torch`, đồng thời bật chế độ `cudnn.deterministic` để kết quả trên GPU có thể tái lập. Hàm `utils.get_device()` tự chọn thiết bị tốt nhất hiện có: `cuda` nếu máy có GPU NVIDIA, `mps` nếu là máy Mac chip Apple, còn lại là `cpu`.

Kết quả thực tế: thiết bị được chọn là **cuda**, tức là huấn luyện bằng GPU.

Tiếp theo tạo DataLoader cho tập Train và Validation:

```python
train_loader, val_loader, _ = data.get_dataloaders(
    batch_size=config.BATCH_SIZE,
    val_split=config.VAL_SPLIT,
    use_augmentation=True,
)
print(f'Số batch: train={len(train_loader)}, val={len(val_loader)}')
```

DataLoader thứ ba (tập Test) được bỏ qua bằng dấu `_`, vì tập Test chỉ được dùng một lần ở Notebook 03 sau khi huấn luyện xong. Kết quả in ra là **844 batch Train** và **47 batch Validation**. Con số 844 có được từ 54.000 / 64 = 843,75, làm tròn lên thành 844, nghĩa là mỗi epoch mô hình cập nhật trọng số 844 lần.

Sau đó tạo mô hình bằng `build_model()`. Mô hình có 871.530 tham số, chi tiết kiến trúc được trình bày trong `model.md`.

## 4. Hàm mất mát, Optimizer và Scheduler

Trước khi huấn luyện, cần chọn ba thành phần: hàm mất mát để đo mức độ sai, optimizer để cập nhật trọng số và scheduler để điều chỉnh tốc độ học.

```python
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=config.LEARNING_RATE,
    weight_decay=config.WEIGHT_DECAY,
)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=2
)
```

**Hàm mất mát `CrossEntropyLoss`** là lựa chọn chuẩn cho bài toán phân loại nhiều lớp. Hàm này nhận 10 logits từ mô hình, tự áp dụng Softmax để đổi thành xác suất, rồi tính mức phạt dựa trên xác suất mà mô hình gán cho lớp đúng. Xác suất của lớp đúng càng gần 1 thì loss càng gần 0.

**Optimizer `AdamW`** là biến thể của Adam, tự điều chỉnh bước cập nhật cho từng tham số. Khác với Adam thường, AdamW tách riêng phần Weight Decay ra khỏi gradient nên tác dụng chống overfitting rõ ràng hơn. Learning Rate ban đầu là 0,001 và Weight Decay là 0,0001.

**Scheduler `ReduceLROnPlateau`** theo dõi `val_loss` sau mỗi epoch. Nếu `val_loss` không cải thiện trong hơn 2 epoch liên tiếp (`patience=2`), Learning Rate sẽ bị nhân với 0,5 (`factor=0.5`), tức là giảm một nửa. Khi mô hình đã gần điểm tốt, bước cập nhật nhỏ hơn giúp mô hình tinh chỉnh kỹ hơn thay vì dao động quanh điểm đó.

## 5. Chạy huấn luyện

Sau khi có đủ các thành phần, tạo đối tượng `Trainer` và gọi hàm `fit()`:

```python
trainer = Trainer(model, criterion, optimizer, scheduler, device)
history = trainer.fit(
    train_loader,
    val_loader,
    epochs=config.NUM_EPOCHS_EXTENDED,             # 30
    patience=config.EARLY_STOP_PATIENCE_EXTENDED,  # 5
    save_path=config.BEST_MODEL_PATH,
)
```

Hàm `fit()` lặp tối đa 30 epoch. Trong mỗi epoch, chương trình thực hiện lần lượt các bước sau.

**Bước 1: Huấn luyện trên tập Train.** Hàm `train_one_epoch()` chuyển mô hình sang chế độ `model.train()` (bật Dropout), rồi với từng batch 64 ảnh sẽ thực hiện `zero_grad()` để xóa gradient cũ, cho ảnh đi qua mô hình, tính loss, gọi `backward()` để tính gradient và `step()` để cập nhật trọng số. Cuối epoch, chương trình tính `train_loss` và `train_acc` trung bình.

**Bước 2: Kiểm tra trên tập Validation.** Hàm `validate()` chuyển mô hình sang `model.eval()` (tắt Dropout) và chạy trong `torch.no_grad()` nên không tính gradient, không cập nhật trọng số. Kết quả là `val_loss` và `val_acc`.

**Bước 3: Cập nhật Learning Rate.** Gọi `scheduler.step(val_loss)` để scheduler quyết định có giảm Learning Rate hay không.

**Bước 4: Lưu checkpoint.** Nếu `val_loss` mới thấp hơn mức tốt nhất trước đó ít nhất 0,0001, chương trình lưu trọng số hiện tại vào `models/best_model.pth` kèm thông tin epoch, `val_loss`, `val_acc` và tên các lớp, đồng thời in dòng `-> Lưu model tốt nhất`.

**Bước 5: Kiểm tra dừng sớm.** Nếu `val_loss` không cải thiện, bộ đếm tăng thêm 1. Khi bộ đếm đạt 5, quá trình huấn luyện dừng lại (Early Stopping) dù chưa chạy hết 30 epoch.

Hàm `fit()` trả về biến `history` là một dict gồm 4 danh sách `train_loss`, `train_acc`, `val_loss`, `val_acc`, mỗi danh sách có một giá trị cho mỗi epoch.

## 6. Kết quả quá trình huấn luyện

Trên GPU, mỗi epoch mất khoảng 16–23 giây, cả 30 epoch mất khoảng 8,7 phút. Mô hình chạy đủ **30/30 epoch**, Early Stopping không kích hoạt vì lâu nhất chỉ có 3 epoch liên tiếp không cải thiện (epoch 15–17 và epoch 22–24), chưa tới ngưỡng 5.

Một số epoch tiêu biểu trích từ bảng `02_training_history.csv`:

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Ghi chú |
|---:|---:|---:|---:|---:|---|
| 1 | 0,5185 | 81,43% | 0,2903 | 89,92% | |
| 5 | 0,2918 | 89,36% | 0,2092 | 92,40% | |
| 10 | 0,2464 | 90,97% | 0,1887 | 93,33% | |
| 14 | 0,2254 | 91,77% | 0,1738 | 93,72% | |
| 17 | 0,2148 | 92,24% | 0,1764 | 93,72% | LR giảm lần 1 |
| 18 | 0,1975 | 92,72% | 0,1685 | 94,02% | |
| 21 | 0,1883 | 93,16% | 0,1627 | 94,42% | |
| 24 | 0,1787 | 93,45% | 0,1629 | 94,30% | LR giảm lần 2 |
| 27 | 0,1693 | 93,84% | 0,1604 | 94,73% | Val Acc cao nhất |
| **29** | **0,1661** | **93,88%** | **0,1584** | **94,52%** | **Checkpoint tốt nhất** |
| 30 | 0,1621 | 94,05% | 0,1598 | 94,67% | Epoch cuối |

Dòng `-> Lưu model tốt nhất` xuất hiện ở các epoch 1–12, 14, 18, 20, 21, 25, 27, 28 và lần cuối ở **epoch 29** với `val_loss = 0,1584`. Ở epoch 30, `val_loss` tăng nhẹ lên 0,1598 nên không được lưu.

Có một điểm cần chú ý là epoch 27 có Val Accuracy cao nhất (94,73%) nhưng không được chọn. Lý do là tiêu chí lưu checkpoint là **Validation Loss thấp nhất** chứ không phải Accuracy cao nhất. Loss phản ánh cả mức độ tự tin của mô hình trong từng dự đoán, còn Accuracy chỉ đếm đúng hay sai, nên Loss ổn định hơn khi dùng để chọn mô hình.

## 7. Vẽ đường cong học tập

Sau khi huấn luyện xong, vẽ biểu đồ Loss và Accuracy theo từng epoch, đồng thời lưu bảng lịch sử:

```python
fig = utils.plot_training_history_advanced(
    history,
    test_metrics=None,
    stage_marks=[10, 20],
    save_name='02_training_history',
)
plt.show()

utils.save_table(pd.DataFrame(history), '02_training_history')
```

Hàm `plot_training_history_advanced()` vẽ hai biểu đồ cạnh nhau, bên trái là Loss, bên phải là Accuracy, đường Train màu xanh và đường Validation màu cam. Tham số `stage_marks=[10, 20]` vẽ hai vạch dọc tại epoch 10 và 20 để chia quá trình học thành 3 giai đoạn. Ở notebook này `test_metrics=None` vì chưa đánh giá trên tập Test. Kết quả được lưu tại:

```text
outputs/figures/02_training_history.png
outputs/tables/02_training_history.csv
```

Đọc biểu đồ, có thể nhận xét như sau. Hai đường Loss cùng giảm và hai đường Accuracy cùng tăng trong suốt quá trình, không có đoạn nào Train Loss giảm mà Validation Loss tăng kéo dài, nên **không có dấu hiệu overfitting**.

Đường Validation luôn tốt hơn đường Train: Val Accuracy cao hơn Train Accuracy 8,49 điểm % ở epoch 1 và khoảng cách thu hẹp dần còn 0,62 điểm % ở epoch 30. Nguyên nhân là Dropout và Data Augmentation chỉ hoạt động khi huấn luyện, khiến ảnh Train "khó" hơn, còn khi chạy Validation thì mô hình ở chế độ `eval()` và dùng ảnh gốc.

Chia theo ba giai đoạn:

| Giai đoạn | Epoch | Val Loss | Nhận xét |
|---|---|---|---|
| 1 | 1–10 | 0,2903 → 0,1887 | Học nhanh, loss giảm mạnh |
| 2 | 11–20 | 0,1848 → 0,1674 | Chậm lại, có đoạn đi ngang ở epoch 15–17 |
| 3 | 21–30 | 0,1627 → 0,1584 | Gần hội tụ, loss giảm rất chậm |

## 8. Theo dõi Learning Rate

Trong lúc huấn luyện, `Trainer` không in Learning Rate ra màn hình. Tuy nhiên `ReduceLROnPlateau` chỉ dựa vào chuỗi `val_loss` để quyết định, nên có thể dựng lại chính xác Learning Rate của từng epoch bằng cách tạo một scheduler giống hệt rồi cho nó "chạy lại" trên 30 giá trị `val_loss` đã ghi:

```python
dummy = torch.nn.Linear(1, 1)                       # model giả, chỉ để gắn optimizer
opt_replay = torch.optim.AdamW(dummy.parameters(), lr=config.LEARNING_RATE)
sch_replay = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_replay, mode='min', factor=0.5, patience=2)

lrs = []
for v in history['val_loss']:
    sch_replay.step(v)
    lrs.append(opt_replay.param_groups[0]['lr'])
```

Kết quả in ra: `Learning Rate bị giảm sau các epoch: [17, 24]`, Learning Rate cuối cùng là 0,00025.

**Lần giảm thứ nhất, sau epoch 17 (0,001 → 0,0005).** Mức `val_loss` tốt nhất lúc đó là 0,1738 ở epoch 14. Ba epoch tiếp theo đều cao hơn (0,1757; 0,1824; 0,1764), vượt quá `patience=2`, nên Learning Rate bị chia đôi. Ngay ở epoch 18, `val_loss` giảm xuống 0,1685 và Train Loss cũng giảm rõ từ 0,2148 xuống 0,1975.

**Lần giảm thứ hai, sau epoch 24 (0,0005 → 0,00025).** Ba epoch 22, 23, 24 không thấp hơn được mức 0,1627 của epoch 21. Sau khi giảm Learning Rate, `val_loss` lại giảm đều từ 0,1610 ở epoch 25 xuống 0,1584 ở epoch 29.

Như vậy cả hai lần giảm Learning Rate đều đúng lúc mô hình đang đi ngang, và cả hai lần đều giúp mô hình học thêm được.

## 9. So sánh checkpoint với mô hình ở epoch cuối

Vì checkpoint chỉ được lưu khi `val_loss` đạt mức tốt mới, trọng số trong `best_model.pth` (epoch 29) có thể khác trọng số đang nằm trong bộ nhớ sau epoch cuối (epoch 30). Để kiểm tra, Notebook 02 nạp lại checkpoint và chạy lại validation:

```python
best_model, ckpt = load_trained_model(config.BEST_MODEL_PATH, device=device)
ckpt_val_loss, ckpt_val_acc = Trainer(best_model, criterion, device=device).validate(val_loader)

last_epoch = len(history['val_loss'])
last_val_loss, last_val_acc = history['val_loss'][-1], history['val_acc'][-1]
```

Kết quả:

| Mô hình | Val Loss | Val Accuracy |
|---|---:|---:|
| Checkpoint tốt nhất (epoch 29) | 0,1584 | 0,9452 |
| Mô hình cuối (epoch 30) | 0,1598 | 0,9467 |

Chạy lại validation với trọng số trong tệp cho `val_loss` đúng bằng giá trị đã lưu (0,1584), chứng tỏ tệp lưu đúng trọng số của epoch 29. Checkpoint có Val Loss thấp hơn mô hình cuối nên được chọn để đánh giá ở Notebook 03. Nếu chỉ nhìn Accuracy thì mô hình cuối cao hơn một chút, nhưng chênh lệch chỉ 9 ảnh trên 6.000 ảnh Validation.

Lưu ý, hàm `validate()` trả về theo thứ tự `(loss, accuracy)`. Phiên bản cũ của cell này gán ngược hai giá trị nên đã in nhầm accuracy 0,9467 vào chỗ `val_loss`. Phiên bản hiện tại đã sửa lại.

## 10. Về sự khác nhau giữa các lần chạy

Seed đã được cố định là 42, nên chạy lại trên cùng một máy GPU sẽ ra đúng các số ở trên. Tuy nhiên nếu chạy trên CPU hoặc trên GPU khác, kết quả có thể lệch nhẹ. Ví dụ một lần chạy trên CPU cho epoch tốt nhất là 28 và Test Accuracy 94,42%, trong khi lần chạy GPU này cho epoch 29 và 94,47%.

Nguyên nhân là phép tính số thực trên GPU và CPU làm tròn hơi khác nhau. Sai số rất nhỏ này cộng dồn qua 844 batch × 30 epoch làm đường Loss lệch đi vài phần nghìn, kéo theo epoch có `val_loss` thấp nhất cũng khác. Đây là hiện tượng bình thường trong deep learning, không phải lỗi của chương trình.

## 11. Huấn luyện bằng dòng lệnh

Ngoài notebook, có thể huấn luyện và đánh giá trong một lệnh bằng tệp `main.py` ở thư mục gốc:

```bash
python main.py
python main.py --epochs 30 --patience 5 --batch-size 64 --lr 1e-3
python main.py --no-augment
```

Lệnh đầu tiên dùng cấu hình mặc định giống notebook. Các tham số `--epochs`, `--patience`, `--batch-size`, `--lr` cho phép thay đổi cấu hình mà không cần sửa `config.py`, còn `--no-augment` dùng để tắt Data Augmentation khi muốn so sánh. Cần lưu ý `main.py` sẽ ghi đè tệp `models/best_model.pth` và hai bảng đánh giá do Notebook 03 tạo ra.

## 12. Kết quả đầu ra của giai đoạn huấn luyện

Sau khi hoàn thành Notebook `02_model_training.ipynb`, các tệp kết quả gồm:

| Tệp | Nội dung |
|---|---|
| `models/best_model.pth` | Trọng số epoch 29 kèm epoch, `val_loss`, `val_acc`, tên lớp |
| `outputs/tables/02_training_history.csv` | Loss và Accuracy của Train, Validation qua 30 epoch |
| `outputs/figures/02_training_history.png` | Biểu đồ đường cong học tập Train / Validation |

Tóm lại, mô hình đạt Validation Loss 0,1584 và Validation Accuracy 94,52% tại epoch 29, không có dấu hiệu overfitting và scheduler đã hoạt động hiệu quả. Đến epoch 29, `val_loss` vẫn còn đang giảm, nghĩa là mô hình chưa hội tụ hoàn toàn, nên nếu tăng số epoch tối đa thì kết quả có thể cải thiện thêm. Bước tiếp theo là dùng checkpoint này để đánh giá trên tập Test, được trình bày trong `evaluation.md`.
