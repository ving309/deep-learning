# Demo — Hướng dẫn cài đặt, chạy và dự đoán

Tài liệu hướng dẫn từng bước để chạy lại toàn bộ project: cài môi trường, chuẩn bị dữ liệu, train và đánh giá bằng dòng lệnh hoặc notebook, xem TensorBoard, và dự đoán một ảnh mới bằng model đã train.

Phần này tương ứng với **Step 1 (Environment Setup)** của đề Lab 2 và là hướng dẫn demo khi nộp bài.

---

## 1. Cài đặt môi trường

### 1.1 Yêu cầu

- Python 3.9 trở lên
- (Khuyến nghị) GPU NVIDIA + CUDA. Project đã chạy trên **RTX 3050 Laptop 4GB**, PyTorch 2.7.1+cu118.
- Khoảng 700 MB trống cho weights pre-trained (ResNet50 98 MB, VGG16 528 MB, DenseNet121 31 MB).

### 1.2 Cài thư viện

```bash
cd practice2_pytorch

# Tạo môi trường ảo (khuyến nghị)
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

# Cài thư viện
pip install -r requirements.txt
```

Nếu chưa có `requirements.txt` hoặc muốn cài tay:

```bash
pip install torch torchvision          # bản CPU
pip install tensorboard scikit-learn matplotlib seaborn tqdm pandas jupyter
```

Muốn dùng GPU, cài PyTorch có CUDA theo lệnh trên trang pytorch.org, ví dụ:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### 1.3 Kiểm tra

```bash
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
python src/config.py           # in toàn bộ cấu hình
```

Kết quả mong đợi khi có GPU: `2.7.1+cu118 0.22.1+cu118 True`.

---

## 2. Chuẩn bị dữ liệu

Đặt ảnh đúng cấu trúc sau (tên thư mục con chính là nhãn):

```
data/
├── train/{cheetah, leopard, lion, tiger}/*.jpg
└── test/{cheetah, leopard, lion, tiger}/*.jpg
```

Thiếu ảnh thì `create_datasets()` sẽ báo lỗi:

```
FileNotFoundError: Không tìm thấy file ảnh hợp lệ trong thư mục: train ('...') có 0 ảnh!
Vui lòng tải dataset về và đặt vào thư mục data/ theo cấu trúc: ...
```

---

## 3. Chạy bằng dòng lệnh — `main.py`

### 3.1 Các tham số

| Tham số | Giá trị | Mặc định | Ý nghĩa |
|---|---|---|---|
| `--mode` | `train` / `eval` | `train` | Huấn luyện hoặc đánh giá |
| `--model` | `resnet50` / `vgg16` / `densenet121` | `resnet50` | Kiến trúc |
| `--lr` | số thực | 0.001 | Learning rate |
| `--batch_size` | số nguyên | 32 | Kích thước batch |
| `--epochs` | số nguyên | 30 | Số epoch tối đa |
| `--optimizer` | `adam` / `sgd` | `adam` | Optimizer |
| `--freeze` | cờ (không có giá trị) | tắt | Có cờ là Feature Extraction, không có là Fine-tuning |
| `--patience` | số nguyên | 5 | Patience của early stopping |
| `--no_early_stopping` | cờ | tắt | Tắt early stopping |

Xem trợ giúp: `python main.py --help`

> ⚠️ `--freeze` **mặc định tắt**. Nếu không ghi `--freeze`, model sẽ chạy ở chế độ **Fine-tuning**. Khi fine-tune nhớ giảm `--lr` xuống 0.0001.

### 3.2 Huấn luyện

```bash
# ResNet50 – Feature Extraction
python main.py --mode train --model resnet50 --freeze --lr 0.001 --epochs 30 --patience 5

# ResNet50 – Fine-tuning (cấu hình tốt nhất, test 94.74%)
python main.py --mode train --model resnet50 --lr 0.0001 --epochs 30 --patience 5

# VGG16 – Feature Extraction
python main.py --mode train --model vgg16 --freeze --lr 0.001

# DenseNet121 – Feature Extraction
python main.py --mode train --model densenet121 --freeze --lr 0.001

# Thử hyperparameter khác
python main.py --mode train --model resnet50 --freeze --lr 0.01 --batch_size 16
python main.py --mode train --model resnet50 --freeze --optimizer sgd --lr 0.01

# Chạy đủ 30 epoch, không early stopping
python main.py --mode train --model densenet121 --freeze --no_early_stopping
```

Pipeline khi train:

```
set_seed → cập nhật config → print_config → create_datasets → split 80/20
→ create_dataloaders → get_model → print_model_summary → train (early stopping)
→ plot_training_history → outputs/training_history.png
```

Kết quả: `models/best_model.pth`, `outputs/training_history.png`, log TensorBoard.

> `main.py` luôn lưu vào **cùng một file** `models/best_model.pth`, nên lần train sau sẽ ghi đè lần trước. Muốn giữ lại, hãy đổi tên file sau mỗi lần train.

### 3.3 Đánh giá

```bash
python main.py --mode eval --model resnet50
```

- Load `models/best_model.pth`, chạy trên tập test, in classification report + confusion matrix, lưu `outputs/confusion_matrix.png`.
- **`--model` phải trùng với kiến trúc đã train**. Ví dụ train bằng `densenet121` mà eval với `--model resnet50` sẽ báo lỗi `load_state_dict` (khác cấu trúc).
- Chưa train thì sẽ báo: `[Error] No trained model found! Please train first.`

---

## 4. Chạy bằng Notebook

```bash
cd notebooks
jupyter notebook          # hoặc mở bằng VS Code
```

| Thứ tự | Notebook | Nội dung | Thời gian (RTX 3050) |
|---|---|---|---|
| 1 | `01_data_exploration.ipynb` | EDA, khám phá 3 kiến trúc, so sánh FE và FT (không train) | ~5 phút (lần đầu phải tải weights) |
| 2 | `02_training_finetuning.ipynb` | Train ResNet50 FE + FT, đánh giá test | ~20 phút |
| 3 | `03_evaluation_comparison.ipynb` | Train VGG16 + DenseNet121, đánh giá đầy đủ 3 model | ~25 phút |
| — | `practice2_walkthrough.ipynb` | Bản tổng hợp chạy 1 lượt (1 model) | ~15 phút |

> - Notebook phải được chạy **từ trong thư mục `notebooks/`**, vì code dùng `os.path.join(os.getcwd(), '..')` để tìm project root.
> - Phải chạy Notebook 2 trước Notebook 3 (Notebook 3 cần `models/best_model_fe.pth`).
> - Chạy cell từ trên xuống dưới (Run All). Chạy lẻ cell có thể làm `cfg.BEST_MODEL_PATH` bị đặt sai.

---

## 5. Xem TensorBoard

```bash
# Từ thư mục gốc project
tensorboard --logdir=outputs/tensorboard_logs
```

Mở trình duyệt tại **http://localhost:6006**:

- Tab **Scalars**: `Loss` (train/val), `Accuracy` (train/val), `Learning_Rate`.
- Kéo thanh **Smoothing** về 0 để xem giá trị thật từng epoch.

Trong Jupyter:

```python
%load_ext tensorboard
%tensorboard --logdir ../outputs/tensorboard_logs/
```

Nếu muốn mỗi thí nghiệm hiển thị thành một đường riêng, xem cách tách `log_dir` trong [training.md](training.md), mục 5.3.

---

## 6. Dự đoán một ảnh mới

Project chưa có sẵn script dự đoán. Có thể dùng đoạn code dưới đây, đặt thành file `predict.py` ở thư mục gốc hoặc chạy trong một cell notebook.

```python
"""
predict.py - Dự đoán loài mèo lớn cho 1 ảnh bất kỳ.

Cách dùng:
    python predict.py duong_dan_anh.jpg
    python predict.py duong_dan_anh.jpg --model densenet121 --ckpt models/best_model_densenet121.pth
"""
import argparse
import os
import sys

import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import config
from src.model import get_model
from src.utils import load_checkpoint
from src.dataset import get_test_transforms


def predict(image_path, model_name="resnet50",
            ckpt_path="models/best_model_ft.pth"):
    # 1. Tạo model rỗng đúng kiến trúc (weights=None: không cần tải weights ImageNet)
    model = get_model(model_name, num_classes=config.NUM_CLASSES,
                      freeze=True, weights=None)

    # 2. Nạp trọng số đã train
    if load_checkpoint(model, path=ckpt_path) is None:
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {ckpt_path}")
    model.eval()

    # 3. Tiền xử lý giống hệt tập test
    image = Image.open(image_path).convert("RGB")
    x = get_test_transforms()(image).unsqueeze(0).to(config.DEVICE)  # [1,3,224,224]

    # 4. Dự đoán
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].cpu()

    pred_idx = int(probs.argmax())
    return config.CLASS_NAMES[pred_idx], probs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--model", default="resnet50", choices=config.SUPPORTED_MODELS)
    parser.add_argument("--ckpt", default="models/best_model_ft.pth")
    args = parser.parse_args()

    label, probs = predict(args.image, args.model, args.ckpt)

    print(f"\nẢnh      : {args.image}")
    print(f"Dự đoán  : {label.upper()}  ({probs.max() * 100:.2f}%)\n")
    for name, p in sorted(zip(config.CLASS_NAMES, probs.tolist()),
                          key=lambda t: -t[1]):
        bar = "█" * int(p * 40)
        print(f"  {name:>8}: {p * 100:6.2f}%  {bar}")
```

Ví dụ:

```bash
python predict.py data/test/tiger/xxx.jpg
python predict.py anh_tai_ve.jpg --model densenet121 --ckpt models/best_model_densenet121.pth
```

Output có dạng:

```
Ảnh      : data/test/tiger/xxx.jpg
Dự đoán  : TIGER  (97.85%)

     tiger:  97.85%  ███████████████████████████████████████
      lion:   1.20%
   leopard:   0.61%
   cheetah:   0.34%
```

**Các cặp model / checkpoint hợp lệ:**

| `--model` | `--ckpt` | Test Acc |
|---|---|---|
| `resnet50` | `models/best_model_ft.pth` | 94.74% |
| `densenet121` | `models/best_model_densenet121.pth` | 90.35% |
| `vgg16` | `models/best_model_vgg16.pth` | 87.72% |
| `resnet50` | `models/best_model_fe.pth` | 86.84% |

> Model chỉ biết 4 loài. Đưa ảnh mèo nhà, báo đốm (jaguar) hay ảnh không có con vật nào, model vẫn **bắt buộc** chọn 1 trong 4 class. Khi đó xác suất cao nhất thường thấp hơn bình thường.

---

## 7. Kịch bản demo khi trình bày

| Bước | Thao tác | Cần chỉ ra |
|---|---|---|
| 1 | `python src/config.py` | Cấu hình tập trung trong 1 file |
| 2 | Mở Notebook 1, mục 2–3 | Dataset 876/114 ảnh, 4 class cân bằng, ảnh mẫu |
| 3 | Notebook 1, mục 4 | `print(model)`, lớp `fc` / `classifier`, so sánh số tham số |
| 4 | Notebook 1, mục 5 | Thay classifier 1000 → 4; FE chỉ train 0.03%, FT train 93.86% |
| 5 | Notebook 2 | Log train, early stopping ở epoch 15 và 14, biểu đồ FE vs FT |
| 6 | `tensorboard --logdir=outputs/tensorboard_logs` | Đường loss/acc tương tác |
| 7 | Notebook 3, mục 5–7 | Classification report, confusion matrix, bảng so sánh |
| 8 | `python predict.py <ảnh>` | Dự đoán ảnh thật |

---

## 8. Lỗi thường gặp

| Lỗi | Nguyên nhân | Cách xử lý |
|---|---|---|
| `ModuleNotFoundError: No module named 'src'` | Chạy notebook không phải từ `notebooks/`, hoặc chạy script từ thư mục khác | `cd` vào đúng thư mục; kiểm tra `PROJECT_ROOT` in ra |
| `FileNotFoundError: Không tìm thấy file ảnh hợp lệ` | Chưa đặt dữ liệu vào `data/` | Xem mục 2 |
| `CUDA out of memory` | Batch size quá lớn so với VRAM 4GB | `--batch_size 16` hoặc 8 |
| `RuntimeError: Error(s) in loading state_dict` | `--model` khác kiến trúc lúc train | Dùng đúng tên model tương ứng với checkpoint |
| DataLoader treo / lỗi `BrokenPipe` trên Windows | multiprocessing | `NUM_WORKERS = 0` (đã đặt mặc định cho Windows) |
| Tải weights chậm / lỗi mạng | Lần đầu phải tải từ download.pytorch.org | Đợi tải xong; file được cache cho các lần sau |
| `UserWarning: pin_memory ... no accelerator` | Chạy trên CPU | Chỉ là cảnh báo, bỏ qua được |
| TensorBoard không có dữ liệu | Sai đường dẫn `--logdir` | Chạy lệnh từ thư mục gốc project |
