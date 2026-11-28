# Big Cats Image Classification — Lab 2

**Lab 2: Hands-on practice with pre-trained neural network architectures** — phân loại 4 loài mèo lớn (cheetah, leopard, lion, tiger) bằng Transfer Learning với PyTorch: ResNet50, VGG16, DenseNet121; so sánh Feature Extraction và Fine-tuning; theo dõi bằng TensorBoard.

## Cấu trúc

```
big_cats/
├── train/{cheetah,leopard,lion,tiger}/   872 ảnh (đã bỏ 4 ảnh trùng)
├── test/{cheetah,leopard,lion,tiger}/    120 ảnh (30 ảnh/class)
├── _removed_duplicates/                  4 ảnh trùng đã chuyển ra khỏi train
├── src/        config, dataset, model, train, evaluate, utils
├── notebooks/  01 → 04
├── tests/      pytest
├── docs/       tài liệu .md
├── main.py     chạy bằng dòng lệnh
├── predict.py  dự đoán ảnh mới
└── requirements.txt
```

`models/` và `outputs/` được tạo tự động khi chạy.

## Cài đặt

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118   # GPU NVIDIA
pip install -r requirements.txt
```

## Chạy

**Cách 1 — Notebook (khuyên dùng để nộp bài):** mở thư mục `notebooks/`, chạy lần lượt:

| Notebook | Nội dung | Thời gian (RTX 3050) |
|---|---|---|
| `01_data_exploration.ipynb` | Dữ liệu, 3 kiến trúc, FE vs FT (không train) | ~5 phút |
| `02_training_finetuning.ipynb` | Train ResNet50 FE + FT, đánh giá | ~20 phút |
| `03_evaluation_comparison.ipynb` | Train VGG16 + DenseNet121, so sánh 4 thí nghiệm | ~25 phút |
| `04_hyperparameter_tuning.ipynb` | Exercise 2: thử LR, batch size, optimizer | ~40 phút |

**Cách 2 — Dòng lệnh:**

```bash
python main.py --mode all                                   # trọn bài: 4 thí nghiệm + so sánh
python main.py --mode train --model resnet50 --freeze       # 1 thí nghiệm FE
python main.py --mode train --model resnet50                # fine-tuning (lr 0.0001)
python main.py --mode eval  --model resnet50                # đánh giá models/resnet50_ft.pth
python predict.py test/tiger                                # dự đoán cả thư mục
tensorboard --logdir=outputs/tensorboard_logs               # http://localhost:6006
pytest tests -v                                             # kiểm thử
```

## Các lỗi đã sửa so với bản đầu

| # | Lỗi | Đã sửa |
|---|---|---|
| 1 | Tập validation bị augmentation (dùng chung transform với train) | Val dùng test transform; chia train/val theo tỉ lệ từng class |
| 2 | BatchNorm của backbone vẫn cập nhật ở chế độ Feature Extraction | `freeze_bn_stats()` giữ cố định BN của lớp bị freeze |
| 3 | Mọi thí nghiệm ghi chung 1 thư mục TensorBoard | Mỗi thí nghiệm 1 thư mục con |
| 4 | Checkpoint VGG16/DenseNet121 bị ghi tên "resnet50" | `save_checkpoint` nhận `model_name` |
| 5 | Notebook 3 không đọc được kết quả Notebook 2 | History lưu ra `outputs/histories/*.json` |
| 6 | 1 ảnh train trùng hệt 1 ảnh test (rò rỉ dữ liệu), 3 ảnh trùng trong train | Chuyển ra `_removed_duplicates/` |
| 7 | Chưa có script dự đoán, chưa có thí nghiệm hyperparameter | Thêm `predict.py`, Notebook 4 |
