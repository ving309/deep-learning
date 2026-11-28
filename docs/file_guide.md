# File Guide — Hướng dẫn cấu trúc project

Tài liệu này mô tả toàn bộ cấu trúc thư mục của project **Big Cats Image Classification (Practice 2 — PyTorch Transfer Learning)**, vai trò của từng file và cách các module gọi nhau.

---

## 1. Cây thư mục

```
practice2_pytorch/
├── .gitignore
├── README.md
├── requirements.txt
├── main.py                      # Entry point chạy bằng dòng lệnh (train / eval)
├── test_project.py              # Script kiểm thử nhanh project
│
├── src/                         # Toàn bộ code chính
│   ├── config.py                # Hyperparameters, đường dẫn, cấu hình chung
│   ├── dataset.py               # Transforms, ImageFolder, split, DataLoader
│   ├── model.py                 # Load pre-trained, thay classifier, freeze/unfreeze
│   ├── train.py                 # EarlyStopping, vòng lặp train, TensorBoard
│   ├── evaluate.py              # Đánh giá test, classification report
│   └── utils.py                 # Seed, checkpoint, vẽ biểu đồ, confusion matrix
│
├── notebooks/
│   ├── 01_data_exploration.ipynb      # EDA + khám phá 3 kiến trúc (không train)
│   ├── 02_training_finetuning.ipynb   # ResNet50: Feature Extraction vs Fine-tuning
│   ├── 03_evaluation_comparison.ipynb # Train VGG16, DenseNet121 + so sánh 3 model
│   └── practice2_walkthrough.ipynb    # Notebook tổng hợp (bản chạy nhanh 1 lượt)
│
├── data/
│   ├── train/{cheetah, leopard, lion, tiger}/
│   └── test/{cheetah, leopard, lion, tiger}/
│
├── models/                      # Checkpoint sinh ra khi train
│   ├── best_model.pth           # Do main.py tạo ra
│   ├── best_model_fe.pth        # ResNet50 Feature Extraction (Notebook 2)
│   ├── best_model_ft.pth        # ResNet50 Fine-tuning (Notebook 2)
│   ├── best_model_vgg16.pth     # VGG16 Feature Extraction (Notebook 3)
│   └── best_model_densenet121.pth  # DenseNet121 Feature Extraction (Notebook 3)
│
├── outputs/                     # Hình ảnh + log sinh ra khi chạy
│   ├── tensorboard_logs/
│   ├── class_distribution.png, sample_images.png
│   ├── model_comparison.png, training_modes.png
│   ├── history_feature_extraction.png, history_fine_tuning.png
│   ├── history_vgg16.png, history_densenet121.png
│   ├── fe_vs_ft_comparison.png, final_comparison.png
│   ├── cm_resnet50.png, cm_vgg16.png, cm_densenet121.png
│   └── model_test_comparison.png
│
└── docs/                        # Tài liệu (thư mục này)
    ├── lab2.md
    ├── chapter_2_big_cats.md
    ├── file_guide.md
    ├── data.md
    ├── model.md
    ├── training.md
    ├── evaluation.md
    └── demo.md
```

> Các thư mục `models/` và `outputs/` được tạo tự động bởi hàm `ensure_dirs()` trong `src/utils.py`, không cần tạo tay.

---

## 2. Chi tiết từng file trong `src/`

### 2.1 `config.py` — Cấu hình trung tâm

Mọi hằng số của project đều nằm ở đây, các module khác chỉ `from src import config` rồi đọc giá trị. Nhờ vậy muốn đổi thí nghiệm chỉ cần sửa 1 chỗ.

| Nhóm | Biến | Giá trị mặc định |
|---|---|---|
| Đường dẫn | `BASE_DIR`, `DATA_DIR`, `TRAIN_DIR`, `TEST_DIR` | Tính tự động từ vị trí file |
| | `MODELS_DIR`, `BEST_MODEL_PATH` | `models/`, `models/best_model.pth` |
| | `OUTPUTS_DIR`, `TENSORBOARD_LOG_DIR` | `outputs/`, `outputs/tensorboard_logs/` |
| Nhãn | `CLASS_NAMES`, `NUM_CLASSES` | `["cheetah","leopard","lion","tiger"]`, 4 |
| Mô hình | `MODEL_NAME`, `SUPPORTED_MODELS` | `resnet50`; `resnet50, vgg16, densenet121` |
| Hyperparameters | `LEARNING_RATE`, `BATCH_SIZE`, `NUM_EPOCHS`, `OPTIMIZER` | 0.001, 32, 30, `adam` |
| | `IMAGE_SIZE` | 224 |
| | `NUM_WORKERS` | 0 trên Windows, 4 trên Linux/Mac |
| Early stopping | `USE_EARLY_STOPPING`, `EARLY_STOPPING_PATIENCE`, `EARLY_STOPPING_MIN_DELTA` | True, 5, 0.0 |
| Chế độ train | `FREEZE_BACKBONE`, `NUM_UNFREEZE_LAYERS` | True, 2 |
| Chuẩn hóa | `IMAGENET_MEAN`, `IMAGENET_STD` | `[0.485,0.456,0.406]`, `[0.229,0.224,0.225]` |
| Khác | `DEVICE`, `SEED` | `cuda` nếu có GPU, 42 |

Hàm `print_config()` in toàn bộ cấu hình ra console (được gọi trong `main.py`).

`NUM_WORKERS = 0` trên Windows là để tránh lỗi multiprocessing của DataLoader khi chạy trong Jupyter trên Windows.

### 2.2 `dataset.py` — Dữ liệu

| Hàm | Chức năng |
|---|---|
| `get_train_transforms()` | Resize 224 + augmentation (flip, rotate ±15°, ColorJitter) + Normalize |
| `get_test_transforms()` | Resize 224 + Normalize (không augmentation) |
| `create_datasets()` | Kiểm tra có ảnh không, tạo 2 `ImageFolder` cho train và test |
| `split_train_val()` | Chia train thành train/val theo tỉ lệ 80/20 bằng `random_split` với seed cố định |
| `create_dataloaders()` | Tạo dict `{"train","val","test"}` các DataLoader |
| `show_sample_images()` | Hiển thị ảnh mẫu (có denormalize để hiển thị đúng màu) |
| `get_class_distribution()` | Đếm số ảnh mỗi class, hỗ trợ cả `ImageFolder` và `Subset` |

Chi tiết xem [data.md](data.md).

### 2.3 `model.py` — Mô hình

| Hàm | Chức năng |
|---|---|
| `load_pretrained_model()` | Load ResNet50 / VGG16 / DenseNet121 từ `torchvision.models` với weights ImageNet |
| `replace_classifier()` | Thay lớp cuối 1000 class → 4 class (mỗi kiến trúc một vị trí khác nhau) |
| `freeze_backbone()` | Feature Extraction: khóa toàn bộ, chỉ mở classifier |
| `unfreeze_last_layers()` | Fine-tuning: mở `num_layers` khối cuối + classifier |
| `get_model()` | Pipeline 4 bước: load → thay classifier → freeze/unfreeze → chuyển sang device |
| `print_model_summary()` | In cấu trúc + thống kê tham số total/trainable/frozen |

Chi tiết xem [model.md](model.md).

### 2.4 `train.py` — Huấn luyện

| Thành phần | Chức năng |
|---|---|
| `class EarlyStopping` | Theo dõi `val_acc`, dừng khi không cải thiện sau `patience` epoch |
| `train_one_epoch()` | Forward, tính loss, backward, cập nhật weights cho 1 epoch |
| `validate()` | Tính loss/accuracy trên tập validation (không tính gradient) |
| `train()` | Vòng lặp chính: train → validate → log TensorBoard → lưu best → kiểm tra early stop |

Chi tiết xem [training.md](training.md).

### 2.5 `evaluate.py` — Đánh giá

| Hàm | Chức năng |
|---|---|
| `evaluate()` | Chạy inference trên test set, trả về `(y_true, y_pred, accuracy)` |
| `generate_report()` | In classification report (precision/recall/F1) + confusion matrix dạng số |
| `full_evaluation()` | Gộp 3 bước: evaluate → report → vẽ confusion matrix |

Chi tiết xem [evaluation.md](evaluation.md).

### 2.6 `utils.py` — Tiện ích

| Hàm | Chức năng |
|---|---|
| `set_seed()` | Cố định seed cho `random`, `numpy`, `torch`, CUDA; bật `cudnn.deterministic` |
| `count_parameters()` | Đếm tham số total / trainable / frozen |
| `save_checkpoint()` | Lưu `model_state_dict`, `optimizer_state_dict`, epoch, val_acc, tên model |
| `load_checkpoint()` | Load lại checkpoint; trả về `None` nếu không có file |
| `plot_training_history()` | Vẽ 2 biểu đồ Loss và Accuracy (train vs val) |
| `plot_confusion_matrix()` | Vẽ heatmap confusion matrix bằng seaborn |
| `ensure_dirs()` | Tạo `models/`, `outputs/`, `outputs/tensorboard_logs/` |

---

## 3. Sơ đồ phụ thuộc giữa các module

```
                    config.py
         ┌──────────┬───┴────┬──────────┬──────────┐
         ▼          ▼        ▼          ▼          ▼
     utils.py  dataset.py model.py  train.py  evaluate.py
         ▲                             │          │
         └─────────────────────────────┴──────────┘
                (train.py & evaluate.py dùng utils)

     main.py / notebooks ──► gọi tất cả các module trên
```

- `config.py` không import module nào trong project → là gốc.
- `utils.py` chỉ phụ thuộc `config`.
- `train.py` dùng `save_checkpoint`, `ensure_dirs` từ `utils`.
- `evaluate.py` dùng `plot_confusion_matrix`, `load_checkpoint` từ `utils`.
- `main.py` và các notebook là nơi "lắp ráp" pipeline.

---

## 4. Thứ tự đọc / chạy đề xuất

| Bước | File | Mục đích |
|---|---|---|
| 1 | `docs/lab2.md` | Nắm tổng quan bài lab |
| 2 | `src/config.py` | Biết các tham số có thể chỉnh |
| 3 | `notebooks/01_data_exploration.ipynb` | Hiểu dữ liệu và 3 kiến trúc |
| 4 | `notebooks/02_training_finetuning.ipynb` | Train ResNet50 với 2 chiến lược |
| 5 | `notebooks/03_evaluation_comparison.ipynb` | Train 2 model còn lại, so sánh |
| 6 | `docs/evaluation.md` | Đọc kết quả và nhận xét |
| 7 | `docs/demo.md` | Chạy lại bằng dòng lệnh / dự đoán ảnh mới |

> Notebook 3 cần file `models/best_model_fe.pth` do Notebook 2 tạo ra, nên phải chạy Notebook 2 trước.

---

## 5. Thư viện sử dụng

| Thư viện | Dùng để |
|---|---|
| `torch`, `torchvision` | Mô hình, DataLoader, transforms, pre-trained weights |
| `tensorboard` | Log loss/accuracy theo epoch |
| `scikit-learn` | `accuracy_score`, `classification_report`, `confusion_matrix` |
| `matplotlib`, `seaborn` | Vẽ biểu đồ, heatmap |
| `numpy`, `pandas` | Xử lý số liệu, bảng so sánh |
| `tqdm` | Thanh tiến trình khi train/eval |

Môi trường đã chạy thực tế: **PyTorch 2.7.1+cu118, Torchvision 0.22.1+cu118, GPU NVIDIA GeForce RTX 3050 Laptop (4.29 GB VRAM)**.
