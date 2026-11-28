# Practice 1 — Phân loại ảnh Fashion-MNIST bằng CNN (PyTorch)

Dự án xây dựng **pipeline học sâu end-to-end** hoàn chỉnh: tải dữ liệu → khám phá →
huấn luyện mạng CNN → đánh giá → suy luận, áp dụng lên bộ dữ liệu
**[Fashion-MNIST](https://www.kaggle.com/datasets/zalando-research/fashionmnist)**
của Zalando trên Kaggle.

- **Bài toán:** phân loại 70.000 ảnh xám 28×28 của các mặt hàng thời trang vào 10 lớp.
- **Mô hình:** CNN tự cài đặt (~0.87 triệu tham số), PyTorch.
- **Kết quả đạt được:** accuracy tập test **94,47%**, test loss 0,1520 (30 epoch, model tốt nhất ở epoch 29).
- **Ngôn ngữ / thư viện:** Python 3.10+, PyTorch, torchvision, pandas, scikit-learn, matplotlib.

---

## 1. Cấu trúc thư mục

```
Practice_11/
│
├── data/                  # Dữ liệu (tự động tải về khi chạy code lần đầu)
│   ├── fashion-mnist_train.csv   # 60.000 ảnh train (label + 784 cột pixel)
│   └── fashion-mnist_test.csv    # 10.000 ảnh test
│
├── models/                # Lưu file trọng số (.pth)
│   └── best_model.pth     # Model tốt nhất theo val_loss (sinh ra sau huấn luyện)
│
├── outputs/
│   ├── figures/           # Biểu đồ, ảnh dự đoán (PNG)
│   └── tables/            # File CSV kết quả (báo cáo, ma trận nhầm lẫn, history)
│
├── src/                   # Logic code (Python files)
│   ├── __init__.py        # Khai báo package
│   ├── config.py          # Toàn bộ cấu hình: đường dẫn, siêu tham số, tên lớp
│   ├── data.py            # Tải/nạp dữ liệu Kaggle, Dataset, DataLoader
│   ├── model.py           # Kiến trúc CNN (FashionCNN)
│   ├── trainer.py         # Vòng lặp huấn luyện/validation, checkpoint, early stopping
│   ├── evaluate.py        # Đánh giá: accuracy, classification report, ma trận nhầm lẫn
│   └── utils.py           # Seed, thiết bị, vẽ biểu đồ, lưu file
│
├── notebooks/             # Các file Jupyter để chạy và báo cáo
│   ├── 01_data_exploration.ipynb         # Khám phá dữ liệu
│   ├── 02_model_training.ipynb           # Huấn luyện CNN
│   └── 03_evaluation_and_inference.ipynb # Đánh giá & suy luận
│
├── docs/                  # Tài liệu chi tiết
│   ├── bao_cao_lab1.md             # Báo cáo Lab 1: workflow, các bước tạo mô hình, kết quả, kiểm tra
│   ├── data.md                     # Dữ liệu (Preview / Define 5W1H / Design)
│   ├── model.md                    # Mô hình FashionCNN
│   ├── training.md                 # Huấn luyện, training loss & accuracy, overfit
│   ├── evaluation.md               # Đánh giá tập test, ma trận nhầm lẫn
│   ├── demo.md                     # Suy luận 1 ảnh
│   ├── images/                     # Ảnh workflow chụp từ vở
│   └── file_guide.md               # Giải thích chi tiết từng file, từng hàm
│
├── main.py                # Chạy toàn bộ pipeline bằng 1 lệnh duy nhất
├── requirements.txt       # Danh sách thư viện cần cài
├── README.md              # File này
└── .gitignore
```

## 2. Ý nghĩa từng file

| File | Vai trò |
|---|---|
| `src/config.py` | Nơi duy nhất chứa cấu hình: đường dẫn thư mục, 10 tên lớp, siêu tham số (batch size, epochs, learning rate...), hàm `ensure_dirs()` tạo thư mục. |
| `src/data.py` | Tự tìm CSV Kaggle trong `data/`, nếu chưa có thì tải qua `kagglehub` (dự phòng torchvision); tạo `Dataset`/`DataLoader`, chia train/validation, augmentation. |
| `src/model.py` | Lớp `FashionCNN`: 2 khối Conv+BN+ReLU+MaxPool+Dropout rồi MLP phân loại 10 lớp. |
| `src/trainer.py` | Lớp `Trainer`: huấn luyện từng epoch, validate, lưu checkpoint tốt nhất, early stopping; hàm `load_trained_model()` nạp lại model. |
| `src/evaluate.py` | Thu dự đoán, tính accuracy/Precision/Recall/F1, ma trận nhầm lẫn, lưu 2 bảng CSV, tìm ảnh sai, lấy 1 ảnh đúng mỗi lớp, dự đoán 1 ảnh kèm xác suất. |
| `src/utils.py` | `set_seed`, `get_device`, đếm tham số, vẽ biểu đồ (phân bố lớp, lưới ảnh, ảnh mỗi lớp, đường cong học tập thường và có vạch chia giai đoạn/đường Test, ma trận nhầm lẫn), lưu PNG/CSV. |
| `notebooks/01_*.ipynb` | Khám phá dữ liệu: kích thước, phân bố lớp, ảnh mẫu, ảnh đại diện mỗi lớp, thống kê pixel, ảnh trung bình, so sánh 4 lớp áo. |
| `notebooks/02_*.ipynb` | Huấn luyện: tạo DataLoader, xây model, chạy `Trainer.fit()` 30 epoch, vẽ đường cong học tập, ghi chú sau huấn luyện, so sánh best model với model cuối. |
| `notebooks/03_*.ipynb` | Đánh giá & suy luận: nạp `best_model.pth`, báo cáo trên tập test, ma trận nhầm lẫn, top 3 cặp nhầm, ảnh sai, ảnh đúng mỗi lớp, dự đoán 1 ảnh và 10 ảnh, test loss. |
| `main.py` | Gộp cả 4 bước (dữ liệu → model → huấn luyện → đánh giá) chạy bằng dòng lệnh. |
| `requirements.txt` | Danh sách thư viện: `pip install -r requirements.txt`. |
| `docs/bao_cao_lab1.md` | **Báo cáo Lab 1** — workflow, các bước tạo mô hình, kết quả, kiểm tra. |
| `docs/data.md` … `docs/demo.md` | 5 tài liệu chi tiết từng phần: dữ liệu, mô hình, huấn luyện, đánh giá, demo. |
| `docs/file_guide.md` | Mô tả chi tiết từng file, từng hàm: đầu vào/đầu ra, khi nào dùng. |

## 3. Cài đặt môi trường

```bash
# 1. Tạo và kích hoạt môi trường ảo (khuyến nghị)
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Windows (Git Bash):
source .venv/Scripts/activate

# 2. Cài thư viện
pip install -r requirements.txt
```

## 4. Tải dữ liệu từ Kaggle

Dự án hỗ trợ **3 cách**, code tự động áp dụng cách phù hợp:

**Cách 1 — Tự động (khuyến nghị, mặc định):** khi chạy notebook hoặc `main.py`
lần đầu mà `data/` chưa có CSV, code tự tải qua `kagglehub` (đã có trong
`requirements.txt`) và sao chép 2 file CSV vào `data/`. Các lần sau chỉ đọc file cũ.

**Cách 2 — Kaggle CLI (tải tay bằng lệnh):**

```bash
pip install kaggle
# Cần đặt file kaggle.json (từ trang Kaggle -> Settings -> API -> Create New Token)
# vào C:\Users\<tên_bạn>\.kaggle\kaggle.json
kaggle datasets download -d zalando-research/fashionmnist -p data --unzip
```

**Cách 3 — Tải tay trên web:** vào
[kaggle.com/datasets/zalando-research/fashionmnist](https://www.kaggle.com/datasets/zalando-research/fashionmnist),
bấm **Download**, giải nén 2 file CSV vào thư mục `data/`.

> Nếu cả Kaggle đều không khả dụng, code sẽ **tự dự phòng** tải Fashion-MNIST qua
> `torchvision` — pipeline vẫn chạy bình thường.

## 5. Cách chạy

**Cách A — theo từng notebook (khuyến nghị khi học):**

```bash
cd Practice_11
jupyter notebook
# Mở lần lượt theo thứ tự:
# notebooks/01_data_exploration.ipynb
# notebooks/02_model_training.ipynb
# notebooks/03_evaluation_and_inference.ipynb
```

**Cách B — chạy toàn bộ bằng 1 lệnh:**

```bash
python main.py                      # cấu hình mặc định (30 epoch, early stop 5, batch 64)
python main.py --epochs 20 --batch-size 128 --lr 5e-4
python main.py --no-augment         # tắt augmentation
```

## 6. Kết quả sau khi chạy

| Vị trí | Nội dung |
|---|---|
| `models/best_model.pth` | Trọng số CNN tốt nhất (epoch 29, val_loss 0,1584) kèm metadata. |
| `outputs/figures/01_*.png` | Phân bố lớp, ảnh mẫu, ảnh đại diện mỗi lớp, ảnh trung bình, 4 lớp áo dễ nhầm. |
| `outputs/figures/02_training_history.png` | Đường cong loss & accuracy Train/Val, vạch chia epoch 10 và 20. |
| `outputs/figures/03_*.png` | Ma trận nhầm lẫn (số lượng + tỉ lệ), 16 ảnh sai, 10 ảnh đúng, ví dụ suy luận, 10 ảnh ngẫu nhiên, đường cong kèm Test. |
| `outputs/tables/*.csv` | `02_training_history.csv`, `classification_report_test.csv`, `confusion_matrix_test.csv`. |

## 7. Tài liệu chi tiết (`docs/`)

### 7.1. Thứ tự đọc

Mỗi file trong `docs/` đều viết theo cùng một khuôn: **1. Preview** (nhìn qua) → **2. Define** (bảng 5W1H: What, Why, When, Where, Which, How) → **3. Design** (thiết kế chi tiết, code, kết quả thật). Đầu mỗi file có thanh điều hướng và ghi rõ **đầu vào** lấy từ file nào, **đầu ra** chuyển sang file nào; cuối file có link Trước / Tiếp.

| # | File | Nội dung chính | Đầu vào | Đầu ra |
|:---:|---|---|---|---|
| 1 | 📊 [docs/data.md](docs/data.md) | Dữ liệu Fashion-MNIST, chia 54k/6k/10k, chuẩn hoá, augmentation, khám phá dữ liệu | 2 file CSV Kaggle | DataLoader train/val/test |
| 2 | 🧠 [docs/model.md](docs/model.md) | Kiến trúc `FashionCNN`, bảng tham số từng lớp (871.530) | Ảnh `(B, 1, 28, 28)` | Mô hình chưa huấn luyện |
| 3 | 🏋️ [docs/training.md](docs/training.md) | Huấn luyện 30 epoch, bảng loss/accuracy từng epoch, 2 lần giảm LR, kiểm tra overfit | DataLoader + mô hình | `best_model.pth` (epoch 29, val_loss 0,1584) |
| 4 | 📈 [docs/evaluation.md](docs/evaluation.md) | Đánh giá tập test, kết quả từng lớp, ma trận nhầm lẫn, ảnh sai/đúng | `best_model.pth` + tập test | Test acc 94,47%, test loss 0,1520 |
| 5 | 🎯 [docs/demo.md](docs/demo.md) | Dự đoán 1 ảnh, 10 ảnh ngẫu nhiên, ảnh chụp bên ngoài | `best_model.pth` | Nhãn + xác suất 10 lớp |
| 6 | 📝 [docs/bao_cao_lab1.md](docs/bao_cao_lab1.md) | **Báo cáo Lab 1**: workflow trong vở, các bước tạo mô hình, kết quả, kiểm tra | Cả 5 file trên | Báo cáo nộp |

Tài liệu phụ: 📄 [docs/file_guide.md](docs/file_guide.md) (tra cứu từng hàm, từng cell notebook).

### 7.2. Sơ đồ kết nối

```
                  ┌──────────────────────── README.md ────────────────────────┐
                  ▼                                                            │
 data/*.csv ─► 1. data.md ─► 2. model.md ─► 3. training.md ─► 4. evaluation.md ─► 5. demo.md
              (DataLoader)   (FashionCNN)   (best_model.pth)   (94,47% test)     (dự đoán)
                  │              │               │                  │               │
                  └──────────────┴───────┬───────┴──────────────────┴───────────────┘
                                         ▼
                              6. bao_cao_lab1.md (workflow trong vở + kiểm tra)

 Code tương ứng:  src/data.py   src/model.py   src/trainer.py    src/evaluate.py   src/evaluate.py
 Notebook:        01            02             02                03                03
```

**Kết quả thực tế:** test accuracy **94,47%** sau 30 epoch (model tốt nhất ở epoch 29, val_loss 0,1584), không overfit.

## 8. Nguồn tham khảo

- Dataset: [Fashion-MNIST — Kaggle (zalando-research)](https://www.kaggle.com/datasets/zalando-research/fashionmnist)
- Bài báo gốc: Xiao, Rasul & Vollgraf, *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*, arXiv:1708.07747 (2017)
- Tài liệu PyTorch: <https://pytorch.org/docs/stable/index.html>
