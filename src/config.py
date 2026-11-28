"""
config.py - Cấu hình chung cho dự án Big Cats Image Classification.

File này chứa tất cả các hyperparameters, đường dẫn, và cấu hình mô hình
có thể tùy chỉnh dễ dàng mà không cần thay đổi code chính.
"""

import os
import torch

# ==============================================================================
# ĐƯỜNG DẪN DỮ LIỆU VÀ THƯ MỤC LƯU TRỮ
# ==============================================================================

# Thư mục gốc của project (parent của src/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Đường dẫn dữ liệu.
# Hỗ trợ 2 cách đặt dữ liệu:
#   (1) <project>/data/train, <project>/data/test
#   (2) <project>/train,      <project>/test      (cách đang dùng trong D:\lab 2\big_cats)
if os.path.isdir(os.path.join(BASE_DIR, "data", "train")):
    DATA_DIR = os.path.join(BASE_DIR, "data")
else:
    DATA_DIR = BASE_DIR
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")

# Đường dẫn lưu mô hình
MODELS_DIR = os.path.join(BASE_DIR, "models")
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pth")

# Đường dẫn lưu outputs
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
TENSORBOARD_LOG_DIR = os.path.join(OUTPUTS_DIR, "tensorboard_logs")
HISTORY_DIR = os.path.join(OUTPUTS_DIR, "histories")

# ==============================================================================
# CÁC NHÃN PHÂN LOẠI (4 CLASSES)
# ==============================================================================

CLASS_NAMES = ["cheetah", "leopard", "lion", "tiger"]
NUM_CLASSES = len(CLASS_NAMES)

# ==============================================================================
# CẤU HÌNH MÔ HÌNH (MODEL CONFIGURATION)
# ==============================================================================

# Tên kiến trúc pre-trained model. Hỗ trợ: "resnet50", "vgg16", "densenet121"
MODEL_NAME = "resnet50"
SUPPORTED_MODELS = ["resnet50", "vgg16", "densenet121"]

# Trọng số pre-trained: "DEFAULT" = ImageNet (bình thường luôn dùng cái này).
# Đặt biến môi trường BIGCATS_WEIGHTS=none chỉ để chạy thử code khi không có mạng.
PRETRAINED_WEIGHTS = None if os.environ.get("BIGCATS_WEIGHTS", "DEFAULT").lower() == "none" else "DEFAULT"

# ==============================================================================
# HYPERPARAMETERS
# ==============================================================================

LEARNING_RATE = 0.001          # LR cho Feature Extraction
FINETUNE_LEARNING_RATE = 0.0001  # LR cho Fine-tuning (nhỏ hơn 10 lần)
BATCH_SIZE = 32
NUM_EPOCHS = 30                # Số epoch TỐI ĐA (early stopping có thể dừng sớm hơn)
OPTIMIZER = "adam"             # "adam" hoặc "sgd"
IMAGE_SIZE = 224
VAL_RATIO = 0.2                # 20% tập train dùng làm validation

# Số workers cho DataLoader (trên Windows đặt 0 để tránh lỗi multiprocessing)
NUM_WORKERS = 0 if os.name == 'nt' else 4

# ==============================================================================
# EARLY STOPPING
# ==============================================================================

USE_EARLY_STOPPING = True
EARLY_STOPPING_PATIENCE = 5
EARLY_STOPPING_MIN_DELTA = 0.0

# ==============================================================================
# CHẾ ĐỘ HUẤN LUYỆN (TRAINING MODE)
# ==============================================================================

# True  = Feature Extraction (freeze toàn bộ backbone, chỉ train classifier)
# False = Fine-tuning (unfreeze một số khối cuối để tinh chỉnh)
FREEZE_BACKBONE = True

# Số khối cuối được unfreeze khi fine-tuning (chỉ áp dụng khi FREEZE_BACKBONE=False)
NUM_UNFREEZE_LAYERS = 2

# ==============================================================================
# CHUẨN HÓA IMAGENET (IMAGENET NORMALIZATION)
# ==============================================================================

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ==============================================================================
# THIẾT BỊ TÍNH TOÁN (DEVICE) & SEED
# ==============================================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42


def run_name(model_name, freeze):
    """Tên chuẩn cho 1 thí nghiệm, dùng đặt tên checkpoint / log / history.

    Ví dụ: run_name("resnet50", True) -> "resnet50_fe"
    """
    return f"{model_name}_{'fe' if freeze else 'ft'}"


def checkpoint_path(model_name, freeze):
    """Đường dẫn checkpoint của 1 thí nghiệm: models/<model>_<fe|ft>.pth"""
    return os.path.join(MODELS_DIR, f"{run_name(model_name, freeze)}.pth")


# ==============================================================================
# HÀM TIỆN ÍCH IN CẤU HÌNH
# ==============================================================================

def print_config():
    """In toàn bộ cấu hình hiện tại ra console."""
    print("=" * 60)
    print("  CẤU HÌNH DỰ ÁN - BIG CATS IMAGE CLASSIFICATION")
    print("=" * 60)
    print(f"  Model Architecture : {MODEL_NAME}")
    print(f"  Number of Classes  : {NUM_CLASSES}")
    print(f"  Class Names        : {CLASS_NAMES}")
    print(f"  Image Size         : {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"  Batch Size         : {BATCH_SIZE}")
    print(f"  Learning Rate      : {LEARNING_RATE}")
    print(f"  Num Epochs (max)   : {NUM_EPOCHS}")
    print(f"  Optimizer          : {OPTIMIZER}")
    print(f"  Freeze Backbone    : {FREEZE_BACKBONE}")
    if not FREEZE_BACKBONE:
        print(f"  Unfreeze Layers    : {NUM_UNFREEZE_LAYERS}")
    print(f"  Early Stopping     : {USE_EARLY_STOPPING}")
    if USE_EARLY_STOPPING:
        print(f"  Patience           : {EARLY_STOPPING_PATIENCE}")
        print(f"  Min Delta          : {EARLY_STOPPING_MIN_DELTA}")
    print(f"  Val Ratio          : {VAL_RATIO}")
    print(f"  Device             : {DEVICE}")
    print(f"  Seed               : {SEED}")
    print(f"  Train Dir          : {TRAIN_DIR}")
    print(f"  Test Dir           : {TEST_DIR}")
    print(f"  Models Dir         : {MODELS_DIR}")
    print(f"  TensorBoard Logs   : {TENSORBOARD_LOG_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    print_config()
