"""
model.py - Định nghĩa hàm load pre-trained models, thay đổi classifier & freeze/unfreeze.

Module này cung cấp:
  - Hàm load các pre-trained models (ResNet50, VGG16, DenseNet121) từ torchvision.
  - Hàm thay thế lớp phân loại cuối cùng cho 4 classes.
  - Hàm freeze/unfreeze các lớp của mô hình.
  - Hàm in cấu trúc mô hình chi tiết.
  - Hàm giữ cố định BatchNorm của các lớp bị freeze (freeze_bn_stats).

Thay đổi so với bản cũ:
  - [Sửa lỗi] Thêm freeze_bn_stats(): requires_grad=False không ngăn
    BatchNorm cập nhật running_mean/var khi model.train(). Hàm này đưa
    các lớp BatchNorm bị freeze về eval() để backbone thật sự đứng yên.
"""

import torch
import torch.nn as nn
from torchvision import models

from src import config


# ==============================================================================
# LOAD PRE-TRAINED MODEL
# ==============================================================================

def load_pretrained_model(model_name=None, weights="DEFAULT"):
    """
    Load pre-trained model từ torchvision với trọng số ImageNet (hoặc None cho offline/test).

    Hỗ trợ 3 kiến trúc: ResNet50, VGG16, DenseNet121.

    Args:
        model_name (str, optional): Tên mô hình. Default: config.MODEL_NAME
            Các giá trị hợp lệ: "resnet50", "vgg16", "densenet121"
        weights (str or None, optional): Trọng số mô hình ("DEFAULT" hoặc None).

    Returns:
        nn.Module: Pre-trained model đã được load.

    Raises:
        ValueError: Nếu model_name không được hỗ trợ.
    """
    if model_name is None:
        model_name = config.MODEL_NAME
    if weights == "DEFAULT":
        weights = config.PRETRAINED_WEIGHTS

    model_name = model_name.lower()

    if model_name == "resnet50":
        model = models.resnet50(weights=weights)
        print(f"[Model] Loaded ResNet50 (weights={weights}).")

    elif model_name == "vgg16":
        model = models.vgg16(weights=weights)
        print(f"[Model] Loaded VGG16 (weights={weights}).")

    elif model_name == "densenet121":
        model = models.densenet121(weights=weights)
        print(f"[Model] Loaded DenseNet121 (weights={weights}).")

    else:
        raise ValueError(
            f"Model '{model_name}' is not supported. "
            f"Choose from: {config.SUPPORTED_MODELS}"
        )

    return model


# ==============================================================================
# THAY THẾ LỚP PHÂN LOẠI CUỐI CÙNG (REPLACE CLASSIFIER)
# ==============================================================================

def replace_classifier(model, model_name=None, num_classes=None):
    """
    Thay thế lớp phân loại cuối cùng để phù hợp với số lượng classes mới.

    Mỗi kiến trúc có cách tổ chức classifier khác nhau:
      - ResNet50:     model.fc = nn.Linear(2048, num_classes)
      - VGG16:        model.classifier[6] = nn.Linear(4096, num_classes)
      - DenseNet121:  model.classifier = nn.Linear(1024, num_classes)

    Args:
        model (nn.Module): Pre-trained model.
        model_name (str, optional): Tên mô hình. Default: config.MODEL_NAME
        num_classes (int, optional): Số classes mới. Default: config.NUM_CLASSES

    Returns:
        nn.Module: Model đã được thay đổi classifier.
    """
    if model_name is None:
        model_name = config.MODEL_NAME
    if num_classes is None:
        num_classes = config.NUM_CLASSES

    model_name = model_name.lower()

    if model_name == "resnet50":
        # ResNet50: lớp cuối là model.fc (fully connected)
        in_features = model.fc.in_features  # 2048
        model.fc = nn.Linear(in_features, num_classes)
        print(f"[Model] Replaced ResNet50 fc layer: {in_features} -> {num_classes}")

    elif model_name == "vgg16":
        # VGG16: classifier là một Sequential, lớp cuối là index [6]
        in_features = model.classifier[6].in_features  # 4096
        model.classifier[6] = nn.Linear(in_features, num_classes)
        print(f"[Model] Replaced VGG16 classifier[6]: {in_features} -> {num_classes}")

    elif model_name == "densenet121":
        # DenseNet121: lớp cuối là model.classifier
        in_features = model.classifier.in_features  # 1024
        model.classifier = nn.Linear(in_features, num_classes)
        print(f"[Model] Replaced DenseNet121 classifier: {in_features} -> {num_classes}")

    else:
        raise ValueError(f"Model '{model_name}' is not supported.")

    return model


# ==============================================================================
# FREEZE / UNFREEZE CÁC LỚP
# ==============================================================================

def freeze_backbone(model, model_name=None):
    """
    Đóng băng (freeze) toàn bộ các lớp trích xuất đặc trưng.

    Chế độ Feature Extraction (Transfer Learning):
      - Tất cả các lớp backbone sẽ có requires_grad = False.
      - Chỉ lớp classifier mới được huấn luyện.

    Args:
        model (nn.Module): Model cần freeze.
        model_name (str, optional): Tên mô hình. Default: config.MODEL_NAME

    Returns:
        nn.Module: Model đã được freeze backbone.
    """
    if model_name is None:
        model_name = config.MODEL_NAME

    model_name = model_name.lower()

    # Bước 1: Freeze tất cả parameters
    for param in model.parameters():
        param.requires_grad = False

    # Bước 2: Unfreeze lớp classifier cuối cùng
    if model_name == "resnet50":
        for param in model.fc.parameters():
            param.requires_grad = True

    elif model_name == "vgg16":
        for param in model.classifier[6].parameters():
            param.requires_grad = True

    elif model_name == "densenet121":
        for param in model.classifier.parameters():
            param.requires_grad = True

    print(f"[Model] Backbone FROZEN - Only classifier layer is trainable.")
    return model


def unfreeze_last_layers(model, model_name=None, num_layers=None):
    """
    Mở khóa (unfreeze) một số lớp cuối cùng cho fine-tuning.

    Args:
        model (nn.Module): Model cần unfreeze.
        model_name (str, optional): Tên mô hình. Default: config.MODEL_NAME
        num_layers (int, optional): Số layer groups cần unfreeze.
            Default: config.NUM_UNFREEZE_LAYERS

    Returns:
        nn.Module: Model đã được unfreeze các lớp cuối.
    """
    if model_name is None:
        model_name = config.MODEL_NAME
    if num_layers is None:
        num_layers = config.NUM_UNFREEZE_LAYERS

    model_name = model_name.lower()

    # Bước 1: Freeze tất cả trước
    for param in model.parameters():
        param.requires_grad = False

    if model_name == "resnet50":
        # ResNet50 có các layer groups: layer1, layer2, layer3, layer4, fc
        # Unfreeze từ cuối lên
        layer_groups = [model.layer1, model.layer2, model.layer3, model.layer4]
        # Luôn unfreeze fc
        for param in model.fc.parameters():
            param.requires_grad = True
        # Unfreeze num_layers groups cuối
        for layer in layer_groups[-num_layers:]:
            for param in layer.parameters():
                param.requires_grad = True
        unfrozen_names = [f"layer{4 - i}" for i in range(num_layers - 1, -1, -1)]
        print(f"[Model] ResNet50 Fine-tuning: Unfrozen {unfrozen_names + ['fc']}")

    elif model_name == "vgg16":
        # VGG16 features là Sequential, chia thành các blocks
        # Unfreeze classifier + num_layers conv blocks cuối
        for param in model.classifier.parameters():
            param.requires_grad = True
        # VGG16 features: 0-4 (block1), 5-9 (block2), 10-16 (block3), 17-23 (block4), 24-30 (block5)
        vgg_blocks = [
            list(range(0, 5)),    # Block 1
            list(range(5, 10)),   # Block 2
            list(range(10, 17)),  # Block 3
            list(range(17, 24)),  # Block 4
            list(range(24, 31)),  # Block 5
        ]
        for block_indices in vgg_blocks[-num_layers:]:
            for idx in block_indices:
                if idx < len(model.features):
                    for param in model.features[idx].parameters():
                        param.requires_grad = True
        print(f"[Model] VGG16 Fine-tuning: Unfrozen last {num_layers} conv block(s) + classifier")

    elif model_name == "densenet121":
        # DenseNet121 có features: conv0, denseblock1-4, transition1-3
        # Unfreeze classifier + num_layers dense blocks cuối
        for param in model.classifier.parameters():
            param.requires_grad = True
        dense_blocks = []
        for name, module in model.features.named_children():
            if "denseblock" in name or "transition" in name:
                dense_blocks.append((name, module))
        for name, module in dense_blocks[-num_layers:]:
            for param in module.parameters():
                param.requires_grad = True
        unfrozen_block_names = [name for name, _ in dense_blocks[-num_layers:]]
        print(f"[Model] DenseNet121 Fine-tuning: Unfrozen {unfrozen_block_names + ['classifier']}")

    return model


def freeze_bn_stats(model):
    """
    Đưa các lớp BatchNorm có toàn bộ tham số bị freeze về chế độ eval().

    Gọi ngay SAU model.train() trong mỗi epoch. Khi đó:
      - Feature Extraction: mọi BN của backbone giữ nguyên thống kê ImageNet.
      - Fine-tuning: BN của khối bị freeze giữ nguyên, BN của khối được mở vẫn học.

    Returns:
        int: số lớp BatchNorm đã được giữ cố định.
    """
    count = 0
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            params = list(m.parameters())
            if params and not any(p.requires_grad for p in params):
                m.eval()
                count += 1
    return count


# ==============================================================================
# HÀM TIỆN ÍCH CHO MÔ HÌNH
# ==============================================================================

def get_model(model_name=None, num_classes=None, freeze=None, weights="DEFAULT"):
    """
    Hàm chính để tạo model sẵn sàng huấn luyện.

    Pipeline:
      1. Load pre-trained model
      2. Thay thế classifier
      3. Freeze/Unfreeze theo cấu hình
      4. Chuyển sang device (GPU/CPU)

    Args:
        model_name (str, optional): Tên mô hình. Default: config.MODEL_NAME
        num_classes (int, optional): Số classes. Default: config.NUM_CLASSES
        freeze (bool, optional): Có freeze backbone không. Default: config.FREEZE_BACKBONE
        weights (str or None, optional): Trọng số mô hình ("DEFAULT" hoặc None).

    Returns:
        nn.Module: Model sẵn sàng huấn luyện.
    """
    if model_name is None:
        model_name = config.MODEL_NAME
    if num_classes is None:
        num_classes = config.NUM_CLASSES
    if freeze is None:
        freeze = config.FREEZE_BACKBONE

    print("\n" + "=" * 60)
    print("  KHỞI TẠO MÔ HÌNH")
    print("=" * 60)

    # Bước 1: Load pre-trained model
    model = load_pretrained_model(model_name, weights=weights)

    # Bước 2: Thay thế classifier
    model = replace_classifier(model, model_name, num_classes)

    # Bước 3: Freeze hoặc Fine-tune
    if freeze:
        model = freeze_backbone(model, model_name)
    else:
        model = unfreeze_last_layers(model, model_name)

    # Bước 4: Chuyển model sang device
    model = model.to(config.DEVICE)
    print(f"[Model] Model moved to: {config.DEVICE}")

    return model


def print_model_summary(model, model_name=None):
    """
    In cấu trúc mô hình và thống kê số lượng tham số.

    Hiển thị:
      - Cấu trúc đầy đủ của mô hình
      - Tổng số tham số
      - Số tham số trainable
      - Số tham số frozen

    Args:
        model (nn.Module): Model cần in thông tin.
        model_name (str, optional): Tên mô hình.
    """
    if model_name is None:
        model_name = config.MODEL_NAME

    print("\n" + "=" * 60)
    print(f"  CẤU TRÚC MÔ HÌNH: {model_name.upper()}")
    print("=" * 60)
    print(model)

    # Thống kê tham số
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params

    print("\n" + "-" * 60)
    print(f"  THỐNG KÊ THAM SỐ MÔ HÌNH")
    print("-" * 60)
    print(f"  Total Parameters     : {total_params:>12,}")
    print(f"  Trainable Parameters : {trainable_params:>12,}")
    print(f"  Frozen Parameters    : {frozen_params:>12,}")
    print(f"  Trainable Ratio      : {trainable_params / total_params * 100:.2f}%")
    print("-" * 60)

    return {
        "total": total_params,
        "trainable": trainable_params,
        "frozen": frozen_params,
    }


if __name__ == "__main__":
    # Test: Load và in cấu trúc ResNet50
    print("Testing model module...")
    model = get_model(model_name="resnet50", freeze=True)
    print_model_summary(model, "resnet50")
