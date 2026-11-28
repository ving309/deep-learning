"""
predict.py - Dự đoán loài mèo lớn cho 1 ảnh hoặc cả 1 thư mục ảnh.

Cách dùng:
    python predict.py duong_dan_anh.jpg
    python predict.py duong_dan_anh.jpg --model densenet121 --freeze
    python predict.py test/tiger                      # cả thư mục
    python predict.py anh.jpg --ckpt models/resnet50_ft.pth --model resnet50

Mặc định dùng checkpoint ResNet50 Fine-tuning: models/resnet50_ft.pth
"""
import argparse
import os
import sys

import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import config
from src.dataset import get_test_transforms, VALID_EXTENSIONS
from src.evaluate import load_trained_model


def load_model(model_name="resnet50", freeze=False, ckpt_path=None):
    if ckpt_path is None:
        ckpt_path = config.checkpoint_path(model_name, freeze)
    model, ckpt = load_trained_model(model_name, freeze, path=ckpt_path, device=config.DEVICE)
    if ckpt is None:
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {ckpt_path}")
    return model


def predict_image(model, image_path):
    """Trả về (tên class dự đoán, tensor xác suất 4 class)."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Không tìm thấy ảnh: {image_path}")
    image = Image.open(image_path).convert("RGB")
    x = get_test_transforms()(image).unsqueeze(0).to(config.DEVICE)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].cpu()
    return config.CLASS_NAMES[int(probs.argmax())], probs


def print_prediction(image_path, label, probs):
    print(f"\nẢnh      : {image_path}")
    print(f"Dự đoán  : {label.upper()}  ({probs.max() * 100:.2f}%)")
    for name, p in sorted(zip(config.CLASS_NAMES, probs.tolist()), key=lambda t: -t[1]):
        print(f"  {name:>8}: {p * 100:6.2f}%  {'█' * int(p * 40)}")


def main():
    parser = argparse.ArgumentParser(description="Dự đoán loài mèo lớn")
    parser.add_argument("path", help="Đường dẫn 1 ảnh hoặc 1 thư mục ảnh")
    parser.add_argument("--model", default="resnet50", choices=config.SUPPORTED_MODELS)
    parser.add_argument("--freeze", action="store_true",
                        help="Dùng checkpoint Feature Extraction (<model>_fe.pth)")
    parser.add_argument("--ckpt", default=None, help="Đường dẫn checkpoint tự chọn")
    args = parser.parse_args()

    model = load_model(args.model, args.freeze, args.ckpt)

    if os.path.isdir(args.path):
        files = sorted(f for f in os.listdir(args.path) if f.lower().endswith(VALID_EXTENSIONS))
        true_label = os.path.basename(os.path.normpath(args.path))
        correct = 0
        for f in files:
            label, probs = predict_image(model, os.path.join(args.path, f))
            ok = label == true_label
            correct += ok
            print(f"{'✓' if ok else '✗'} {f:<35} → {label:<8} ({probs.max() * 100:5.1f}%)")
        if true_label in config.CLASS_NAMES and files:
            print(f"\nĐúng {correct}/{len(files)} ảnh ({correct / len(files) * 100:.2f}%)")
    else:
        label, probs = predict_image(model, args.path)
        print_prediction(args.path, label, probs)


if __name__ == "__main__":
    main()
