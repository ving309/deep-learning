"""
main.py - Entry point cho dự án Big Cats Image Classification.

Chế độ chạy (--mode):
  train : huấn luyện 1 thí nghiệm (model + chiến lược)
  eval  : đánh giá 1 checkpoint trên tập test
  all   : chạy trọn bài: train 4 thí nghiệm rồi đánh giá + so sánh

Tham số:
  --model             resnet50 | vgg16 | densenet121
  --freeze            Feature Extraction (không ghi = Fine-tuning)
  --lr                learning rate (mặc định: 0.001 cho FE, 0.0001 cho FT)
  --batch_size        kích thước batch
  --epochs            số epoch tối đa
  --optimizer         adam | sgd
  --patience          số epoch chờ trước khi early stop
  --no_early_stopping tắt early stopping
  --ckpt              đường dẫn checkpoint (chỉ dùng cho --mode eval)

Ví dụ:
  python main.py --mode train --model resnet50 --freeze
  python main.py --mode train --model resnet50                # fine-tuning, lr 0.0001
  python main.py --mode eval  --model resnet50                # đánh giá models/resnet50_ft.pth
  python main.py --mode eval  --model resnet50 --freeze       # đánh giá models/resnet50_fe.pth
  python main.py --mode all                                   # chạy cả 4 thí nghiệm
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import config
from src.utils import set_seed, ensure_dirs, plot_training_history
from src.dataset import prepare_data
from src.model import get_model, print_model_summary
from src.train import train
from src.evaluate import full_evaluation, load_trained_model

# 4 thí nghiệm của bài: (model, freeze)
EXPERIMENTS = [
    ("resnet50", True),
    ("resnet50", False),
    ("vgg16", True),
    ("densenet121", True),
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Big Cats Image Classification - PyTorch Transfer Learning",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--mode", choices=["train", "eval", "all"], default="train")
    parser.add_argument("--model", choices=config.SUPPORTED_MODELS, default=config.MODEL_NAME)
    parser.add_argument("--freeze", action="store_true", default=False,
                        help="Feature Extraction. Không ghi = Fine-tuning.")
    parser.add_argument("--lr", type=float, default=None,
                        help="Learning rate (mặc định 0.001 cho FE, 0.0001 cho FT)")
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=config.NUM_EPOCHS)
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default=config.OPTIMIZER)
    parser.add_argument("--patience", type=int, default=config.EARLY_STOPPING_PATIENCE)
    parser.add_argument("--no_early_stopping", action="store_true", default=False)
    parser.add_argument("--ckpt", type=str, default=None, help="Checkpoint cho --mode eval")
    parser.add_argument("--run_name", type=str, default=None,
                        help="Tên thí nghiệm (mặc định <model>_<fe|ft>)")
    return parser.parse_args()


# Lấy LR mặc định một lần lúc import (run_training ghi đè config.LEARNING_RATE)
FE_LR = config.LEARNING_RATE
FT_LR = config.FINETUNE_LEARNING_RATE


def default_lr(freeze):
    return FE_LR if freeze else FT_LR


def run_training(model_name, freeze, lr, batch_size, epochs, optimizer, patience,
                 use_early_stopping, run_name=None, dataloaders=None):
    """Huấn luyện 1 thí nghiệm. Trả về history."""
    set_seed()
    if run_name is None:
        run_name = config.run_name(model_name, freeze)

    config.MODEL_NAME = model_name
    config.FREEZE_BACKBONE = freeze
    config.LEARNING_RATE = lr
    config.BATCH_SIZE = batch_size
    config.NUM_EPOCHS = epochs
    config.OPTIMIZER = optimizer
    config.EARLY_STOPPING_PATIENCE = patience
    config.USE_EARLY_STOPPING = use_early_stopping
    config.print_config()

    if dataloaders is None:
        dataloaders, *_ = prepare_data(batch_size)

    model = get_model(model_name=model_name, num_classes=config.NUM_CLASSES, freeze=freeze)
    print_model_summary(model, model_name)

    history = train(
        model=model,
        dataloaders=dataloaders,
        num_epochs=epochs,
        learning_rate=lr,
        optimizer_name=optimizer,
        save_path=os.path.join(config.MODELS_DIR, f"{run_name}.pth"),
        patience=patience,
        use_early_stopping=use_early_stopping,
        model_name=model_name,
        freeze=freeze,
        run_name=run_name,
    )

    plot_training_history(
        history,
        save_path=os.path.join(config.OUTPUTS_DIR, f"history_{run_name}.png"),
        title=run_name,
    )
    return history


def run_evaluation(model_name, freeze, batch_size, ckpt=None, run_name=None, test_loader=None):
    """Đánh giá 1 checkpoint trên tập test. Trả về dict kết quả hoặc None."""
    if run_name is None:
        run_name = config.run_name(model_name, freeze)
    if ckpt is None:
        ckpt = os.path.join(config.MODELS_DIR, f"{run_name}.pth")

    print("\n" + "=" * 60)
    print(f"  ĐÁNH GIÁ: {run_name}  ({ckpt})")
    print("=" * 60)

    if test_loader is None:
        dataloaders, *_ = prepare_data(batch_size)
        test_loader = dataloaders["test"]

    model, checkpoint = load_trained_model(model_name, freeze, path=ckpt, device=config.DEVICE)
    if checkpoint is None:
        print("[Error] Chưa có checkpoint. Hãy train trước:")
        print(f"  python main.py --mode train --model {model_name}{' --freeze' if freeze else ''}")
        return None

    results = full_evaluation(model, test_loader, name=run_name)
    results["best_epoch"] = checkpoint.get("epoch")
    results["best_val_acc"] = checkpoint.get("val_acc")
    return results


def run_all(args):
    """Chạy trọn bài: 4 thí nghiệm + đánh giá + bảng so sánh."""
    ensure_dirs()
    set_seed()
    dataloaders, *_ = prepare_data(args.batch_size)

    summary = []
    for model_name, freeze in EXPERIMENTS:
        history = run_training(
            model_name, freeze, default_lr(freeze), args.batch_size, args.epochs,
            args.optimizer, args.patience, not args.no_early_stopping,
            dataloaders=dataloaders,
        )
        res = run_evaluation(model_name, freeze, args.batch_size,
                             test_loader=dataloaders["test"])
        summary.append({
            "run": config.run_name(model_name, freeze),
            "model": model_name,
            "strategy": "Feature Extraction" if freeze else "Fine-tuning",
            "lr": default_lr(freeze),
            "epochs_run": len(history["train_acc"]),
            "best_epoch": history["best_epoch"],
            "best_val_acc": round(history["best_val_acc"], 2),
            "test_acc": round(res["accuracy"], 2),
            "macro_f1": round(res["report_dict"]["macro avg"]["f1-score"], 4),
            "time_min": round(history["total_time_sec"] / 60, 1),
        })

    path = os.path.join(config.OUTPUTS_DIR, "summary.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 90)
    print("  TỔNG KẾT 4 THÍ NGHIỆM")
    print("=" * 90)
    print(f"  {'Run':<16}{'Epochs':>8}{'Best ep':>9}{'Val Acc':>10}{'Test Acc':>10}{'Macro F1':>10}{'Time':>8}")
    for r in summary:
        print(f"  {r['run']:<16}{r['epochs_run']:>8}{r['best_epoch']:>9}{r['best_val_acc']:>9.2f}%"
              f"{r['test_acc']:>9.2f}%{r['macro_f1']:>10.4f}{r['time_min']:>6.1f}m")
    print(f"\n  Đã lưu: {path}")


def main():
    args = parse_args()

    print("\n" + "╔" + "═" * 58 + "╗")
    print("║  BIG CATS IMAGE CLASSIFICATION                          ║")
    print("║  PyTorch Transfer Learning                              ║")
    print("╚" + "═" * 58 + "╝")

    lr = args.lr if args.lr is not None else default_lr(args.freeze)

    if args.mode == "train":
        run_training(args.model, args.freeze, lr, args.batch_size, args.epochs,
                     args.optimizer, args.patience, not args.no_early_stopping,
                     run_name=args.run_name)
    elif args.mode == "eval":
        run_evaluation(args.model, args.freeze, args.batch_size, ckpt=args.ckpt,
                       run_name=args.run_name)
    else:
        run_all(args)


if __name__ == "__main__":
    main()
