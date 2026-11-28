"""
train.py - Vòng lặp huấn luyện, lưu best_model.pth và ghi log TensorBoard.

Module này cung cấp:
  - EarlyStopping class: dừng sớm khi val_acc không cải thiện.
  - Hàm train_one_epoch: Huấn luyện một epoch.
  - Hàm validate: Đánh giá trên tập validation.
  - Hàm train: Vòng lặp huấn luyện chính với TensorBoard logging
               và early stopping.

Thay đổi so với bản cũ:
  - [Sửa lỗi] Gọi freeze_bn_stats() sau model.train(): BatchNorm của các
    lớp bị freeze không còn cập nhật running stats.
  - [Sửa lỗi] Mỗi thí nghiệm ghi TensorBoard vào thư mục con riêng
    (tensorboard_logs/<run_name>), không còn chồng các đường lên nhau.
  - [Sửa lỗi] Checkpoint lưu đúng tên model (model_name truyền vào).
  - [Cải tiến] history có thêm best_epoch, epoch_time, lưu ra JSON.
"""

import os
import time

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src import config
from src.model import freeze_bn_stats
from src.utils import save_checkpoint, ensure_dirs, save_history


# ==============================================================================
# EARLY STOPPING
# ==============================================================================

class EarlyStopping:
    """
    Early Stopping: Dừng training khi val_acc không cải thiện sau `patience` epochs.

    Cách hoạt động:
      - Lần đầu gọi: lưu best_score = current_score.
      - Các lần sau: nếu current_score > best_score + min_delta → reset counter.
                     Ngược lại → counter += 1.
      - Khi counter >= patience → early_stop = True.

    Args:
        patience (int): Số epochs chờ đợi không cải thiện trước khi dừng.
        min_delta (float): Ngưỡng cải thiện tối thiểu.
        mode (str): 'max' cho accuracy (càng cao càng tốt),
                    'min' cho loss (càng thấp càng tốt).
        verbose (bool): In thông báo mỗi lần không cải thiện.
    """

    def __init__(self, patience=5, min_delta=0.0, mode='max', verbose=True):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, current_score):
        # Lần đầu tiên → coi như cải thiện
        if self.best_score is None:
            self.best_score = current_score
            return False

        # So sánh theo mode
        if self.mode == 'max':
            improved = current_score > (self.best_score + self.min_delta)
        else:  # mode == 'min'
            improved = current_score < (self.best_score - self.min_delta)

        if improved:
            self.best_score = current_score
            self.counter = 0
        else:
            self.counter += 1
            if self.verbose:
                print(
                    f"  [EarlyStopping] Không cải thiện "
                    f"{self.counter}/{self.patience} epochs "
                    f"(best: {self.best_score:.4f}, current: {current_score:.4f})"
                )
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop


# ==============================================================================
# HUẤN LUYỆN MỘT EPOCH
# ==============================================================================

def train_one_epoch(model, dataloader, criterion, optimizer, device=None):
    """
    Huấn luyện mô hình trong một epoch.

    Args:
        model (nn.Module): Model cần huấn luyện.
        dataloader (DataLoader): DataLoader cho tập train.
        criterion: Hàm loss.
        optimizer: Optimizer.
        device: Thiết bị tính toán. Default: config.DEVICE

    Returns:
        tuple: (average_loss, accuracy_percent)
    """
    if device is None:
        device = config.DEVICE

    model.train()
    freeze_bn_stats(model)   # giữ cố định BatchNorm của các lớp bị freeze

    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(dataloader, desc="  Training", leave=False, ncols=100)

    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "acc": f"{100.0 * correct / total:.2f}%"
        })

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total

    return epoch_loss, epoch_acc


# ==============================================================================
# ĐÁNH GIÁ TRÊN TẬP VALIDATION
# ==============================================================================

def validate(model, dataloader, criterion, device=None):
    """
    Đánh giá mô hình trên tập validation.

    Args:
        model (nn.Module): Model cần đánh giá.
        dataloader (DataLoader): DataLoader cho tập validation.
        criterion: Hàm loss.
        device: Thiết bị tính toán. Default: config.DEVICE

    Returns:
        tuple: (average_loss, accuracy_percent)
    """
    if device is None:
        device = config.DEVICE

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        pbar = tqdm(dataloader, desc="  Validating", leave=False, ncols=100)

        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total

    return epoch_loss, epoch_acc


# ==============================================================================
# VÒNG LẶP HUẤN LUYỆN CHÍNH (MAIN TRAINING LOOP)
# ==============================================================================

def train(model, dataloaders, num_epochs=None, learning_rate=None,
          optimizer_name=None, save_path=None, log_dir=None,
          patience=None, min_delta=None, use_early_stopping=None,
          model_name=None, freeze=None, run_name=None):
    """
    Vòng lặp huấn luyện chính với TensorBoard logging, auto-save best model,
    và early stopping.

    Pipeline mỗi epoch:
      1. Train trên tập train
      2. Validate trên tập val
      3. Log metrics lên TensorBoard
      4. Nếu val_acc cải thiện → lưu checkpoint
      5. Nếu không cải thiện sau `patience` epochs → dừng sớm

    Args:
        model (nn.Module): Model cần huấn luyện.
        dataloaders (dict): {"train": DataLoader, "val": DataLoader}
        num_epochs (int, optional): Số epochs tối đa. Default: config.NUM_EPOCHS
        learning_rate (float, optional): Learning rate. Default: config.LEARNING_RATE
        optimizer_name (str, optional): "adam"/"sgd". Default: config.OPTIMIZER
        save_path (str, optional): Đường dẫn lưu model. Default: models/<model>_<fe|ft>.pth
        log_dir (str, optional): Thư mục TensorBoard logs. Default: config.TENSORBOARD_LOG_DIR
        patience (int, optional): Số epochs chờ đợi trước khi dừng.
            Default: config.EARLY_STOPPING_PATIENCE
        min_delta (float, optional): Ngưỡng cải thiện tối thiểu.
            Default: config.EARLY_STOPPING_MIN_DELTA
        use_early_stopping (bool, optional): Bật/tắt early stopping.
            Default: config.USE_EARLY_STOPPING
        model_name (str, optional): Tên kiến trúc, ghi vào checkpoint.
        freeze (bool, optional): True = FE, False = FT, ghi vào checkpoint.
        run_name (str, optional): Tên thí nghiệm, dùng đặt thư mục TensorBoard
            và tên file history. Default: "<model_name>_<fe|ft>"

    Returns:
        dict: Training history
            {
                "train_loss": [...],
                "val_loss": [...],
                "train_acc": [...],
                "val_acc": [...],
                "best_val_acc": float,
                "stopped_epoch": int,   # epoch dừng thực tế (hoặc num_epochs nếu chạy hết)
                "early_stopped": bool,
            }
    """
    # --- Giá trị mặc định ---
    if num_epochs is None:
        num_epochs = config.NUM_EPOCHS
    if learning_rate is None:
        learning_rate = config.LEARNING_RATE
    if optimizer_name is None:
        optimizer_name = config.OPTIMIZER
    if log_dir is None:
        log_dir = config.TENSORBOARD_LOG_DIR
    if patience is None:
        patience = config.EARLY_STOPPING_PATIENCE
    if min_delta is None:
        min_delta = config.EARLY_STOPPING_MIN_DELTA
    if use_early_stopping is None:
        use_early_stopping = config.USE_EARLY_STOPPING
    if model_name is None:
        model_name = config.MODEL_NAME
    if freeze is None:
        freeze = config.FREEZE_BACKBONE
    if run_name is None:
        run_name = config.run_name(model_name, freeze)
    if save_path is None:
        save_path = config.checkpoint_path(model_name, freeze)
    # Mỗi thí nghiệm một thư mục log riêng
    log_dir = os.path.join(log_dir, run_name)

    ensure_dirs()
    device = config.DEVICE

    # ----- Loss -----
    criterion = nn.CrossEntropyLoss()

    # ----- Optimizer (chỉ optimize params có requires_grad=True) -----
    trainable_params = filter(lambda p: p.requires_grad, model.parameters())

    if optimizer_name.lower() == "adam":
        optimizer = torch.optim.Adam(trainable_params, lr=learning_rate)
    elif optimizer_name.lower() == "sgd":
        optimizer = torch.optim.SGD(trainable_params, lr=learning_rate, momentum=0.9)
    else:
        raise ValueError(
            f"Optimizer '{optimizer_name}' is not supported. Choose 'adam' or 'sgd'."
        )

    # ----- TensorBoard -----
    writer = SummaryWriter(log_dir=log_dir)
    print(f"[TensorBoard] Logging to: {log_dir}")
    print(f"[TensorBoard] Run: tensorboard --logdir={log_dir}")

    # ----- Early Stopping -----
    early_stopper = None
    if use_early_stopping:
        early_stopper = EarlyStopping(
            patience=patience,
            min_delta=min_delta,
            mode='max',        # theo dõi val_acc
            verbose=True,
        )
        print(f"[EarlyStopping] ENABLED | patience={patience} | min_delta={min_delta}")
    else:
        print(f"[EarlyStopping] DISABLED")

    # ----- History -----
    history = {
        "run_name": run_name,
        "model_name": model_name,
        "freeze": freeze,
        "learning_rate": learning_rate,
        "batch_size": dataloaders["train"].batch_size,
        "optimizer": optimizer_name,
        "max_epochs": num_epochs,
        "patience": patience if use_early_stopping else None,
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "epoch_time": [],
        "best_val_acc": 0.0,
        "best_epoch": 0,
        "stopped_epoch": num_epochs,
        "early_stopped": False,
        "total_time_sec": 0.0,
        "checkpoint": save_path,
    }

    best_val_acc = 0.0
    start_time = time.time()

    print("\n" + "=" * 60)
    print("  BẮT ĐẦU HUẤN LUYỆN")
    print("=" * 60)
    print(f"  Max Epochs     : {num_epochs}")
    print(f"  Learning Rate  : {learning_rate}")
    print(f"  Optimizer      : {optimizer_name}")
    print(f"  Early Stopping : "
          f"{'ON (patience=' + str(patience) + ')' if use_early_stopping else 'OFF'}")
    print(f"  Device         : {device}")
    print("=" * 60)

    for epoch in range(1, num_epochs + 1):
        epoch_start = time.time()

        print(f"\n{'─' * 60}")
        print(f"  Epoch [{epoch}/{num_epochs}]")
        print(f"{'─' * 60}")

        # ---- Train ----
        train_loss, train_acc = train_one_epoch(
            model, dataloaders["train"], criterion, optimizer, device
        )

        # ---- Validate ----
        val_loss, val_acc = validate(
            model, dataloaders["val"], criterion, device
        )

        epoch_time = time.time() - epoch_start

        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss  : {val_loss:.4f} | Val Acc  : {val_acc:.2f}%")
        print(f"  Time      : {epoch_time:.1f}s")

        # ---- Log TensorBoard ----
        writer.add_scalars("Loss", {
            "train": train_loss,
            "val": val_loss,
        }, epoch)

        writer.add_scalars("Accuracy", {
            "train": train_acc,
            "val": val_acc,
        }, epoch)

        writer.add_scalar("Learning_Rate", learning_rate, epoch)

        # ---- Lưu History ----
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["epoch_time"].append(epoch_time)

        # ---- Lưu Best Model ----
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            history["best_val_acc"] = best_val_acc
            history["best_epoch"] = epoch
            save_checkpoint(model, optimizer, epoch, val_acc, save_path,
                            model_name=model_name, freeze=freeze)
            print(f"  ★ New best model saved! Val Acc: {val_acc:.2f}%")

        # ---- Early Stopping Check ----
        if early_stopper is not None:
            if early_stopper(val_acc):
                history["stopped_epoch"] = epoch
                history["early_stopped"] = True
                print("\n" + "!" * 60)
                print(f"  🛑 EARLY STOPPING tại epoch {epoch}/{num_epochs}")
                print(f"     Val Acc không cải thiện trong {patience} epochs liên tiếp.")
                print(f"     Best Val Acc: {best_val_acc:.2f}%")
                print("!" * 60)
                break

    # ---- Kết thúc ----
    total_time = time.time() - start_time
    writer.close()

    actual_epochs = len(history["train_acc"])
    history["total_time_sec"] = total_time
    if not history["early_stopped"]:
        history["stopped_epoch"] = actual_epochs
    save_history(history, run_name)

    print("\n" + "=" * 60)
    print("  HUẤN LUYỆN HOÀN TẤT")
    print("=" * 60)
    print(f"  Epochs chạy    : {actual_epochs}/{num_epochs}")
    print(f"  Total Time     : {total_time:.1f}s ({total_time / 60:.1f} min)")
    print(f"  Best Val Acc   : {best_val_acc:.2f}% (epoch {history['best_epoch']})")
    print(f"  Model saved at : {save_path}")
    if history["early_stopped"]:
        print(f"  ⚠️  Early stopped at epoch {history['stopped_epoch']}")
    else:
        print(f"  ✅ Đã chạy hết {num_epochs} epochs (không kích hoạt early stopping)")
    print("=" * 60)

    return history


if __name__ == "__main__":
    print("train.py - Module huấn luyện với Early Stopping.")
    print("Sử dụng main.py để chạy huấn luyện đầy đủ.")