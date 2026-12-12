import csv
from pathlib import Path
import random
from time import perf_counter

import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from dataset import AnimalsDataset, DATASET_DIR, NUM_CLASSES, SPLIT_DIR, get_transform
from model import ConvNeXtTiny


TRAIN_FILE = SPLIT_DIR / "train.xlsx"
VAL_FILE = SPLIT_DIR / "val.xlsx"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
EPOCHS = 50
BATCH_SIZE = 128
LEARNING_RATE = 0.0003
NUM_WORKERS = 12
RANDOM_SEED = 42
PRETRAINED = True


def train_model(model, data_loader, loss_function, optimizer, device, amp_enabled):
    model.train()
    total_loss = torch.zeros((), device=device)
    correct_count = torch.zeros((), dtype=torch.long, device=device)

    for batch, (images, labels) in enumerate(data_loader, 1):
        images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        # GPU 支持时使用 BF16 混合精度，损失和优化器仍保留必要的精度。
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            outputs = model(images)
            loss = loss_function(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.detach() * labels.size(0)
        correct_count += (outputs.argmax(dim=1) == labels).sum()
        if batch % 50 == 0:
            print(f"训练批次 {batch}/{len(data_loader)}", flush=True)

    sample_count = len(data_loader.dataset)
    return total_loss.item() / sample_count, correct_count.item() / sample_count


@torch.no_grad()
def val_model(model, data_loader, loss_function, device, amp_enabled):
    model.eval()
    total_loss = torch.zeros((), device=device)
    correct_count = torch.zeros((), dtype=torch.long, device=device)
    for images, labels in data_loader:
        images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            outputs = model(images)
            loss = loss_function(outputs, labels)
        total_loss += loss * labels.size(0)
        correct_count += (outputs.argmax(dim=1) == labels).sum()

    sample_count = len(data_loader.dataset)
    return total_loss.item() / sample_count, correct_count.item() / sample_count


def save_checkpoint(state, path):
    temporary_path = path.with_suffix(".tmp")
    torch.save(state, temporary_path)
    temporary_path.replace(path)


def main(pretrained=PRETRAINED):
    # 固定两组对照的划分和超参数，只切换初始化权重。
    random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    amp_enabled = use_cuda and torch.cuda.is_bf16_supported()
    torch.backends.cudnn.benchmark = use_cuda
    print(f"设备 {device} | ImageNet 预训练 {pretrained} | BF16 {amp_enabled}", flush=True)

    train_data = AnimalsDataset(DATASET_DIR, TRAIN_FILE, transform=get_transform(train=True))
    val_data = AnimalsDataset(DATASET_DIR, VAL_FILE, transform=get_transform())
    train_workers = NUM_WORKERS if use_cuda else 0
    val_workers = min(train_workers, 4)
    train_loader = DataLoader(
        train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=train_workers,
        pin_memory=use_cuda, persistent_workers=train_workers > 0,
    )
    val_loader = DataLoader(
        val_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=val_workers,
        pin_memory=use_cuda, persistent_workers=val_workers > 0,
    )
    print(f"训练集 {len(train_data)} 张 | 验证集 {len(val_data)} 张", flush=True)

    save_dir = OUTPUT_DIR / ("pretrained" if pretrained else "scratch")
    save_dir.mkdir(parents=True, exist_ok=True)
    best_path = save_dir / "best_convnext_tiny.pth"
    last_path = save_dir / "last_convnext_tiny.pth"
    model = ConvNeXtTiny(NUM_CLASSES, pretrained=pretrained and not last_path.exists())
    model = model.to(device=device, memory_format=torch.channels_last)
    loss_function = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.05, fused=use_cuda)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    # 保留最近一轮的状态，训练中断后可以接着运行。
    start_epoch = 1
    best_val_acc = -1.0
    history = []
    if last_path.exists():
        checkpoint = torch.load(last_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        history = checkpoint["history"]
        start_epoch = history[-1]["epoch"] + 1
        del checkpoint
        print(f"从第 {start_epoch} 轮开始", flush=True)
    if best_path.exists() and history:
        best_val_acc = torch.load(best_path, map_location="cpu", weights_only=True)["val_acc"]

    for epoch in range(start_epoch, EPOCHS + 1):
        started_at = perf_counter()
        learning_rate = optimizer.param_groups[0]["lr"]
        print(f"第 {epoch:02d}/{EPOCHS} 轮", flush=True)
        train_loss, train_acc = train_model(
            model, train_loader, loss_function, optimizer, device, amp_enabled,
        )
        val_loss, val_acc = val_model(model, val_loader, loss_function, device, amp_enabled)
        scheduler.step()

        # 只根据验证集准确率选取用于测试的权重。
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(
                {"model": model.state_dict(), "epoch": epoch, "val_acc": val_acc}, best_path,
            )

        history.append({
            "epoch": epoch,
            "learning_rate": learning_rate,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "seconds": perf_counter() - started_at,
        })
        save_checkpoint({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "history": history,
        }, last_path)
        with (save_dir / "history.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=history[0].keys())
            writer.writeheader()
            writer.writerows(history)
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | train loss {train_loss:.4f} acc {train_acc:.2%}"
            f" | val loss {val_loss:.4f} acc {val_acc:.2%} | {history[-1]['seconds']:.1f}s",
            flush=True,
        )
    print(f"最佳验证准确率 {best_val_acc:.2%}", flush=True)


if __name__ == "__main__":
    main()
