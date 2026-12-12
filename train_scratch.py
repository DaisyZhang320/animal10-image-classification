import csv
import random
from time import perf_counter

import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models import resnet34

from dataset import AnimalsDataset, DATASET_DIR, NUM_CLASSES, SPLIT_DIR
from model import ConvNeXtTiny
from train import BATCH_SIZE, NUM_WORKERS, OUTPUT_DIR, RANDOM_SEED, save_checkpoint, train_model, val_model


SAVE_DIR = OUTPUT_DIR / "from_scratch"
MODEL_NAMES = ("ResNet-34", "ConvNeXt-Tiny")
IMAGE_SIZE = 192
EPOCHS = 100
WARMUP_EPOCHS = 5


def create_model(name):
    # 两种网络都使用随机初始化。
    if name == "ResNet-34":
        return resnet34(weights=None, num_classes=NUM_CLASSES, zero_init_residual=True)
    if name == "ConvNeXt-Tiny":
        return ConvNeXtTiny(NUM_CLASSES, pretrained=False)
    raise ValueError(f"未知模型 {name}")


def image_transform(train=False):
    if train:
        # 提高最小裁剪面积，减少动物主体被截掉的情况。
        steps = [
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.45, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
        ]
    else:
        steps = [transforms.Resize(224), transforms.CenterCrop(IMAGE_SIZE)]
    steps += [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
    return transforms.Compose(steps)


def main(name, model_factory=create_model, output_dir=SAVE_DIR, use_sgd=None):
    random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    amp_enabled = use_cuda and torch.cuda.is_bf16_supported()
    torch.backends.cudnn.benchmark = use_cuda

    # 沿用课程原始训练和验证划分。
    train_data = AnimalsDataset(DATASET_DIR, SPLIT_DIR / "train.xlsx", transform=image_transform(train=True))
    val_data = AnimalsDataset(DATASET_DIR, SPLIT_DIR / "val.xlsx", transform=image_transform())
    train_workers = NUM_WORKERS if use_cuda else 0
    val_workers = 4 if use_cuda else 0
    train_loader = DataLoader(
        train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=train_workers,
        pin_memory=use_cuda, persistent_workers=train_workers > 0,
    )
    val_loader = DataLoader(
        val_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=val_workers,
        pin_memory=use_cuda, persistent_workers=val_workers > 0,
    )

    model = model_factory(name).to(device=device, memory_format=torch.channels_last)
    train_loss_function = nn.CrossEntropyLoss(label_smoothing=0.05)
    val_loss_function = nn.CrossEntropyLoss()
    if use_sgd is None:
        use_sgd = name == "ResNet-34"
    if use_sgd:
        optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=2e-4, nesterov=True, fused=use_cuda)
    else:
        optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.05, fused=use_cuda)
    warmup = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.2, total_iters=WARMUP_EPOCHS)
    cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS - WARMUP_EPOCHS, eta_min=1e-6)
    scheduler = optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], milestones=[WARMUP_EPOCHS])

    save_dir = output_dir / name
    save_dir.mkdir(parents=True, exist_ok=True)
    best_path = save_dir / "best.pth"
    last_path = save_dir / "last.pth"
    history = []
    best_val_acc = -1.0
    if last_path.exists():
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        history = checkpoint["history"]
        del checkpoint
        best_val_acc = torch.load(best_path, map_location="cpu", weights_only=True)["val_acc"]

    print(
        f"{name} | 随机初始化 | {device} | BF16 {amp_enabled} | {IMAGE_SIZE}×{IMAGE_SIZE}"
        f" | 训练 {len(train_data)} 张 | 验证 {len(val_data)} 张 | 从第 {len(history) + 1} 轮开始",
        flush=True,
    )
    for epoch in range(len(history) + 1, EPOCHS + 1):
        started_at = perf_counter()
        learning_rate = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = train_model(model, train_loader, train_loss_function, optimizer, device, amp_enabled)
        val_loss, val_acc = val_model(model, val_loader, val_loss_function, device, amp_enabled)
        scheduler.step()

        # 以验证集准确率选择保存的权重。
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint({"model": model.state_dict(), "epoch": epoch, "val_acc": val_acc}, best_path)
        history.append({
            "epoch": epoch, "learning_rate": learning_rate, "train_loss": train_loss,
            "train_acc": train_acc, "val_loss": val_loss, "val_acc": val_acc,
            "seconds": perf_counter() - started_at,
        })
        save_checkpoint({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "history": history,
        }, last_path)
        with (save_dir / "history.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=history[0].keys())
            writer.writeheader()
            writer.writerows(history)
        print(
            f"{name} Epoch {epoch:03d}/{EPOCHS} | train {train_acc:.2%} | val {val_acc:.2%}"
            f" | best {best_val_acc:.2%} | {history[-1]['seconds']:.1f}s",
            flush=True,
        )
    print(f"{name} 训练完成 | 最佳验证准确率 {best_val_acc:.2%}", flush=True)


if __name__ == "__main__":
    for model_name in MODEL_NAMES:
        main(model_name)
