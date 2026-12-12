import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import AnimalsDataset, CLASS_NAMES, DATASET_DIR, NUM_CLASSES, SPLIT_DIR, get_transform
from model import ConvNeXtTiny
from train import BATCH_SIZE, OUTPUT_DIR, PRETRAINED


TEST_FILE = SPLIT_DIR / "test.xlsx"


@torch.no_grad()
def test_model(model, data_loader, loss_function, device, amp_enabled):
    model.eval()
    total_loss = torch.zeros((), device=device)
    true_labels, predictions, scores = [], [], []
    for images, labels in data_loader:
        true_labels.extend(labels.tolist())
        images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            outputs = model(images)
            total_loss += loss_function(outputs, labels)
        confidence, pred = outputs.float().softmax(dim=1).max(dim=1)
        predictions.extend(pred.tolist())
        scores.extend(confidence.tolist())
    return total_loss.item() / len(true_labels), np.array(true_labels), np.array(predictions), np.array(scores)


def plot_confusion_matrix(confusion, save_dir, model_name="ConvNeXt-Tiny"):
    fig, ax = plt.subplots(figsize=(9, 7.5), layout="constrained")
    matrix = ax.imshow(confusion, cmap="Blues", interpolation="nearest")
    fig.colorbar(matrix, ax=ax, shrink=0.80, label="Number of images")
    ax.set(
        xticks=range(NUM_CLASSES), yticks=range(NUM_CLASSES),
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
        xlabel="Predicted class", ylabel="True class",
        title=f"{model_name} on Animals-10 | Test confusion matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    threshold = confusion.max() / 2
    for row, col in np.ndindex(confusion.shape):
        count = confusion[row, col]
        color = "white" if count > threshold else "#133052"
        ax.text(col, row, str(count), ha="center", va="center", color=color)
    fig.savefig(save_dir / "confusion_matrix.png", dpi=180)
    plt.close(fig)


def plot_training_curves(save_dir, best_epoch):
    with (save_dir / "history.csv").open(encoding="utf-8", newline="") as file:
        history = list(csv.DictReader(file))
    epochs = [int(row["epoch"]) for row in history]
    fig, (loss_ax, acc_ax) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for split, label in (("train", "Train"), ("val", "Validation")):
        loss_ax.plot(epochs, [float(row[f"{split}_loss"]) for row in history], label=label)
        acc_ax.plot(epochs, [100 * float(row[f"{split}_acc"]) for row in history], label=label)
    for ax, ylabel in ((loss_ax, "Cross-entropy loss"), (acc_ax, "Accuracy (%)")):
        ax.axvline(best_epoch, color="#686868", linestyle="--", label=f"Best epoch {best_epoch}")
        ax.set(xlabel="Epoch", ylabel=ylabel)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.savefig(save_dir / "training_curves.png", dpi=180)
    plt.close(fig)


def plot_errors(confusion, test_data, true_labels, predictions, scores, save_dir):
    # 在最常见的若干混淆方向中各选一张高置信度误判图。
    errors = confusion.copy()
    np.fill_diagonal(errors, 0)
    pairs = sorted(zip(*np.nonzero(errors)), key=lambda pair: errors[pair], reverse=True)[:6]
    if not pairs:
        return
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.1), layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for ax, (true_id, pred_id) in zip(axes.flat, pairs):
        candidates = np.flatnonzero((true_labels == true_id) & (predictions == pred_id))
        index = candidates[scores[candidates].argmax()]
        with Image.open(test_data.dataset_dir / test_data.relative_paths[index]) as original:
            ax.imshow(ImageOps.contain(original.convert("RGB"), (420, 300)))
        ax.set_title(f"{CLASS_NAMES[true_id]} → {CLASS_NAMES[pred_id]}\n{errors[true_id, pred_id]} cases")
    fig.savefig(save_dir / "misclassified_examples.png", dpi=160)
    plt.close(fig)


def main(pretrained=PRETRAINED):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    amp_enabled = use_cuda and torch.cuda.is_bf16_supported()
    test_data = AnimalsDataset(DATASET_DIR, TEST_FILE, transform=get_transform())
    test_loader = DataLoader(
        test_data, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=4 if use_cuda else 0, pin_memory=use_cuda,
    )

    # 加载验证准确率最高的一轮权重，只在课程的测试集上计算结果。
    save_dir = OUTPUT_DIR / ("pretrained" if pretrained else "scratch")
    checkpoint = torch.load(save_dir / "best_convnext_tiny.pth", map_location="cpu", weights_only=True)
    model = ConvNeXtTiny(NUM_CLASSES).to(device=device, memory_format=torch.channels_last)
    model.load_state_dict(checkpoint["model"])
    loss_function = nn.CrossEntropyLoss(reduction="sum")
    test_loss, true_labels, predictions, scores = test_model(
        model, test_loader, loss_function, device, amp_enabled,
    )

    # 行是真实类别，列是预测类别。
    confusion = np.bincount(
        true_labels * NUM_CLASSES + predictions, minlength=NUM_CLASSES ** 2,
    ).reshape(NUM_CLASSES, NUM_CLASSES)
    support = confusion.sum(axis=1)
    predicted_count = confusion.sum(axis=0)
    correct_by_class = confusion.diagonal()
    precision = correct_by_class / np.maximum(predicted_count, 1)
    recall = correct_by_class / np.maximum(support, 1)
    f1 = np.divide(
        2 * precision * recall, precision + recall,
        out=np.zeros(NUM_CLASSES), where=precision + recall > 0,
    )
    metrics = {
        "model": "ConvNeXt-Tiny",
        "imagenet_pretrained": pretrained,
        "best_epoch": checkpoint["epoch"],
        "best_val_accuracy": checkpoint["val_acc"],
        "test_images": len(test_data),
        "test_correct": int(correct_by_class.sum()),
        "test_accuracy": float(correct_by_class.sum() / len(test_data)),
        "test_loss": test_loss,
        "macro_f1": float(f1.mean()),
    }
    with (save_dir / "test_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)
        file.write("\n")
    with (save_dir / "class_metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("class", "support", "precision", "recall", "f1"))
        writer.writerows(zip(CLASS_NAMES, support, precision, recall, f1))
    with (save_dir / "confusion_matrix.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("true_class", *CLASS_NAMES))
        writer.writerows((name, *row) for name, row in zip(CLASS_NAMES, confusion))
    with (save_dir / "test_predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("relative_path", "class_id", "predicted_id", "confidence"))
        writer.writerows(zip(test_data.relative_paths, true_labels, predictions, scores))

    plot_confusion_matrix(confusion, save_dir)
    plot_training_curves(save_dir, metrics["best_epoch"])
    plot_errors(confusion, test_data, true_labels, predictions, scores, save_dir)
    print(
        f"测试准确率 {metrics['test_accuracy']:.2%} "
        f"({metrics['test_correct']}/{metrics['test_images']}) | Macro-F1 {metrics['macro_f1']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
