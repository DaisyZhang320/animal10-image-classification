import csv
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import AnimalsDataset, CLASS_NAMES, DATASET_DIR, NUM_CLASSES, SPLIT_DIR
from test import plot_confusion_matrix, plot_training_curves
from train import BATCH_SIZE
from train_scratch import EPOCHS, IMAGE_SIZE, MODEL_NAMES, SAVE_DIR, create_model, image_transform


@torch.inference_mode()
def predict(models, dataset, device, use_flip):
    use_cuda = device.type == "cuda"
    amp_enabled = use_cuda and torch.cuda.is_bf16_supported()
    data_loader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4 if use_cuda else 0, pin_memory=use_cuda,
    )
    center_probs = {name: [] for name in models}
    flip_probs = {name: [] for name in models if use_flip}
    for images, _ in data_loader:
        images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        if use_flip:
            flipped = images.flip(-1)
        for name, model in models.items():
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                outputs = model(images)
                if use_flip:
                    flip_outputs = model(flipped)
            center = outputs.float().softmax(dim=1)
            center_probs[name].append(center.cpu())
            if use_flip:
                flip_probs[name].append(((center + flip_outputs.float().softmax(dim=1)) / 2).cpu())
    return {name: torch.cat(batches) for name, batches in center_probs.items()}, {
        name: torch.cat(batches) for name, batches in flip_probs.items()
    }


def mean_probabilities(probabilities, names):
    return torch.stack([probabilities[name] for name in names]).mean(dim=0)


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    models, checkpoints = {}, {}
    for name in MODEL_NAMES:
        model_dir = SAVE_DIR / name
        with (model_dir / "history.csv").open(encoding="utf-8", newline="") as file:
            history = list(csv.DictReader(file))
        if len(history) != EPOCHS:
            raise RuntimeError(f"{name} 尚未完成 {EPOCHS} 轮训练")
        checkpoint = torch.load(model_dir / "best.pth", map_location="cpu", weights_only=True)
        model = create_model(name).to(device=device, memory_format=torch.channels_last)
        model.load_state_dict(checkpoint["model"])
        models[name] = model.eval()
        checkpoints[name] = {"epoch": checkpoint["epoch"], "val_accuracy": checkpoint["val_acc"]}
        plot_training_curves(model_dir, checkpoint["epoch"])

    # 先用验证集比较单模型、水平翻转和两模型集成。
    val_data = AnimalsDataset(DATASET_DIR, SPLIT_DIR / "val.xlsx", transform=image_transform())
    val_labels = torch.tensor(val_data.labels)
    center_probs, flip_probs = predict(models, val_data, device, use_flip=True)
    choices = []
    for names in [(name,) for name in MODEL_NAMES] + [MODEL_NAMES]:
        for use_flip, probabilities in [(False, center_probs), (True, flip_probs)]:
            pred = mean_probabilities(probabilities, names).argmax(dim=1)
            correct = int((pred == val_labels).sum())
            choices.append({
                "models": names, "horizontal_flip": use_flip, "val_correct": correct,
                "val_accuracy": correct / len(val_data),
            })
    # 同分时优先使用前向次数更少的方案。
    selected = max(choices, key=lambda row: (
        row["val_correct"], -len(row["models"]) * (1 + row["horizontal_flip"]),
    ))
    with (SAVE_DIR / "validation_results.json").open("w", encoding="utf-8") as file:
        json.dump({
            "validation_images": len(val_data), "checkpoints": checkpoints, "candidates": choices, "selected": selected,
        }, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(f"从验证集选定 {selected}", flush=True)

    # 选定方案后，再读取并评估课程测试集。
    test_data = AnimalsDataset(DATASET_DIR, SPLIT_DIR / "test.xlsx", transform=image_transform())
    names = selected["models"]
    use_flip = selected["horizontal_flip"]
    test_center, test_flip = predict({name: models[name] for name in names}, test_data, device, use_flip)
    probabilities = mean_probabilities(test_flip if use_flip else test_center, names)
    scores, predictions = probabilities.max(dim=1)
    true_labels = np.array(test_data.labels)
    predictions = predictions.numpy()
    confusion = np.bincount(
        true_labels * NUM_CLASSES + predictions, minlength=NUM_CLASSES ** 2,
    ).reshape(NUM_CLASSES, NUM_CLASSES)
    support = confusion.sum(axis=1)
    correct = confusion.diagonal()
    precision = correct / np.maximum(confusion.sum(axis=0), 1)
    recall = correct / np.maximum(support, 1)
    f1 = np.divide(
        2 * precision * recall, precision + recall,
        out=np.zeros(NUM_CLASSES), where=precision + recall > 0,
    )
    metrics = {
        "imagenet_pretrained": False, "epochs": EPOCHS, "image_size": IMAGE_SIZE,
        "models": {name: checkpoints[name] for name in names},
        "horizontal_flip": use_flip, "validation_accuracy": selected["val_accuracy"],
        "test_images": len(test_data), "test_correct": int(correct.sum()),
        "test_accuracy": float(correct.sum() / len(test_data)), "macro_f1": float(f1.mean()),
    }
    with (SAVE_DIR / "test_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)
        file.write("\n")
    with (SAVE_DIR / "test_predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("relative_path", "class_id", "predicted_id", "confidence"))
        writer.writerows(zip(test_data.relative_paths, true_labels, predictions, scores.tolist()))
    with (SAVE_DIR / "class_metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("class", "support", "precision", "recall", "f1"))
        writer.writerows(zip(CLASS_NAMES, support, precision, recall, f1))
    with (SAVE_DIR / "confusion_matrix.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("true_class", *CLASS_NAMES))
        writer.writerows((name, *row) for name, row in zip(CLASS_NAMES, confusion))
    plot_confusion_matrix(confusion, SAVE_DIR, " + ".join(names))
    print(
        f"测试准确率 {metrics['test_accuracy']:.2%} ({metrics['test_correct']}/{metrics['test_images']})"
        f" | Macro-F1 {metrics['macro_f1']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
