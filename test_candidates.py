import csv
from itertools import combinations
import json

import numpy as np
import torch

from dataset import AnimalsDataset, DATASET_DIR, NUM_CLASSES, SPLIT_DIR
from test import plot_confusion_matrix
from test_scratch import predict
from train_candidates import MODEL_BUILDERS, SAVE_DIR, create_model
from train_scratch import EPOCHS, MODEL_NAMES, SAVE_DIR as BASELINE_DIR, image_transform


def write_json(path, data):
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")


def score(probabilities, labels, weights):
    probabilities = torch.stack([probabilities[name] * weight for name, weight in weights.items()]).sum(dim=0)
    return int((probabilities.argmax(dim=1) == labels).sum())


def evaluate(predictions, labels):
    confusion = np.bincount(
        labels.numpy() * NUM_CLASSES + predictions.numpy(), minlength=NUM_CLASSES ** 2,
    ).reshape(NUM_CLASSES, NUM_CLASSES)
    correct = confusion.diagonal()
    denominator = confusion.sum(axis=0) + confusion.sum(axis=1)
    f1 = np.divide(2 * correct, denominator, out=np.zeros(NUM_CLASSES), where=denominator > 0)
    return {"correct": int(correct.sum()), "accuracy": int(correct.sum()) / len(labels), "macro_f1": float(f1.mean())}


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    models, checkpoints = {}, {}
    for folder, names in [(BASELINE_DIR, MODEL_NAMES), (SAVE_DIR, MODEL_BUILDERS)]:
        for name in names:
            with (folder / name / "history.csv").open(encoding="utf-8", newline="") as file:
                history = list(csv.DictReader(file))
            checkpoint = torch.load(folder / name / "best.pth", map_location="cpu", weights_only=True)
            best = max(history, key=lambda row: float(row["val_acc"]))
            if int(best["epoch"]) != checkpoint["epoch"] or float(best["val_acc"]) != checkpoint["val_acc"]:
                raise RuntimeError(f"{name} 的权重和训练记录不一致")
            if folder == SAVE_DIR and len(history) != EPOCHS:
                raise RuntimeError(f"{name} 尚未跑完 {EPOCHS} 轮")
            model = create_model(name).to(device=device, memory_format=torch.channels_last)
            model.load_state_dict(checkpoint["model"])
            models[name] = model.eval()
            checkpoints[name] = {"epoch": checkpoint["epoch"], "training_epochs": len(history)}

    # 先在验证集上选择每个模型的推理方式，再选择集成模型和系数。
    val_data = AnimalsDataset(DATASET_DIR, SPLIT_DIR / "val.xlsx", transform=image_transform())
    val_labels = torch.tensor(val_data.labels)
    centers, flips = predict(models, val_data, device, use_flip=True)
    val_probabilities, single_rows = {}, {}
    for name in models:
        count_center = score(centers, val_labels, {name: 1.0})
        count_flip = score(flips, val_labels, {name: 1.0})
        use_flip = count_flip > count_center
        val_probabilities[name] = flips[name] if use_flip else centers[name]
        single_rows[name] = {
            **checkpoints[name], "center_correct": count_center, "flip_correct": count_flip,
            "horizontal_flip": use_flip, "val_correct": max(count_center, count_flip),
        }
    best_single = max(models, key=lambda name: single_rows[name]["val_correct"])
    blends = []
    for size in range(2, len(models) + 1):
        for names in combinations(models, size):
            choices = [dict.fromkeys(names, 1 / size)]
            if size == 2:
                choices += [dict(zip(names, weights)) for weights in [(0.75, 0.25), (0.25, 0.75)]]
            for weights in choices:
                blends.append({"weights": weights, "val_correct": score(val_probabilities, val_labels, weights)})
    best_blend = max(blends, key=lambda row: (row["val_correct"], -len(row["weights"])))
    selected = "ensemble" if best_blend["val_correct"] > single_rows[best_single]["val_correct"] else best_single
    write_json(SAVE_DIR / "validation.json", {
        "images": len(val_data), "single_models": single_rows, "best_single": best_single,
        "ensemble_candidates": blends, "best_ensemble": best_blend, "selected": selected,
    })
    print(f"VALIDATION_SELECTED {selected}; BEST_ENSEMBLE {best_blend}", flush=True)

    # 方案已固定，逐图记录五个单模型和验证集选出的集成方案。
    test_data = AnimalsDataset(DATASET_DIR, SPLIT_DIR / "test.xlsx", transform=image_transform())
    labels = torch.tensor(test_data.labels)
    centers, flips = predict(models, test_data, device, use_flip=True)
    test_probabilities = {name: (flips if single_rows[name]["horizontal_flip"] else centers)[name] for name in models}
    predictions = {name: values.argmax(dim=1) for name, values in test_probabilities.items()}
    predictions["ensemble"] = torch.stack([
        test_probabilities[name] * weight for name, weight in best_blend["weights"].items()
    ]).sum(dim=0).argmax(dim=1)
    correct = {name: values == labels for name, values in predictions.items()}
    metrics = {name: evaluate(values, labels) for name, values in predictions.items()}
    reference = correct[best_single]
    ensemble = correct["ensemble"]
    write_json(SAVE_DIR / "test_metrics.json", {
        "imagenet_pretrained": False, "images": len(test_data), "models": metrics, "selected": selected,
        "best_single": best_single, "ensemble_weights": best_blend["weights"],
        "ensemble_repairs": int((~reference & ensemble).sum()),
        "ensemble_regressions": int((reference & ~ensemble).sum()),
    })

    # 分开统计两者判对的样本、各自独有的正确样本和共同误判。
    with (SAVE_DIR / "pairwise.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("model_a", "model_b", "both_correct", "only_a_correct", "only_b_correct",
                         "both_wrong", "different_predictions", "oracle_accuracy"))
        for a, b in combinations(models, 2):
            ca, cb = correct[a], correct[b]
            writer.writerow((a, b, int((ca & cb).sum()), int((ca & ~cb).sum()), int((~ca & cb).sum()),
                             int((~ca & ~cb).sum()), int((predictions[a] != predictions[b]).sum()),
                             int((ca | cb).sum()) / len(labels)))
    with (SAVE_DIR / "test_predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("relative_path", "class_id", *predictions))
        writer.writerows(zip(test_data.relative_paths, test_data.labels, *(p.tolist() for p in predictions.values())))
    decision = predictions[selected]
    confusion = np.bincount(
        labels.numpy() * NUM_CLASSES + decision.numpy(), minlength=NUM_CLASSES ** 2,
    ).reshape(NUM_CLASSES, NUM_CLASSES)
    title = selected if selected != "ensemble" else "CNN ensemble"
    plot_confusion_matrix(confusion, SAVE_DIR, title)
    print(f"TEST_COMPLETE {metrics}", flush=True)


if __name__ == "__main__":
    main()
