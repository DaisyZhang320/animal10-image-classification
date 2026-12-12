from torchvision.models import efficientnet_v2_s, regnet_y_3_2gf, resnet50

from dataset import NUM_CLASSES
from train import OUTPUT_DIR
from train_scratch import create_model as create_baseline_model, main as train


SAVE_DIR = OUTPUT_DIR / "candidate_models"
MODEL_BUILDERS = {
    "ResNet-50": resnet50,
    "RegNetY-3.2GF": regnet_y_3_2gf,
    "EfficientNetV2-S": efficientnet_v2_s,
}


def create_model(name):
    # 旧模型只参加对照评估，新模型全部从随机权重开始训练。
    if name not in MODEL_BUILDERS:
        return create_baseline_model(name)
    kwargs = {"zero_init_residual": True} if name == "ResNet-50" else {}
    return MODEL_BUILDERS[name](weights=None, num_classes=NUM_CLASSES, **kwargs)


if __name__ == "__main__":
    for name in MODEL_BUILDERS:
        train(name, model_factory=create_model, output_dir=SAVE_DIR, use_sgd=name != "EfficientNetV2-S")
