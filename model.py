import torch.nn as nn
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny


class ConvNeXtTiny(nn.Module):
    def __init__(self, num_classes=10, pretrained=False):
        super().__init__()
        weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        self.convnext = convnext_tiny(weights=weights)

        # 全连接层输出 Animals-10 的 10 个类别分数。
        in_features = self.convnext.classifier[-1].in_features
        self.convnext.classifier[-1] = nn.Linear(in_features, num_classes)

    def forward(self, images):
        return self.convnext(images)
