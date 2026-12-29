"""Compatibility functions for existing imports. New code can use load_vision()."""

from torch import nn
from torchvision import models


def resnet50(num_classes=10, pretrained=False):
    if not pretrained:
        return models.resnet50(weights=None, num_classes=num_classes)
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    if num_classes != model.fc.out_features:
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


class ResNet50FeatureExtractor(nn.Module):
    """Expose the original spatial activations or flattened avgpool features."""

    def __init__(self, original_model, layer_name="avgpool"):
        super().__init__()
        if layer_name not in ("layer1", "layer2", "layer3", "layer4", "avgpool"):
            raise ValueError(f"Unknown layer name: {layer_name}")
        self.layer_name = layer_name
        modules = []
        for name, child in original_model.named_children():
            modules.append(child)
            if name == layer_name:
                break
        else:
            raise ValueError(f"Model has no layer named {layer_name}")
        if layer_name == "avgpool":
            modules.append(nn.Flatten())
        self.features = nn.Sequential(*modules)

    def forward(self, x):
        return self.features(x)
