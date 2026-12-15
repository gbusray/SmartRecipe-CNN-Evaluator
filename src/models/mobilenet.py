import torch.nn as nn
from torchvision import models

def get_mobilenet_v3(num_classes=101, pretrained=True, freeze_backbone=False):
    """
    Initializes MobileNetV3-Large with optional ImageNet weights and dynamic backbone freezing.
    Architectural rationale: Chosen for high inference speed and mobile compatibility;
    decoupling weight loading and freezing supports transfer learning, fine-tuning,
    and lightweight inference initialization.
    """
    weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_large(weights=weights)

    # Toggle gradients for the feature extractor before replacing the head
    for param in model.parameters():
        param.requires_grad = not freeze_backbone

    # Reconfigure the final classification layer in MobileNetV3's classifier block
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)

    return model