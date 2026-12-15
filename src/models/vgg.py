import torch.nn as nn
from torchvision import models

def get_vgg16(num_classes=101, pretrained=True, freeze_backbone=False):
    """
    Initializes VGG-16 with optional ImageNet weights and dynamic backbone freezing.
    Architectural rationale: Classic heavy architecture for baseline depth comparison;
    decoupling weight loading and freezing supports transfer learning, fine-tuning,
    and inference with local checkpoints.
    """
    weights = models.VGG16_Weights.DEFAULT if pretrained else None
    model = models.vgg16(weights=weights)

    # Toggle gradients for the feature extractor before replacing the head
    for param in model.parameters():
        param.requires_grad = not freeze_backbone

    # Reconfigure VGG-16's final classification layer at index 6
    in_features = model.classifier[6].in_features
    model.classifier[6] = nn.Linear(in_features, num_classes)

    return model