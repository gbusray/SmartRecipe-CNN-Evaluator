import torch.nn as nn
from torchvision import models

def get_densenet121(num_classes=101, pretrained=True, freeze_backbone=False):
    """
    Initializes DenseNet-121 with optional ImageNet weights and dynamic backbone freezing.
    Architectural rationale: Highly efficient feature reuse through dense blocks;
    decoupling weight loading and freezing supports transfer learning, fine-tuning,
    and inference with local checkpoints.
    """
    weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
    model = models.densenet121(weights=weights)

    # Toggle gradients for the feature extractor before replacing the head
    for param in model.parameters():
        param.requires_grad = not freeze_backbone

    # Reconfigure DenseNet's single-layer classifier for our specific dataset
    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, num_classes)

    return model