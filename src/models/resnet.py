import torch.nn as nn
from torchvision import models

def get_resnet50_model(num_classes=101, pretrained=True, freeze_backbone=False):
    """
    Initializes ResNet-50 with optional ImageNet weights and dynamic backbone freezing.
    Architectural rationale: Decoupling the freezing logic allows this same
    function to be used for initial transfer learning (frozen), deep fine-tuning
    (unfrozen), and inference with pretrained=False before loading local weights.
    """
    weights = models.ResNet50_Weights.DEFAULT if pretrained else None
    model = models.resnet50(weights=weights)

    # Toggle gradients for the feature extractor before replacing the head
    for param in model.parameters():
        param.requires_grad = not freeze_backbone

    # Reconfigure the final classification head for our specific dataset
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    return model

if __name__ == "__main__":
    # Initialize the model and verify the output dimension
    model = get_resnet50_model(pretrained=False)
    print(f"ResNet-50 architecture successfully built! Output classes: {model.fc.out_features}")