import torch.nn as nn
from torchvision import models

def get_model(num_classes, pretrained=True):
    """
    Returns a ResNet18 model with the final layer modified for the number of classes.
    
    Args:
        num_classes (int): Number of output classes.
        pretrained (bool): Whether to use ImageNet pretrained weights.
        
    Returns:
        model (nn.Module): The modified ResNet18 model.
    """
    # Load ResNet18
    # Note: 'pretrained' parameter is deprecated in newer torchvision versions in favor of 'weights'
    # We'll use the newer API if possible, but stick to a compatible way
    try:
        from torchvision.models import ResNet18_Weights
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
    except ImportError:
        model = models.resnet18(pretrained=pretrained)

    # Modify the final fully connected layer
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    
    return model
