import torch.nn as nn
from torchvision import models

def get_efficientnet(num_classes, pretrained=True):
    """
    Returns an EfficientNet-B0 model modified for the number of classes.
    
    Args:
        num_classes (int): Number of output classes.
        pretrained (bool): Whether to use ImageNet pretrained weights.
        
    Returns:
        model (nn.Module): The modified EfficientNet model.
    """
    # Load EfficientNet-B0
    if pretrained:
        weights = models.EfficientNet_B0_Weights.DEFAULT
        model = models.efficientnet_b0(weights=weights)
    else:
        model = models.efficientnet_b0(weights=None)

    # Modify the classifier (EfficientNet's final layer is usually 'classifier')
    # The classifier is a Sequential, the last Linear layer is at index 1
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, num_classes)
    
    return model
