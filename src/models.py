import torch
import torch.nn as nn
import torchvision.models as models

def get_model(model_name: str, num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """
    Factory function to initialize CNN (ResNet50) or Vision Transformer (ViT-B/16).
    Modifies classification heads to match target dataset num_classes.
    """
    if model_name.lower() == 'resnet50':
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        # Adapt final fully connected layer
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        
    elif model_name.lower() == 'vit':
        weights = models.ViT_B_16_Weights.DEFAULT if pretrained else None
        model = models.vit_b_16(weights=weights)
        # Adapt final Vision Transformer head
        in_features = model.heads.head.in_features
        model.heads.head = nn.Linear(in_features, num_classes)
        
    else:
        raise ValueError(f"Model architecture '{model_name}' is not supported. Choose 'resnet50' or 'vit'.")
        
    return model
