# Pretrained Models using Pytorch already pretrained models

# All pretrained Models in one file: alexnet, resnet18, resnet34, preact_resnet18, preact_resnet34, efficientnet_b0, convnext_atto, convnext_tiny
# For Lenet and MLP there are no pretrained weights
# Idea:
# 1. Load weights from pytorch
# 2. Freeze the weights (for Frozen Head Warmup)
# 3. Replace output layer with our 21 classes (a newly added layers weights are unfrozen)
# 4. Return model

import timm # pytorch library from huggingface, has hundrets of offical cv model weights
import torch.nn as nn
from torchvision import models

from src.models.common import NUM_CLASSES, quick_check

def alexnet_pretrained(num_classes=NUM_CLASSES, pretrained=True):
    weights = models.AlexNet_Weights.DEFAULT if pretrained else None
    model = models.alexnet(weights=weights)

    # 1. Freeze pretrained layers first
    model.requires_grad_(False)

    # 2. Replace the final layer (new nn.Linear starts with requires_grad=True)
    # Here it uses Squence with Dropout and such, so we need to surgically only remove in this Squequence Layer the Output
    in_features = model.classifier[6].in_features
    model.classifier[6] = nn.Linear(in_features, num_classes)
    return model

def resnet18_pretrained(num_classes=NUM_CLASSES, pretrained=True):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)

    # 1. Freeze pretrained layers first
    model.requires_grad_(False)

    # 2. Replace the final layer (new nn.Linear starts with requires_grad=True)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model

def resnet34_pretrained(num_classes=NUM_CLASSES, pretrained=True):
    weights = models.ResNet34_Weights.DEFAULT if pretrained else None
    model = models.resnet34(weights=weights)

    # 1. Freeze pretrained layers first
    model.requires_grad_(False)

    # 2. Replace the final layer (new nn.Linear starts with requires_grad=True)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model

def efficientnet_b0_pretrained(num_classes=NUM_CLASSES, pretrained=True):
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)

    # 1. Freeze pretrained layers first
    model.requires_grad_(False)

    # 2. Replace the final layer (new nn.Linear starts with requires_grad=True)
    # Here it uses Squence with Dropout and such, so we need to surgically only remove in this Squequence Layer the Output
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model

def convnext_tiny_pretrained(num_classes=NUM_CLASSES, pretrained=True):
    weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
    model = models.convnext_tiny(weights=weights)

    # 1. Freeze pretrained layers first
    model.requires_grad_(False)

    # 2. Replace the final layer (new nn.Linear starts with requires_grad=True)
    # Here it uses Squence with Dropout and such, so we need to surgically only remove in this Squequence Layer the Output
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(in_features, num_classes)
    return model


def preact_resnet18_pretrained(num_classes=NUM_CLASSES, pretrained=True):
    model = timm.create_model(
        "resnetv2_18.ra4_e3600_r224_in1k",
        pretrained=pretrained,
        num_classes=num_classes,   # replaces the output automatically
    )

    # Freeze everything, then turn gradients back on for the new head only
    model.requires_grad_(False)
    model.get_classifier().requires_grad_(True)
    return model

def preact_resnet34_pretrained(num_classes=NUM_CLASSES, pretrained=True):
    model = timm.create_model(
        "resnetv2_34.ra4_e3600_r224_in1k",
        pretrained=pretrained,
        num_classes=num_classes,   # replaces the output automatically
    )

    # Freeze everything, then turn gradients back on for the new head only
    model.requires_grad_(False)
    model.get_classifier().requires_grad_(True)
    return model

def convnext_atto_pretrained(num_classes=NUM_CLASSES, pretrained=True):
    model = timm.create_model(
        "convnext_atto.d2_in1k",
        pretrained=pretrained,
        num_classes=num_classes,   # replaces the output automatically
    )

    # Freeze everything, then turn gradients back on for the new head only
    model.requires_grad_(False)
    model.get_classifier().requires_grad_(True)
    return model




PRETRAINED_MODELS = {
    "pre_alexnet": alexnet_pretrained,
    "pre_resnet18": resnet18_pretrained,
    "pre_resnet34": resnet34_pretrained,
    "pre_preact_resnet18": preact_resnet18_pretrained, # norm: simple
    "pre_preact_resnet34": preact_resnet34_pretrained, # norm: simple
    "pre_efficientnet_b0": efficientnet_b0_pretrained,
    "pre_convnext_atto": convnext_atto_pretrained,     # norm: imagenet
    "pre_convnext_tiny": convnext_tiny_pretrained,
}


if __name__ == "__main__":
    from timm.data import resolve_model_data_config

    for name, builder in PRETRAINED_MODELS.items():
        print(f"--- {name} ---")
        m = builder(pretrained=False)    # fast shape check without downloading weights
        quick_check(m)
        
        # check amount of weights that are trainable (output counts only weights of the newly added layer)
        trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
        trainable_names = [k for k, p in m.named_parameters() if p.requires_grad]
        print(f"trainable params: {trainable:,} | layers: {trainable_names}")
        
        # check the timm models normalization type
        if hasattr(m, "pretrained_cfg"):
            cfg = resolve_model_data_config(m)
            print(f"timm norm -> mean={cfg['mean']}, std={cfg['std']}")