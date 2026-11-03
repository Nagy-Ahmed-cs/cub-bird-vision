"""ConvNeXt from timm, with a new classification head."""

import timm


def build_convnext(model_name, num_classes, drop_path, pretrained=True):
    """`pretrained` loads the ImageNet weights for every layer except the new
    `num_classes` head, which starts random."""
    return timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=num_classes,
        drop_path_rate=drop_path,
    )
