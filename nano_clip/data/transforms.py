"""Image augmentation pipelines for NanoClip training and validation.

Uses ImageNet normalization statistics which are appropriate for CC12M since
the images come from the same web-crawled distribution.
"""

import torchvision.transforms as T


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_train_transforms(img_size: int = 224) -> T.Compose:
    """Augmentation pipeline for training samples."""
    return T.Compose(
        [
            T.RandomResizedCrop(img_size, scale=(0.5, 1.0), ratio=(0.75, 1.333)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
            T.RandomGrayscale(p=0.1),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_val_transforms(img_size: int = 224) -> T.Compose:
    """Deterministic pipeline for validation / evaluation."""
    return T.Compose(
        [
            T.CenterCrop(img_size),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
