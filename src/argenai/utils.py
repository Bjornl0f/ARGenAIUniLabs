import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision.utils import save_image, make_grid


CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def weights_init(m: nn.Module) -> None:
    classname = m.__class__.__name__
    if "Conv" in classname:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif "BatchNorm" in classname:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


def save_sample_grid(images: torch.Tensor, path: str | Path, nrow: int = 10) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    images = (images.clamp(-1, 1) + 1) / 2
    save_image(images, path, nrow=nrow)


def make_image_grid(images: torch.Tensor, nrow: int = 10) -> torch.Tensor:
    images = (images.clamp(-1, 1) + 1) / 2
    return make_grid(images, nrow=nrow)
