"""Strong capture-condition augmentation for zero-shot robustness."""
from __future__ import annotations

import io
import random

import torch
import torchvision.transforms as T
from PIL import Image

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


class RandomJPEG:
    """Re-encode the PIL image as JPEG at a random quality to inject."""
    def __init__(self, p: float = 0.5, q_min: int = 30, q_max: int = 90):
        self.p, self.q_min, self.q_max = p, q_min, q_max

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        q = random.randint(self.q_min, self.q_max)
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=q)
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class RandomDownscale:
    """Downscale then upscale back to lose high-frequency detail, mimicking."""
    def __init__(self, p: float = 0.4, min_scale: float = 0.4, max_scale: float = 0.9):
        self.p, self.min_scale, self.max_scale = p, min_scale, max_scale

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        w, h = img.size
        s = random.uniform(self.min_scale, self.max_scale)
        small = img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BILINEAR)
        return small.resize((w, h), Image.BILINEAR)


class AddGaussianNoise:
    """Add zero-mean gaussian noise on the normalised tensor (sensor noise)."""
    def __init__(self, p: float = 0.3, std: float = 0.03):
        self.p, self.std = p, std

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return x
        return x + torch.randn_like(x) * self.std


def get_robust_train_transform(image_size: int = 224) -> T.Compose:
    """Strong capture-condition augmentation (zero-shot oriented)."""
    return T.Compose([
        T.Resize((image_size + 16, image_size + 16)),
        T.RandomCrop(image_size),
        T.RandomHorizontalFlip(),
        RandomJPEG(p=0.5, q_min=30, q_max=90),
        RandomDownscale(p=0.4, min_scale=0.4, max_scale=0.9),
        T.RandomApply([T.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.3),
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
        T.RandomGrayscale(p=0.05),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        AddGaussianNoise(p=0.3, std=0.03),
    ])


def get_val_transform(image_size: int = 224) -> T.Compose:
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
