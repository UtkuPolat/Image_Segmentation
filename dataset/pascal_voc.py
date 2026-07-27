from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from PIL import Image
from torchvision import transforms

class PascalVOCSegmentation(Dataset):

    def __init__(
        self,
        root,
        image_set="train",
        image_size=256,
    ):

        self.root = Path(root)
        self.image_dir = self.root / "JPEGImages"
        self.mask_dir = self.root / "SegmentationClass"

        split_file = (
            self.root
            / "ImageSets"
            / "Segmentation"
            / f"{image_set}.txt"
        )

        with open(split_file) as f:
            self.ids = [line.strip() for line in f]

        self.image_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])

        self.mask_transform = transforms.Resize(
            (image_size, image_size),
            interpolation=Image.NEAREST,
        )

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):

        image_id = self.ids[idx]
        image = Image.open(
            self.image_dir / f"{image_id}.jpg"
        ).convert("RGB")

        mask = Image.open(
            self.mask_dir / f"{image_id}.png"
        )

        image = self.image_transform(image)
        mask = self.mask_transform(mask)
        mask = torch.as_tensor(
            np.array(mask),
            dtype=torch.long
        )

        return image, mask
