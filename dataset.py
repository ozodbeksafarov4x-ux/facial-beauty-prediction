"""
dataset.py — loads and preprocesses the SCUT-FBP5500 dataset.

Expected format (train.txt / test.txt):
  CM148.jpg 3.516667
  AF1048.jpg 3.15
  ...

Each line: filename score (space separated)
"""

import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


TRAIN_TRANSFORMS = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

VAL_TRANSFORMS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


class FaceDataset(Dataset):
    """
    Loads face images and attractiveness scores from a .txt file.
    Scores are on a 1-5 scale, normalised to [0, 1] for training.
    """

    def __init__(self, image_dir, labels_txt, transform=None):
        self.image_dir = image_dir
        self.transform = transform
        self.paths = []
        self.scores = []

        with open(labels_txt, "r") as f:
            lines = f.read().strip().splitlines()

        missing = 0
        for line in lines:
            parts = line.strip().split()
            if len(parts) != 2:
                continue
            filename, score = parts[0], float(parts[1])
            full_path = self._find_image(filename)
            if full_path is None:
                missing += 1
                continue
            self.paths.append(full_path)
            # Normalise 1-5 → 0-1
            self.scores.append((score - 1.0) / 4.0)

        if missing:
            print(f"[dataset] Warning: {missing} image(s) not found — skipped.")
        print(f"[dataset] Loaded {len(self.paths)} samples from {labels_txt}")

    def _find_image(self, filename):
        """Search all sub-folders of image_dir for the filename."""
        for root, _, files in os.walk(self.image_dir):
            if filename in files:
                return os.path.join(root, filename)
        return None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.scores[idx]


def get_dataloaders(image_dir, train_txt, test_txt,
                    batch_size=32, num_workers=0):
    """
    Returns (train_loader, val_loader) using the provided split files.

    Args:
        image_dir  : path to SCUT-FBP5500_v2/Images/
        train_txt  : path to train.txt
        test_txt   : path to test.txt
        batch_size : images per batch
        num_workers: set to 0 on Windows
    """
    train_ds = FaceDataset(image_dir, train_txt, transform=TRAIN_TRANSFORMS)
    val_ds   = FaceDataset(image_dir, test_txt,  transform=VAL_TRANSFORMS)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=False
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=False
    )

    print(f"[dataset] Train: {len(train_ds)} | Val: {len(val_ds)}")
    return train_loader, val_loader
