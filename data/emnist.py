"""EMNIST Letters dataset.

Labels are letter indices 0..25 ('a'..'z'). EMNIST puts upper- and lowercase
versions of a letter into the same class.
Images have shape (1, 28, 28) and values in [-1, 1].
"""

import string

import torch
from torch.utils.data import Dataset
from torchvision.datasets import EMNIST

LETTERS = string.ascii_lowercase


def index_to_letter(index):
    return LETTERS[index]


def denormalize(images):
    """Map images from [-1, 1] back to [0, 1] for plotting."""
    images = torch.clamp(images, -1, 1)
    images = (images + 1) / 2
    return images


class EMNISTLetters(Dataset):
    """EMNIST Letters (train: 124,800 images, test: 20,800 images)."""

    def __init__(self, root="data/raw", train=True, download=True):
        raw = EMNIST(root=root, split="letters", train=train, download=download)

        # EMNIST stores images transposed, so we swap height and width to make letters upright.
        self.images = raw.data.transpose(1, 2)

        # EMNIST letter labels go from 1 to 26, we shift them to 0..25.
        self.labels = raw.targets - 1

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.images[idx].float()
        image = image / 255.0
        image = image * 2 - 1
        image = image.unsqueeze(0)

        label = self.labels[idx].item()
        return image, label
