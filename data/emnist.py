"""EMNIST Letters dataset.

Labels are letter indices 0..25 ('a'..'z'). EMNIST puts upper- and lowercase
versions of a letter into the same class.
Images have shape (1, 28, 28) and values in [-1, 1].

With skeletonize=True every letter is thinned to a 1-pixel skeleton and then thickened again
to the same stroke width, so all letters have the same line thickness (only the shape is left).
"""

import string

import numpy as np
import torch
from skimage.morphology import disk, dilation, skeletonize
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


def skeletonize_images(images, stroke_radius):
    """Thin every letter to a 1-pixel skeleton, then thicken it to a stroke of the same width.

    images: uint8 tensor (N, 28, 28) with values 0..255
    stroke_radius: 0 keeps the 1-pixel skeleton, 1 gives strokes about 3 pixels wide, 2 about 5 pixels
    """
    stroke = disk(stroke_radius)
    result = np.zeros(images.shape, dtype=np.uint8)

    for i in range(len(images)):
        letter = images[i].numpy() > 127
        skeleton = skeletonize(letter)
        if stroke_radius > 0:
            skeleton = dilation(skeleton, stroke)
        result[i] = skeleton * 255

    return torch.from_numpy(result)


class EMNISTLetters(Dataset):
    """EMNIST Letters (train: 124,800 images, test: 20,800 images)."""

    def __init__(self, root="data/raw", train=True, download=True, skeletonize=False, stroke_radius=1):
        raw = EMNIST(root=root, split="letters", train=train, download=download)

        # EMNIST stores images transposed, so we swap height and width to make letters upright.
        self.images = raw.data.transpose(1, 2)

        # EMNIST letter labels go from 1 to 26, we shift them to 0..25.
        self.labels = raw.targets - 1

        if skeletonize:
            print("Skeletonizing", len(self.images), "images (this takes a moment)...")
            self.images = skeletonize_images(self.images, stroke_radius)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.images[idx].float()
        image = image / 255.0
        image = image * 2 - 1
        image = image.unsqueeze(0)

        label = self.labels[idx].item()
        return image, label
