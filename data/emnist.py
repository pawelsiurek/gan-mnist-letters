"""EMNIST Letters dataset.

Labels are letter indices 0..25 ('a'..'z'). EMNIST puts upper- and lowercase
versions of a letter into the same class.
Images have shape (1, 28, 28) and values in [-1, 1].

With skeletonize=True every letter is thinned to a 1-pixel skeleton and then thickened again
to the same stroke width, so all letters have the same line thickness (only the shape is left).

With exclude_letters=["k", ...] these letters are removed, so a GAN never sees them during training.
LetterPairs gives training batches for the one-shot GAN: two different images of the same letter.
"""

import string

import numpy as np
import torch
import torch.nn.functional as F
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

    def __init__(self, root="data/raw", train=True, download=True, skeletonize=False, stroke_radius=1,
                 exclude_letters=()):
        raw = EMNIST(root=root, split="letters", train=train, download=download)

        # EMNIST stores images transposed, so we swap height and width to make letters upright.
        self.images = raw.data.transpose(1, 2)

        # EMNIST letter labels go from 1 to 26, we shift them to 0..25.
        self.labels = raw.targets - 1

        for letter in exclude_letters:
            keep = self.labels != LETTERS.index(letter)
            self.images = self.images[keep]
            self.labels = self.labels[keep]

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


def turn_images(images, turns):
    """Rotate and mirror every image: turns 0..3 rotate by 0/90/180/270 degrees, 4..7 also mirror it."""
    result = images.clone()
    for turn in range(1, 8):
        selected = turns == turn
        turned = torch.rot90(images[selected], turn % 4, dims=(2, 3))
        if turn >= 4:
            turned = torch.flip(turned, dims=(3,))
        result[selected] = turned
    return result


class LetterPairs:
    """Training batches for the one-shot GAN: (examples, targets, wrong_examples).

    examples:       what the generator gets, one image of a letter
    targets:        a different image of the same letter, so copying the example is not enough
    wrong_examples: an image of another letter, it does not match the target

    EMNIST mixes upper- and lowercase, so two random images of a letter can have different shapes (G and g).
    That is why similar_candidates random images of the letter are drawn and the one most similar to the target
    becomes the example (1 = a completely random example).

    With turned_letters=True half of the pairs are rotated or mirrored (all three images in the same way).
    A turned letter is a new shape, so there are up to 8 times more "letters" to learn from.

    All images are kept in the memory of the device (about 100 MB), which is faster than a DataLoader.
    """

    def __init__(self, dataset, batch_size, similar_candidates, turned_letters, device):
        self.images = dataset.images.to(device)
        self.batch_size = batch_size
        self.similar_candidates = similar_candidates
        self.turned_letters = turned_letters
        self.device = device

        # Small blurred copies of the images (7x7), used to find similar ones.
        self.small_images = F.avg_pool2d(self.images.unsqueeze(1).float() / 255.0, 4).flatten(1)

        # Letters are numbered again from 0, because some letters are held out.
        letters, letter_numbers = torch.unique(dataset.labels, return_inverse=True)
        self.num_letters = len(letters)
        self.letter_numbers = letter_numbers.to(device)

        # One row per letter: the positions of all its images (EMNIST has the same number for every letter).
        self.positions = torch.argsort(letter_numbers, stable=True).view(self.num_letters, -1).to(device)

    def __len__(self):
        return len(self.images) // self.batch_size

    def random_images(self, letter_numbers):
        """One random image of every given letter."""
        columns = torch.randint(0, self.positions.shape[1], letter_numbers.shape, device=self.device)
        return self.prepare(self.positions[letter_numbers, columns])

    def similar_images(self, positions, letter_numbers):
        """From a few random images of the same letter choose the one most similar to the image at the given position."""
        shape = (len(positions), self.similar_candidates)
        columns = torch.randint(0, self.positions.shape[1], shape, device=self.device)
        candidates = self.positions[letter_numbers.unsqueeze(1), columns]
        differences = self.small_images[candidates] - self.small_images[positions].unsqueeze(1)
        distances = (differences ** 2).sum(dim=2)
        # The target itself must not become its own example.
        distances[candidates == positions.unsqueeze(1)] = float("inf")
        best = distances.argmin(dim=1, keepdim=True)
        return self.prepare(candidates.gather(1, best).squeeze(1))

    def prepare(self, positions):
        return (self.images[positions].float() / 255.0 * 2 - 1).unsqueeze(1)

    def __iter__(self):
        order = torch.randperm(len(self.images), device=self.device)
        for batch in range(len(self)):
            positions = order[batch * self.batch_size:(batch + 1) * self.batch_size]
            letters = self.letter_numbers[positions]
            # Moving by 1..num_letters-1 always gives a different letter.
            shift = torch.randint(1, self.num_letters, letters.shape, device=self.device)
            wrong_letters = (letters + shift) % self.num_letters

            targets = self.prepare(positions)
            examples = self.similar_images(positions, letters)
            wrong_examples = self.random_images(wrong_letters)

            if self.turned_letters:
                turns = torch.randint(1, 8, letters.shape, device=self.device)
                upright = torch.rand(letters.shape, device=self.device) < 0.5
                turns[upright] = 0
                examples = turn_images(examples, turns)
                targets = turn_images(targets, turns)
                wrong_examples = turn_images(wrong_examples, turns)

            yield examples, targets, wrong_examples
