import torch
import torch.nn as nn

NUM_LETTERS = 26


class ConditionalGenerator(nn.Module):
    """Generates a 28x28 image of a chosen letter.

    Every letter has its own learned embedding vector (embedding_dim numbers). The generator gets
    random noise (latent_dim numbers) joined with the embedding of the letter it should draw:
    the embedding says WHICH letter, the noise says HOW it is written (slant, thickness, style).
    With latent_dim: 0 there is no noise, so the generator can draw only one image per letter.

    The layers after the input are the same as in the basic GAN:
    (noise + embedding) -> 7x7 -> 14x14 -> 28x28 image in [-1, 1]
    """

    def __init__(self, model_config):
        super().__init__()
        latent_dim = model_config["latent_dim"]
        embedding_dim = model_config["embedding_dim"]
        channels = model_config["channels"]

        self.embedding = nn.Embedding(NUM_LETTERS, embedding_dim)

        layers = [
            nn.Linear(latent_dim + embedding_dim, channels * 2 * 7 * 7),
            nn.BatchNorm1d(channels * 2 * 7 * 7),
            nn.ReLU(),
            nn.Unflatten(1, (channels * 2, 7, 7)),
        ]

        if model_config["extra_generator_layer"]:
            layers.append(nn.ConvTranspose2d(channels * 2, channels * 2, kernel_size=5, stride=1, padding=2))
            layers.append(nn.BatchNorm2d(channels * 2))
            layers.append(nn.ReLU())

        layers.append(nn.ConvTranspose2d(channels * 2, channels, kernel_size=4, stride=2, padding=1))
        layers.append(nn.BatchNorm2d(channels))
        layers.append(nn.ReLU())

        layers.append(nn.ConvTranspose2d(channels, 1, kernel_size=4, stride=2, padding=1))
        layers.append(nn.Tanh())

        self.layers = nn.Sequential(*layers)

    def forward(self, noise, labels):
        letter_embeddings = self.embedding(labels)
        generator_input = torch.cat([noise, letter_embeddings], dim=1)
        return self.layers(generator_input)


class ConditionalDiscriminator(nn.Module):
    """Says whether a 28x28 image is a real image of the given letter.

    The letter is turned into a learned 28x28 "label map" and added to the image as a second channel,
    so the discriminator can reject images that look like letters but not like THIS letter.

    The layers after the input are the same as in the basic GAN:
    (image + label map) -> 14x14 -> 7x7 -> one logit (real vs. fake)
    """

    def __init__(self, model_config):
        super().__init__()
        channels = model_config["channels"]

        self.label_map = nn.Embedding(NUM_LETTERS, 28 * 28)

        layers = [
            nn.Conv2d(2, channels, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),

            nn.Conv2d(channels, channels * 2, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(channels * 2),
            nn.LeakyReLU(0.2),
        ]

        if model_config["extra_discriminator_layer"]:
            layers.append(nn.Conv2d(channels * 2, channels * 2, kernel_size=5, stride=1, padding=2))
            layers.append(nn.BatchNorm2d(channels * 2))
            layers.append(nn.LeakyReLU(0.2))

        layers.append(nn.Flatten())
        layers.append(nn.Linear(channels * 2 * 7 * 7, 1))

        self.layers = nn.Sequential(*layers)

    def forward(self, images, labels):
        label_maps = self.label_map(labels).view(-1, 1, 28, 28)
        discriminator_input = torch.cat([images, label_maps], dim=1)
        return self.layers(discriminator_input)


def build_conditional_gan(model_config):
    """Build a conditional generator and discriminator: the letter to draw is an extra input."""
    generator = ConditionalGenerator(model_config)
    discriminator = ConditionalDiscriminator(model_config)
    return generator, discriminator
