import torch
import torch.nn as nn


class Encoder(nn.Module):
    """Turns one example image of a letter into an embedding (embedding_dim numbers).

    It replaces the table of learned embeddings from the conditional GAN. The table has a row only for
    letters from the training data, the encoder can also describe a letter it has never seen.

    28x28 image -> 14x14 -> 7x7 -> embedding
    The last BatchNorm keeps every number of the embedding in a similar range as the random noise,
    so embeddings of different sizes can be compared fairly.
    """

    def __init__(self, model_config):
        super().__init__()
        channels = model_config["channels"]
        embedding_dim = model_config["embedding_dim"]

        self.layers = nn.Sequential(
            nn.Conv2d(1, channels, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),

            nn.Conv2d(channels, channels * 2, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(channels * 2),
            nn.LeakyReLU(0.2),

            nn.Flatten(),
            nn.Linear(channels * 2 * 7 * 7, embedding_dim),
            nn.BatchNorm1d(embedding_dim, affine=False),
        )

    def forward(self, examples):
        return self.layers(examples)


class OneShotGenerator(nn.Module):
    """Generates a 28x28 image of the letter shown in an example image.

    The encoder turns the example into an embedding (embedding_dim numbers). The generator gets
    random noise (latent_dim numbers) joined with this embedding:
    the embedding says WHICH letter, the noise says HOW it is written (slant, thickness, style).

    The layers after the input are the same as in the conditional GAN:
    (noise + embedding) -> 7x7 -> 14x14 -> 28x28 image in [-1, 1]
    """

    def __init__(self, model_config):
        super().__init__()
        latent_dim = model_config["latent_dim"]
        embedding_dim = model_config["embedding_dim"]
        channels = model_config["channels"]

        self.encoder = Encoder(model_config)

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

    def forward(self, noise, examples):
        embeddings = self.encoder(examples)
        generator_input = torch.cat([noise, embeddings], dim=1)
        return self.layers(generator_input)


class OneShotDiscriminator(nn.Module):
    """Says whether a 28x28 image is a real image of the letter shown in the example.

    The example is added to the image as a second channel (instead of the label map from the conditional
    GAN), so the discriminator can reject images that look like letters but not like THIS letter.

    The layers after the input are the same as in the conditional GAN:
    (image + example) -> 14x14 -> 7x7 -> one logit (real vs. fake)
    """

    def __init__(self, model_config):
        super().__init__()
        channels = model_config["channels"]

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

    def forward(self, images, examples):
        discriminator_input = torch.cat([images, examples], dim=1)
        return self.layers(discriminator_input)


def build_one_shot_gan(model_config):
    """Build a one-shot generator (with its encoder) and discriminator: the letter to draw is given as one image."""
    generator = OneShotGenerator(model_config)
    discriminator = OneShotDiscriminator(model_config)
    return generator, discriminator
