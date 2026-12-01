import torch.nn as nn


def build_basic_gan(model_config):
    """Build a basic DCGAN-style generator and discriminator for 28x28 images.

    Generator:     noise (latent_dim) -> 7x7 -> 14x14 -> 28x28 image in [-1, 1]
    Discriminator: 28x28 image -> 14x14 -> 7x7 -> one logit (real vs. fake)

    With extra_generator_layer the generator gets one more layer at 7x7 that keeps the size
    (stride 1), so it has more capacity to shape the letters before upsampling.
    """
    latent_dim = model_config["latent_dim"]
    channels = model_config["channels"]
    extra_generator_layer = model_config["extra_generator_layer"]

    generator_layers = [
        nn.Linear(latent_dim, channels * 2 * 7 * 7),
        nn.BatchNorm1d(channels * 2 * 7 * 7),
        nn.ReLU(),
        nn.Unflatten(1, (channels * 2, 7, 7)),
    ]

    if extra_generator_layer:
        generator_layers.append(nn.ConvTranspose2d(channels * 2, channels * 2, kernel_size=5, stride=1, padding=2))
        generator_layers.append(nn.BatchNorm2d(channels * 2))
        generator_layers.append(nn.ReLU())

    generator_layers.append(nn.ConvTranspose2d(channels * 2, channels, kernel_size=4, stride=2, padding=1))
    generator_layers.append(nn.BatchNorm2d(channels))
    generator_layers.append(nn.ReLU())

    generator_layers.append(nn.ConvTranspose2d(channels, 1, kernel_size=4, stride=2, padding=1))
    generator_layers.append(nn.Tanh())

    generator = nn.Sequential(*generator_layers)

    discriminator = nn.Sequential(
        nn.Conv2d(1, channels, kernel_size=4, stride=2, padding=1),
        nn.LeakyReLU(0.2),

        nn.Conv2d(channels, channels * 2, kernel_size=4, stride=2, padding=1),
        nn.BatchNorm2d(channels * 2),
        nn.LeakyReLU(0.2),

        nn.Flatten(),
        nn.Linear(channels * 2 * 7 * 7, 1),
    )

    return generator, discriminator
