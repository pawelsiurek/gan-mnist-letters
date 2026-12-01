import torch.nn as nn


def build_classifier(model_config):
    """Build a small CNN that classifies 28x28 EMNIST letters into 26 classes.

    Two convolutional blocks (28x28 -> 14x14 -> 7x7), then two fully connected layers.
    """
    channels = model_config["channels"]
    hidden_size = model_config["hidden_size"]
    dropout = model_config["dropout"]

    classifier = nn.Sequential(
        nn.Conv2d(1, channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(channels),
        nn.ReLU(),
        nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(channels),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(channels, channels * 2, kernel_size=3, padding=1),
        nn.BatchNorm2d(channels * 2),
        nn.ReLU(),
        nn.Conv2d(channels * 2, channels * 2, kernel_size=3, padding=1),
        nn.BatchNorm2d(channels * 2),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Flatten(),
        nn.Dropout(dropout),
        nn.Linear(channels * 2 * 7 * 7, hidden_size),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_size, 26),
    )

    return classifier
