"""Train a CNN classifier on EMNIST Letters.

The classifier is used to evaluate the GANs: it tells which letter a generated image shows
and how confident it is.

Usage:
    python train_classifier.py --config configs/train_classifier.yaml
"""

import argparse
import os
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.emnist import EMNISTLetters
from models.classifier import build_classifier


def parse_args():
    parser = argparse.ArgumentParser(description="Train a CNN classifier on EMNIST Letters")
    parser.add_argument("--config", required=True, help="path to the YAML config")
    parser.add_argument("--output_dir", default=None, help="overrides output.dir from the config")
    return parser.parse_args()


def get_device():
    """Use an NVIDIA GPU (e.g. Colab) or an Apple Silicon GPU (MacBook) if there is one, otherwise the CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_config(path):
    with open(path) as file:
        config = yaml.safe_load(file)
    return config


def evaluate(classifier, dataloader, device):
    classifier.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = classifier(images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return correct / total


def save_history_plot(history, path):
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_loss"])
    plt.xlabel("epoch")
    plt.ylabel("train loss")

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["train_accuracy"], label="train")
    plt.plot(epochs, history["test_accuracy"], label="test")
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def main():
    args = parse_args()
    config = load_config(args.config)

    data_config = config["data"]
    model_config = config["model"]
    train_config = config["train"]
    output_config = config["output"]

    output_dir = output_config["dir"]
    if args.output_dir is not None:
        output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    shutil.copy(args.config, os.path.join(output_dir, "config.yaml"))

    torch.manual_seed(config["seed"])
    device = get_device()
    print("Device:", device)

    emnist_file = os.path.join(data_config["root"], "EMNIST", "raw", "emnist-letters-train-images-idx3-ubyte")
    if os.path.exists(emnist_file):
        print("EMNIST Letters found in", data_config["root"])
    else:
        print("EMNIST Letters not found in", data_config["root"])
        print("Downloading (about 0.5 GB) and extracting, this can take a few minutes...")

    train_dataset = EMNISTLetters(root=data_config["root"], train=True)
    test_dataset = EMNISTLetters(root=data_config["root"], train=False)
    print("Training images:", len(train_dataset))
    print("Test images:", len(test_dataset))

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=data_config["batch_size"],
        shuffle=True,
        num_workers=data_config["num_workers"],
    )
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=data_config["batch_size"],
        shuffle=False,
        num_workers=data_config["num_workers"],
    )

    classifier = build_classifier(model_config)
    classifier = classifier.to(device)

    optimizer = torch.optim.Adam(classifier.parameters(), lr=train_config["lr"])
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=train_config["lr_step_epochs"],
        gamma=train_config["lr_step_factor"],
    )
    loss_fn = nn.CrossEntropyLoss()

    history = {"train_loss": [], "train_accuracy": [], "test_accuracy": []}

    for epoch in range(train_config["epochs"]):
        current_epoch = epoch + 1
        classifier.train()

        loss_sum = 0.0
        correct = 0
        total = 0

        # The progress bar refreshes every 10 seconds, so the notebook output does not get flooded.
        progress_bar = tqdm(
            train_dataloader,
            desc=f"Epoch {current_epoch}/{train_config['epochs']}",
            file=sys.stdout,
            mininterval=10,
        )

        for images, labels in progress_bar:
            images = images.to(device)
            labels = labels.to(device)

            outputs = classifier(images)
            loss = loss_fn(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
            loss_sum += loss.item() * labels.size(0)

            progress_bar.set_postfix(loss=f"{loss.item():.3f}", refresh=False)

        scheduler.step()

        train_loss = loss_sum / total
        train_accuracy = correct / total
        test_accuracy = evaluate(classifier, test_dataloader, device)

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["test_accuracy"].append(test_accuracy)

        print(f"Epoch {current_epoch}/{train_config['epochs']}  train loss: {train_loss:.4f}  "
              f"train accuracy: {train_accuracy:.4f}  test accuracy: {test_accuracy:.4f}")

    torch.save(classifier.state_dict(), os.path.join(output_dir, "classifier.pt"))
    save_history_plot(history, os.path.join(output_dir, "history.png"))
    print(f"Training finished. Final test accuracy: {history['test_accuracy'][-1]:.4f}")
    print("Results saved in", output_dir)


if __name__ == "__main__":
    main()
