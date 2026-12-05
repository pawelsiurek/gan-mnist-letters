"""Train a conditional GAN on EMNIST Letters: the letter to draw is given to the generator as a learned embedding.

Usage:
    python train_conditional_gan.py --config configs/train_conditional_gan_emb10.yaml
    python train_conditional_gan.py --config configs/train_conditional_gan_emb10.yaml --output_dir /content/drive/MyDrive/gan-mnist-letters/conditional_gan_emb10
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
from torchvision.utils import save_image
from tqdm import tqdm

from data.emnist import EMNISTLetters, denormalize
from models.conditional_gan import NUM_LETTERS, build_conditional_gan


def parse_args():
    parser = argparse.ArgumentParser(description="Train a conditional GAN on EMNIST Letters")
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


def save_loss_plot(history, path):
    epochs = range(1, len(history["generator_loss"]) + 1)

    plt.figure(figsize=(8, 4))
    plt.plot(epochs, history["generator_loss"], label="generator")
    plt.plot(epochs, history["discriminator_loss"], label="discriminator")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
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
    samples_dir = os.path.join(output_dir, "samples")
    os.makedirs(samples_dir, exist_ok=True)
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

    dataset = EMNISTLetters(
        root=data_config["root"],
        train=True,
        skeletonize=data_config["skeletonize"],
        stroke_radius=data_config["stroke_radius"],
    )
    dataloader = DataLoader(
        dataset,
        batch_size=data_config["batch_size"],
        shuffle=True,
        num_workers=data_config["num_workers"],
        drop_last=True,
    )
    print("Training images:", len(dataset))

    generator, discriminator = build_conditional_gan(model_config)
    generator = generator.to(device)
    discriminator = discriminator.to(device)

    betas = (train_config["beta1"], train_config["beta2"])
    generator_optimizer = torch.optim.Adam(generator.parameters(), lr=train_config["lr_generator"], betas=betas)
    discriminator_optimizer = torch.optim.Adam(discriminator.parameters(), lr=train_config["lr_discriminator"], betas=betas)

    loss_fn = nn.BCEWithLogitsLoss()

    latent_dim = model_config["latent_dim"]
    # Sample grid: one row per letter (a..z), samples_per_letter images in every row.
    samples_per_letter = output_config["samples_per_letter"]
    fixed_labels = torch.arange(NUM_LETTERS, device=device).repeat_interleave(samples_per_letter)
    fixed_noise = torch.randn(NUM_LETTERS * samples_per_letter, latent_dim, device=device)

    start_epoch = 0
    history = {"generator_loss": [], "discriminator_loss": []}

    checkpoint_path = os.path.join(output_dir, "checkpoint.pt")
    if train_config["resume"] and os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        generator.load_state_dict(checkpoint["generator"])
        discriminator.load_state_dict(checkpoint["discriminator"])
        generator_optimizer.load_state_dict(checkpoint["generator_optimizer"])
        discriminator_optimizer.load_state_dict(checkpoint["discriminator_optimizer"])
        fixed_noise = checkpoint["fixed_noise"].to(device)
        history = checkpoint["history"]
        start_epoch = checkpoint["epoch"]
        print("Resumed from epoch", start_epoch)

    for epoch in range(start_epoch, train_config["epochs"]):
        current_epoch = epoch + 1
        generator.train()
        discriminator.train()

        generator_loss_sum = 0.0
        discriminator_loss_sum = 0.0
        num_batches = 0

        # The progress bar refreshes every 10 seconds, so the notebook output does not get flooded.
        progress_bar = tqdm(
            dataloader,
            desc=f"Epoch {current_epoch}/{train_config['epochs']}",
            file=sys.stdout,
            mininterval=10,
        )

        for real_images, real_labels in progress_bar:
            real_images = real_images.to(device)
            real_labels = real_labels.to(device)
            batch_size = real_images.size(0)

            real_targets = torch.full((batch_size, 1), train_config["real_label"], device=device)
            fake_targets = torch.zeros(batch_size, 1, device=device)
            generator_targets = torch.ones(batch_size, 1, device=device)

            # Discriminator step: real images of their letter should get real_label (1, or e.g. 0.9 with
            # label smoothing), generated images should get 0.
            # The generator draws random letters, so every letter is trained about equally often.
            noise = torch.randn(batch_size, latent_dim, device=device)
            fake_labels = torch.randint(0, NUM_LETTERS, (batch_size,), device=device)
            fake_images = generator(noise, fake_labels)

            real_output = discriminator(real_images, real_labels)
            fake_output = discriminator(fake_images.detach(), fake_labels)
            discriminator_loss = loss_fn(real_output, real_targets) + loss_fn(fake_output, fake_targets)

            discriminator_optimizer.zero_grad()
            discriminator_loss.backward()
            discriminator_optimizer.step()

            # Generator step: generated images should fool the discriminator into predicting 1
            # for the letter they were supposed to show.
            fake_output = discriminator(fake_images, fake_labels)
            generator_loss = loss_fn(fake_output, generator_targets)

            generator_optimizer.zero_grad()
            generator_loss.backward()
            generator_optimizer.step()

            generator_loss_value = generator_loss.item()
            discriminator_loss_value = discriminator_loss.item()

            generator_loss_sum += generator_loss_value
            discriminator_loss_sum += discriminator_loss_value
            num_batches += 1

            progress_bar.set_postfix(
                generator_loss=f"{generator_loss_value:.3f}",
                discriminator_loss=f"{discriminator_loss_value:.3f}",
                refresh=False,
            )

        generator_loss_mean = generator_loss_sum / num_batches
        discriminator_loss_mean = discriminator_loss_sum / num_batches
        history["generator_loss"].append(generator_loss_mean)
        history["discriminator_loss"].append(discriminator_loss_mean)

        print(f"Epoch {current_epoch}/{train_config['epochs']}  "
              f"generator loss: {generator_loss_mean:.4f}  discriminator loss: {discriminator_loss_mean:.4f}")

        if current_epoch % output_config["sample_every"] == 0:
            generator.eval()
            with torch.no_grad():
                samples = generator(fixed_noise, fixed_labels)
            sample_path = os.path.join(samples_dir, f"epoch_{current_epoch:03d}.png")
            save_image(denormalize(samples), sample_path, nrow=samples_per_letter)

        is_last_epoch = current_epoch == train_config["epochs"]
        if current_epoch % train_config["checkpoint_every"] == 0 or is_last_epoch:
            checkpoint = {
                "epoch": current_epoch,
                "generator": generator.state_dict(),
                "discriminator": discriminator.state_dict(),
                "generator_optimizer": generator_optimizer.state_dict(),
                "discriminator_optimizer": discriminator_optimizer.state_dict(),
                "fixed_noise": fixed_noise,
                "history": history,
            }
            torch.save(checkpoint, checkpoint_path)
            print("Saved checkpoint:", checkpoint_path)

    torch.save(generator.state_dict(), os.path.join(output_dir, "generator.pt"))
    save_loss_plot(history, os.path.join(output_dir, "loss.png"))
    print("Training finished. Results saved in", output_dir)


if __name__ == "__main__":
    main()
