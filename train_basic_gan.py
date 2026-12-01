"""Train a basic (unconditional) GAN on EMNIST Letters.

Usage:
    python train_basic_gan.py --config configs/train_basic_gan.yaml
    python train_basic_gan.py --config configs/train_basic_gan.yaml --output_dir /content/drive/MyDrive/gan-mnist-letters/basic_gan
"""

import argparse
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from data.emnist import EMNISTLetters, denormalize
from models.basic_gan import build_basic_gan


def parse_args():
    parser = argparse.ArgumentParser(description="Train a basic GAN on EMNIST Letters")
    parser.add_argument("--config", required=True, help="path to the YAML config")
    parser.add_argument("--output_dir", default=None, help="overrides output.dir from the config")
    return parser.parse_args()


def load_config(path):
    with open(path) as file:
        config = yaml.safe_load(file)
    return config


def save_loss_plot(history, path):
    plt.figure(figsize=(8, 4))
    plt.plot(history["generator_loss"], label="generator")
    plt.plot(history["discriminator_loss"], label="discriminator")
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
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    dataset = EMNISTLetters(root=data_config["root"], train=True)
    dataloader = DataLoader(
        dataset,
        batch_size=data_config["batch_size"],
        shuffle=True,
        num_workers=data_config["num_workers"],
        drop_last=True,
    )
    print("Training images:", len(dataset))

    generator, discriminator = build_basic_gan(model_config)
    generator = generator.to(device)
    discriminator = discriminator.to(device)

    betas = (train_config["beta1"], train_config["beta2"])
    generator_optimizer = torch.optim.Adam(generator.parameters(), lr=train_config["lr_generator"], betas=betas)
    discriminator_optimizer = torch.optim.Adam(discriminator.parameters(), lr=train_config["lr_discriminator"], betas=betas)

    loss_fn = nn.BCEWithLogitsLoss()

    latent_dim = model_config["latent_dim"]
    fixed_noise = torch.randn(output_config["num_samples"], latent_dim, device=device)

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
        generator.train()
        discriminator.train()

        generator_loss_sum = 0.0
        discriminator_loss_sum = 0.0
        num_batches = 0

        for real_images, _ in dataloader:
            real_images = real_images.to(device)
            batch_size = real_images.size(0)

            real_targets = torch.ones(batch_size, 1, device=device)
            fake_targets = torch.zeros(batch_size, 1, device=device)

            # Discriminator step: real images should get 1, generated images should get 0.
            noise = torch.randn(batch_size, latent_dim, device=device)
            fake_images = generator(noise)

            real_output = discriminator(real_images)
            fake_output = discriminator(fake_images.detach())
            discriminator_loss = loss_fn(real_output, real_targets) + loss_fn(fake_output, fake_targets)

            discriminator_optimizer.zero_grad()
            discriminator_loss.backward()
            discriminator_optimizer.step()

            # Generator step: generated images should fool the discriminator into predicting 1.
            fake_output = discriminator(fake_images)
            generator_loss = loss_fn(fake_output, real_targets)

            generator_optimizer.zero_grad()
            generator_loss.backward()
            generator_optimizer.step()

            generator_loss_sum += generator_loss.item()
            discriminator_loss_sum += discriminator_loss.item()
            num_batches += 1

        generator_loss_mean = generator_loss_sum / num_batches
        discriminator_loss_mean = discriminator_loss_sum / num_batches
        history["generator_loss"].append(generator_loss_mean)
        history["discriminator_loss"].append(discriminator_loss_mean)

        current_epoch = epoch + 1
        print(f"Epoch {current_epoch}/{train_config['epochs']}  "
              f"generator loss: {generator_loss_mean:.4f}  discriminator loss: {discriminator_loss_mean:.4f}")

        if current_epoch % output_config["sample_every"] == 0:
            generator.eval()
            with torch.no_grad():
                samples = generator(fixed_noise)
            sample_path = os.path.join(samples_dir, f"epoch_{current_epoch:03d}.png")
            save_image(denormalize(samples), sample_path, nrow=8)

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
