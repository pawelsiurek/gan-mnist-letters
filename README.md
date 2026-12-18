# GAN for Letters

A PyTorch project for generating handwritten letters from the EMNIST Letters dataset. It moves from generating a random letter to choosing a letter, and finally to generating a letter from a single example.

## Setup

Requires Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Select `.venv` as the notebook kernel. EMNIST is downloaded to `data/raw` on the first run. Training uses CUDA or Apple Silicon MPS when available, otherwise CPU. Results and checkpoints are stored in `outputs/`.

The notebooks are organized by stage in `notebooks/basic_gan/`, `notebooks/conditional_gan/`, and `notebooks/one_shot_gan/`. Model definitions are in `models/`, training settings in `configs/`, and training loops in the root-level `train_*.py` files.

## Evaluation

A small CNN trained separately on all 26 EMNIST letters classifies the generated images. It reaches 94.9% accuracy on the real test set. It is used for evaluation, not GAN training; its predictions are an imperfect measure of image quality.

For the basic GAN, we report the percentage of generated images that the classifier recognizes with over 90% confidence. For the conditional and one-shot GANs, accuracy means the percentage classified as the requested or example letter. The one-shot evaluation uses 100 examples per letter and four generated images per example.

## 1. Basic GAN

The generator turns random noise into an image; the discriminator learns to distinguish generated images from real letters. This model cannot choose which letter to draw.

We trained three designs for 30 epochs and classified 10,000 generated images per experiment:

| Experiment | Change | Classifier confidence > 90% | Most / least frequent prediction |
|---|---|---:|---|
| v1 | Baseline | 49.7% | p: 904 / m: 37 |
| v2a | Extra generator layer | 46.3% | y: 713 / m: 76 |
| v2b | Extra generator and discriminator layers | 55.5% | r: 580 / d: 199 |

For comparison, 85.8% of real test images were classified with over 90% confidence. The baseline produced some letters much more often than others. Adding a layer to both networks improved the classifier confidence and made the predicted letter distribution more even. GAN losses alone did not reflect this improvement: v1 and v2b had similar-looking losses despite their different results.

![Basic GAN experiment comparison](docs/images/basic_gan_v2b_01122026/class_histogram_v1_v2a_v2b.png)

Generated samples after 30 epochs:

![Basic GAN v1 samples](docs/images/basic_gan_v1_01122026/epoch_030.png)
![Basic GAN v2a samples](docs/images/basic_gan_v2a_01122026/epoch_030.png)
![Basic GAN v2b samples](docs/images/basic_gan_v2b_01122026/epoch_030.png)

More plots: [v1 histogram](docs/images/basic_gan_v1_01122026/class_histogram.png), [v1 epoch 1](docs/images/basic_gan_v1_01122026/epoch_001.png), [v1 epoch 10](docs/images/basic_gan_v1_01122026/epoch_010.png), [v1 loss](docs/images/basic_gan_v1_01122026/loss.png), [v2a histogram](docs/images/basic_gan_v2a_01122026/class_histogram.png), [v2a loss](docs/images/basic_gan_v2a_01122026/loss.png), [v2b most and least confident samples](docs/images/basic_gan_v2b_01122026/most_least_confident.png), [v2b loss](docs/images/basic_gan_v2b_01122026/loss.png).

Training and evaluation: notebooks `02_train_basic_gan.ipynb` and `04_evaluate_basic_gan.ipynb`. Notebook `03_train_classifier.ipynb` trains the classifier.

## 2. Conditional GAN

The conditional GAN takes a letter label as well as random noise. Each letter has a learned embedding, which is combined with the noise in the generator. The discriminator also receives the label, so it can check whether an image matches the requested letter. The networks build on the basic GAN v2b design.

Each experiment generated 400 images per letter. We also tested skeletonization: thinning each training image to a one-pixel skeleton and thickening it to a fixed stroke width.

| Embedding size | Original images | Skeletonized images |
|---|---:|---:|
| 2 | 72.4% | 47.9% |
| 10 | 93.3% | 77.3% |
| 50 | 94.2% | 73.7% |
| Real test images | 94.9% | 88.3% |

Size 2 confused some letters completely; sizes 10 and 50 performed similarly. Skeletonization reduced accuracy in these runs, including relative to the classifier's accuracy on real skeletonized letters. Each configuration was trained once, so the small difference between sizes 10 and 50 is not conclusive.

Training, evaluation, and generation: notebooks `05_train_conditional_gan.ipynb`, `06_evaluate_conditional_gan.ipynb`, and `07_generate_letters.ipynb`.

## 3. One-shot GAN

The one-shot model takes an example image instead of a letter label. A CNN encoder turns the example into an embedding, which the generator combines with random noise. The discriminator sees the example alongside the other image and learns from real matching pairs, generated pairs, and real mismatched pairs.

The letters **k, r, and s** are excluded from GAN training and used to test generation from an unseen letter, without fine-tuning. The evaluation classifier has seen all 26 letters.

### Training design

Two data preparation techniques were tested. **Similar examples** select the closest-looking image from 32 candidates of the same letter; this helps when the dataset contains different shapes under one label, such as uppercase and lowercase. **Turning** rotates or mirrors training pairs together. An additional pixel loss was also tested and removed from the final code.

The following are short tests with embedding size 50, six epochs, and one run per design:

| Design | Seen accuracy | Held-out accuracy | k / r / s |
|---|---:|---:|---|
| Random example | 47.9% | 7.0% | 5% / 15% / 1% |
| Random example + turning | 41.2% | 9.8% | 6% / 6% / 17% |
| Similar example | 66.6% | 29.2% | 33% / 38% / 17% |
| Similar example + pixel loss | 63.7% | 22.0% | 25% / 37% / 4% |
| Similar example + turning + pixel loss | 67.6% | 50.4% | 46% / 63% / 42% |
| Similar example + turning | 66.1% | 56.2% | 52% / 52% / 64% |

The final experiments use similar examples and turning, without pixel loss. In the design tests, 44% of pairs were turned; the final code turns half on average.

![One-shot design comparison on held-out letters](docs/images/one_shot_gan_design_16122026/held_out_letters.png)

### Embedding size

Using the selected design, each embedding size was trained for 30 epochs with two seeds:

| Embedding size | Seen letters, seeds 1 / 2 | Held-out letters, seeds 1 / 2 | Held-out average |
|---|---|---|---:|
| 2 | 29.1% / 26.9% | 0.1% / 3.6% | 1.8% |
| 5 | 66.8% / 66.8% | 27.4% / 16.2% | 21.8% |
| 10 | 74.3% / 72.2% | 46.6% / 42.8% | 44.7% |
| 50 | 73.6% / 72.9% | 55.9% / 59.3% | 57.6% |
| 200 | 73.6% / 74.5% | 66.9% / 59.9% | 63.4% |
| Real test images | 94.5% | 98.2% | 98.2% |

Accuracy on seen letters levelled off around size 10, while accuracy on held-out letters continued to rise. Size 200 had the highest average held-out accuracy, but the gap from size 50 varied between seeds. Size 50 also produced more varied images from the same example: average pixel difference was about 0.087, compared with 0.053 for size 200.

![Accuracy by embedding size](docs/images/one_shot_gan_16122026/embedding_size_accuracy.png)

One unseen `k` example and generated images for each size (green: classified as `k`; red: another letter):

![Generated k examples](docs/images/one_shot_gan_16122026/one_example.png)

![Copying and variety](docs/images/one_shot_gan_16122026/copying_and_variety.png)

More plots: [generated alphabet](docs/images/one_shot_gan_16122026/alphabet.png), [accuracy by held-out letter](docs/images/one_shot_gan_16122026/held_out_letters_accuracy.png), [encoder embeddings](docs/images/one_shot_gan_16122026/embeddings_pca.png).

These results cover only two seeds and three held-out letters. The same held-out letters were used to select the design, so their final scores may be optimistic. The pixel-difference measure describes image differences, not whether the generated letters are correct.

Training, evaluation, and generation: notebooks `08_train_one_shot_gan.ipynb`, `09_evaluate_one_shot_gan.ipynb`, and `10_generate_from_one_example.ipynb`.
