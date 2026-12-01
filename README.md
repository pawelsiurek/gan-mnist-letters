# GAN for Letters

Deep Learning course project: a GAN that generates handwritten letters, trained on **EMNIST Letters** (PyTorch).

## Setup (local)

Requires Python 3.11.

```
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

- If PowerShell blocks the activation script, run **Set-ExecutionPolicy -Scope CurrentUser RemoteSigned** once
- In VS Code select **.venv** as the Python interpreter and notebook kernel
- The first run downloads EMNIST (about 0.5 GB) to **data/raw**

## Adding or experimenting with models

When researching or trying out new models, **please keep the current file structure**. Every model consists of exactly these parts:

1. **models/name.py** - builds the model, with a single function **build_name()** (e.g. **models/basic_gan.py** with **build_basic_gan()**)
2. **configs/train_name.yaml** - all training settings: data, model size, epochs, learning rates, checkpoints, outputs
3. **train_name.py** - reads the YAML config, builds the model and contains the training loop
4. **notebooks/NN_train_name.ipynb** - runs the training script (locally or on Colab) and shows the results

Rules:
- **No hard-coded hyperparameters** in the training script, everything goes to the YAML config
- **Training is always started from the notebook** (or from the command line), the notebook only calls the training script and shows results, it does not contain the training logic
- **Keep the code simple and readable**, so that everyone in the team can explain it
- **One config file per experiment** (e.g. **configs/train_basic_gan_v1.yaml**, **configs/train_basic_gan_v2a.yaml**): to try new parameters, copy the config of the last experiment to a new file and change it there. **Never edit a config that was already trained**, so we always know exactly which parameters gave which results. New experiments are added to the list in **Results**

## Running notebooks on Google Colab from VS Code

Training notebooks can run on a Colab GPU directly from VS Code (Google Colab extension):

1. Open a notebook, e.g. **notebooks/02_train_basic_gan.ipynb**
2. Click **Select Kernel** (top right) → **Colab** → **New Colab Server**
3. Sign in with your Google account and choose a runtime type: **GPU (T4)** for training
4. Run the notebook from the top

If Colab says that no GPU is available, either try again later or select the local **.venv** kernel and run the same notebook on your CPU.

**Important:** the notebook file is opened locally, but the code runs on a Colab machine, which **cannot see your local files**. That is why the **Setup** cell of every notebook clones this repository from GitHub (and pulls the latest changes) on the Colab machine. Only code that has been **pushed to GitHub** is used on Colab. Training results are saved to Google Drive, so they survive a Colab disconnect.

## Working with Colab: use a dev branch

Because Colab gets the code from GitHub, every change has to be pushed before it can run on Colab. To avoid pushing untested code to **main**, work on a **dev** branch:

1. Create the branch and push it:
    ```
    git checkout -b dev
    git push -u origin dev
    ```
2. In the **Setup** cell of the notebook set **BRANCH = "dev"**, so Colab downloads the code from the dev branch
3. Push your changes to dev and run the notebook on Colab (re-running the Setup cell pulls the latest code)
4. When everything works, set **BRANCH = "main"** again, push, and merge dev into main:
    ```
    git checkout main
    git merge dev
    git push
    ```

## Results

### Classifier

A small CNN (**configs/train_classifier.yaml**, 8 epochs, about 2.6 minutes per epoch on CPU) reaches **94.9% test accuracy** on EMNIST Letters, close to the about 95% ceiling of this dataset. The weakest letters are **i** (74%), **l** (77%), **g** (83%) and **q** (89%), because EMNIST merges upper- and lowercase letters (I and l, g and q look almost the same).

The classifier is used to evaluate the GANs on 10,000 generated letters in **notebooks/04_evaluate_basic_gan.ipynb** (several experiments can be compared at once):
- **Confident:** percentage of generated letters the classifier recognizes with confidence above 90% (real EMNIST letters: 85.8%, so this is the best a perfect generator can get)
- **Most / least frequent:** how often the most and the least frequent letter was generated (a perfectly balanced generator gives about 385 per letter)

### Basic GAN experiments

- **v1 (baseline)** - **configs/train_basic_gan_v1.yaml**
    - change: none
    - epochs: 30
    - confident: **49.7%**, mean confidence: 0.81
    - most / least frequent: p 904 / m 37
- **v2a (deeper generator)** - **configs/train_basic_gan_v2a.yaml**
    - change: **extra_generator_layer: true** (one more stride-1 layer at 7x7, generator 0.78M → 1.19M parameters)
    - epochs: 30
    - confident: **46.3%**, mean confidence: 0.80
    - most / least frequent: y 713 / m 76
- **v2b (deeper generator and discriminator)** - **configs/train_basic_gan_v2b.yaml**
    - change: v2a + **extra_discriminator_layer: true** (the same kind of layer in the discriminator, discriminator 0.14M → 0.55M parameters)
    - epochs: 30
    - confident: **55.5%**, mean confidence: 0.84
    - most / least frequent: r 580 / d 199, **no letter is generated less than half as often as it should be**

### Basic GAN v1 (grade 3.0, baseline)

Trained for 30 epochs on CPU (about 4 minutes per epoch) with **configs/train_basic_gan_v1.yaml**.

**With the current model and parameters the discriminator wins:**
- the discriminator loss goes down and stays low (0.24 after epoch 1, 0.15 after epoch 30), so it separates real and generated letters easily
- the generator loss keeps going up (2.9 after epoch 1, 4.6 after epoch 30), so the generator gets a weaker and weaker learning signal
- **training plateaus at around epoch 10**, after that the generated letters do not improve much
- only **half of the generated letters (49.7%)** are recognized by the classifier with confidence above 90%, the rest are distorted or look like a mix of two letters
- there is **partial mode collapse**: all 26 letters are generated, but very unevenly, simple shapes like **p**, **r**, **c**, **x** are generated much too often and complex ones like **m**, **s**, **z**, **t** almost never

**Predicted letters of 10,000 generated images** (red line: perfectly balanced generator):

![Basic GAN v1 class histogram](docs/images/basic_gan_v1_01122026/class_histogram.png)

**Generated letters** (8x8 grid, the same 64 random noise vectors after every epoch, so the grids can be compared):

**Epoch 1**

![Basic GAN samples after epoch 1](docs/images/basic_gan_v1_01122026/epoch_001.png)

**Epoch 10**

![Basic GAN samples after epoch 10](docs/images/basic_gan_v1_01122026/epoch_010.png)

**Epoch 30 (last)**

![Basic GAN samples after epoch 30](docs/images/basic_gan_v1_01122026/epoch_030.png)

Grids from all epochs: **docs/images/basic_gan_v1_01122026/**

**Loss curves:**

![Basic GAN loss curves](docs/images/basic_gan_v1_01122026/loss.png)

### Basic GAN v2a (deeper generator)

Trained for 30 epochs on a Colab T4 GPU (about 22 seconds per epoch) with **configs/train_basic_gan_v2a.yaml**. The only change compared to v1 is one extra layer in the generator.

**The deeper generator makes the letters more varied, but not more readable:**
- **the training is balanced**: the discriminator loss slowly goes up (0.40 after epoch 1, 0.65 after epoch 30) and the generator loss goes down (3.0 → 2.3), so the discriminator no longer dominates like in v1
- **readability stays about the same**: 46.3% of the generated letters are recognized with confidence above 90% (v1: 49.7%)
- **much less mode collapse**: only **m**, **s** and **z** are generated less than half as often as they should be (v1: d, i, m, s, t, w, z), and the most frequent letter appears 713 times instead of 904
- the same holds for the readable letters only: in v1 the classifier was confident about only 1 **s**, 2 **i** and 7 **m**, in v2a all letters are present among the confident ones (the rarest are **i**, **l** and **m**, which are also the hardest letters for the classifier)
- the rising discriminator loss suggests that now the **discriminator is becoming too weak** to push the generator towards cleaner letters

**Predicted letters of 10,000 generated images** (red line: perfectly balanced generator):

![Basic GAN v2a class histogram](docs/images/basic_gan_v2a_01122026/class_histogram.png)

**Epoch 30 (last)** (the noise vectors are different from v1, so the grids cannot be compared image by image):

![Basic GAN v2a samples after epoch 30](docs/images/basic_gan_v2a_01122026/epoch_030.png)

Grids from all epochs: **docs/images/basic_gan_v2a_01122026/**

**Loss curves:**

![Basic GAN v2a loss curves](docs/images/basic_gan_v2a_01122026/loss.png)

### Basic GAN v2b (deeper generator and discriminator)

Trained for 30 epochs on a Colab T4 GPU (about 42 seconds per epoch) with **configs/train_basic_gan_v2b.yaml**. The only change compared to v2a is one extra layer in the discriminator, so both networks are deeper than in v1.

**v2b is the best basic GAN so far, both in readability and in diversity:**
- **readability:** 55.5% of the generated letters are recognized with confidence above 90% (v1: 49.7%, v2a: 46.3%, real EMNIST letters: 85.8%)
- **diversity:** the most frequent letter appears 580 times and the least frequent one 199 times (v1: 904 / 37), and no letter is generated less than half as often as it should be
- letters that v1 almost never generated are now among the clearest ones: the most confident examples are mostly **w** and **z**
- the stronger discriminator is a better teacher: it no longer lets blobs through, so the generator has to learn real shapes for every letter
- **the losses look like v1** (discriminator 0.29 → 0.15, generator 5.5 → 4.8, with occasional spikes such as discriminator 2.7 / generator 15.7 in a single batch), even though the letters are much better, which shows that GAN losses do not measure the quality of the images

**Predicted letters of 10,000 generated images, v1 vs. v2a vs. v2b** (light bars: all letters, dark bars: letters recognized with confidence above 90%):

![Basic GAN v1, v2a and v2b class histograms](docs/images/basic_gan_v2b_01122026/class_histogram_v1_v2a_v2b.png)

**Most confident (top two rows) and least confident (bottom two rows) letters:**

![Basic GAN v2b most and least confident letters](docs/images/basic_gan_v2b_01122026/most_least_confident.png)

**Epoch 30 (last):**

![Basic GAN v2b samples after epoch 30](docs/images/basic_gan_v2b_01122026/epoch_030.png)

Grids from all epochs: **docs/images/basic_gan_v2b_01122026/**

**Loss curves:**

![Basic GAN v2b loss curves](docs/images/basic_gan_v2b_01122026/loss.png)

**Next steps:** v2c = v2b + one-sided label smoothing (real label 0.9), to keep the discriminator from becoming overconfident, as its loss keeps going down like in v1.
