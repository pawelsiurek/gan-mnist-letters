# GAN for Letters

Deep Learning course project: a GAN that generates handwritten letters, trained on **EMNIST Letters** (PyTorch).

## Setup (local)

Requires Python 3.11 or newer.

Windows:

```
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

- If PowerShell blocks the activation script, run **Set-ExecutionPolicy -Scope CurrentUser RemoteSigned** once
- On a MacBook with an Apple Silicon chip (M1 or newer) training automatically uses the GPU (**mps**)
- In VS Code select **.venv** as the Python interpreter and notebook kernel
- The first run downloads EMNIST (about 0.5 GB) to **data/raw**

## Adding or experimenting with models

When researching or trying out new models, **please keep the current file structure**. Every model consists of exactly these parts:

1. **models/name.py** - builds the model, with a single function **build_name()** (e.g. **models/basic_gan.py** with **build_basic_gan()**)
2. **configs/train_name.yaml** - all training settings: data, model size, epochs, learning rates, checkpoints, outputs
3. **train_name.py** - reads the YAML config, builds the model and contains the training loop
4. **notebooks/name/NN_train_name.ipynb** - runs the training script (locally or on Colab) and shows the results

Notebooks are grouped by stage of the project:
- **notebooks/basic_gan/** - data exploration (01), basic GAN (02), classifier (03), basic GAN evaluation (04)
- **notebooks/conditional_gan/** - conditional GAN training (05), evaluation (06) and generating a chosen letter or text (07)
- **notebooks/one_shot_gan/** - one-shot GAN training for all embedding sizes (08), comparison of the sizes (09) and generating a new letter from one example (10)

Rules:
- **No hard-coded hyperparameters** in the training script, everything goes to the YAML config
- **Training is always started from the notebook** (or from the command line), the notebook only calls the training script and shows results, it does not contain the training logic
- **Keep the code simple and readable**, so that everyone in the team can explain it
- **One config file per experiment** (e.g. **configs/train_basic_gan_v1.yaml**, **configs/train_basic_gan_v2a.yaml**): to try new parameters, copy the config of the last experiment to a new file and change it there. **Never edit a config that was already trained**, so we always know exactly which parameters gave which results. New experiments are added to the list in **Results**

## Running notebooks on Google Colab from VS Code

Training notebooks can run on a Colab GPU directly from VS Code (Google Colab extension):

1. Open a notebook, e.g. **notebooks/basic_gan/02_train_basic_gan.ipynb**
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

The classifier is used to evaluate the GANs on 10,000 generated letters in **notebooks/basic_gan/04_evaluate_basic_gan.ipynb** (several experiments can be compared at once):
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

### Conditional GAN (grade 4.0)

The user chooses a letter and the generator draws it (**notebooks/conditional_gan/07_generate_letters.ipynb**, also a whole text, e.g. "hello world").

**How it works** (**models/conditional_gan.py**, **train_conditional_gan.py**):
- every letter has a **learned embedding**, a vector of **embedding_dim** numbers that is trained together with the GAN
- the generator gets the random noise joined with the embedding of the letter: the embedding says **which** letter, the noise says **how** it is written (with **latent_dim: 0** there is no noise and the generator can draw only one image per letter)
- the discriminator gets the letter as a learned 28x28 label map next to the image, so it rejects letters that look real but are not the requested letter
- the rest of both networks is the same as in the best basic GAN (**v2b**)

**Evaluation** (**notebooks/conditional_gan/06_evaluate_conditional_gan.ipynb**): every experiment generates 400 images of every letter and the classifier checks whether it sees the requested letter (**accuracy**). Skeletonized letters are compared with real skeletonized letters, because the classifier was trained on original letters. The notebook also plots the learned embeddings (PCA to 2D for more than 2 numbers).

**Experiments** - embedding size and skeletonizing (every letter thinned to a 1-pixel skeleton and thickened again to the same stroke width, **stroke_radius: 1** gives about 3 pixels):

| Experiment | Config | Embedding size | Skeletonized | Accuracy | Real letters |
|---|---|---|---|---|---|
| emb2 | **configs/train_conditional_gan_emb2.yaml** | 2 | no | 72.4% | 94.9% |
| emb10 | **configs/train_conditional_gan_emb10.yaml** | 10 | no | 93.3% | 94.9% |
| emb50 | **configs/train_conditional_gan_emb50.yaml** | 50 | no | **94.2%** | 94.9% |
| emb2_skeleton | **configs/train_conditional_gan_emb2_skeleton.yaml** | 2 | yes | 47.9% | 88.3% |
| emb10_skeleton | **configs/train_conditional_gan_emb10_skeleton.yaml** | 10 | yes | 77.3% | 88.3% |
| emb50_skeleton | **configs/train_conditional_gan_emb50_skeleton.yaml** | 50 | yes | 73.7% | 88.3% |

- **2 numbers per letter are not enough:** some letters are always drawn as a different one (400 of 400 **a** look like **q**, 400 of 400 **d** like **j**)
- **10 and 50 numbers are almost equal** and close to real letters, each size was trained only once, so the difference of 0.9 points is not reliable
- **skeletonizing does not help:** the accuracy is lower for every size, also compared with real skeletonized letters, and in emb50_skeleton some letters (**b**, **t**, **s**) fail completely

### One-shot GAN (grade 5.0)

The GAN draws a letter that **was not in its training data**, from **one example image** given at generation time (**notebooks/one_shot_gan/10_generate_from_one_example.ipynb**).

**How it works** (**models/one_shot_gan.py**, **train_one_shot_gan.py**):
- the conditional GAN has a table with one embedding per letter, so a new letter has no embedding. Here an **encoder** (a small CNN) replaces the table and turns the example image into an embedding of **embedding_dim** numbers
- the generator gets the random noise joined with the embedding, like in the conditional GAN. The encoder is trained together with the generator
- the discriminator gets the example as a second image channel. It learns that three kinds of pairs are different: a real image with an example of the same letter (real), a generated image with its example (fake) and a real image with an example of another letter (fake)
- **k**, **r** and **s** are **held out**: removed from the training data, used only for testing. There is no fine-tuning on the new letter
- the classifier knows all 26 letters, but it is used only for measuring

**Choosing the design** (embedding size 50, only 6 epochs, one run each, 100 test examples x 4 images per letter):

| Variant | Config | Seen letters | Held-out letters | k / r / s |
|---|---|---|---|---|
| plain: two random images of a letter | **configs/train_one_shot_gan_design_plain.yaml** | 47.9% | 7.0% | 5 / 15 / 1% |
| + turned letters | **configs/train_one_shot_gan_design_turned.yaml** | 41.2% | 9.8% | 6 / 6 / 17% |
| + similar example | **configs/train_one_shot_gan_design_similar.yaml** | 66.6% | 29.2% | 33 / 38 / 17% |
| + similar example + pixel loss | removed from the code | 63.7% | 22.0% | 25 / 37 / 4% |
| + similar example + turned letters + pixel loss | removed from the code | 67.6% | 50.4% | 46 / 63 / 42% |
| **+ similar example + turned letters (chosen)** | **configs/train_one_shot_gan_design_similar_turned.yaml** | 66.1% | **56.2%** | 52 / 52 / 64% |

- **plain fails on new letters:** the encoder only recognizes the known letters, so it turns **s** into **g** and **k** into **x** or **h**
- **similar example:** EMNIST mixes upper- and lowercase, so two random images of one letter can have different shapes (G and g). Now the example is the most similar one of 32 random images of the same letter
- **turned letters:** half of the training pairs are rotated or mirrored. A turned letter is a new shape, so the encoder learns to describe shapes instead of memorizing 23 letters. It helps a lot, but only together with similar examples
- **pixel loss** (average difference between the generated image and the target, weight 10) did not help, so it was removed to keep the code simple
- **limitation:** the design was chosen by looking at **k**, **r** and **s**, so the final result on these letters can be slightly too optimistic
- in these tests 44% of the pairs were turned, the final code turns exactly half of them on average

**Held-out letters after 6 epochs** (rows: k, r, s, first column: the example; from left to right: plain, similar, similar + turned):

![One-shot GAN design variants](docs/images/one_shot_gan_design_16122026/held_out_letters.png)

**Experiments** - embedding sizes 2, 5, 10, 50 and 200, everything else is the same. Every size is trained with two seeds (**configs/train_one_shot_gan_embN_seed1.yaml** and **..._seed2.yaml**), because one GAN training can be lucky or unlucky. Results from **notebooks/one_shot_gan/09_evaluate_one_shot_gan.ipynb**:

| Embedding size | Seen letters (seed 1 / 2) | Held-out letters (seed 1 / 2) | Held-out, average |
|---|---|---|---|
| 2 | 29.1% / 26.9% | 0.1% / 3.6% | 1.8% |
| 5 | 66.8% / 66.8% | 27.4% / 16.2% | 21.8% |
| 10 | 74.3% / 72.2% | 46.6% / 42.8% | 44.7% |
| 50 | 73.6% / 72.9% | 55.9% / 59.3% | 57.6% |
| 200 | 73.6% / 74.5% | 66.9% / 59.9% | **63.4%** |
| real letters | 94.5% | 98.2% | 98.2% |

**Accuracy for different embedding sizes** (small points: every seed separately):

![Accuracy for different embedding sizes](docs/images/one_shot_gan_16122026/embedding_size_accuracy.png)

**One example of the unseen letter k and 12 images generated from it by every embedding size** (green frame: the classifier sees **k**, red: a different letter). This is only one example, the accuracy above is measured on 100 examples of every letter:

![One example with every embedding size](docs/images/one_shot_gan_16122026/one_example.png)

**The alphabet from every embedding size** (orange: held-out letters):

![Alphabet from every embedding size](docs/images/one_shot_gan_16122026/alphabet.png)

**Every held-out letter separately:**

![Accuracy of every held-out letter](docs/images/one_shot_gan_16122026/held_out_letters_accuracy.png)

**Copying and variety:**

![Copying and variety](docs/images/one_shot_gan_16122026/copying_and_variety.png)

**Embeddings from the encoder:**

![Embeddings from the encoder](docs/images/one_shot_gan_16122026/embeddings_pca.png)

**Conclusions:**
- **A new letter needs a bigger embedding than a known one.** Accuracy on seen letters stops growing at size 10 (about 73%), but on held-out letters it keeps growing: 2% → 22% → 45% → 58% → 63% for sizes 2, 5, 10, 50, 200. A few numbers are enough to tell 23 known letters apart, but describing a new shape takes more
- **Size 2 fails:** the discriminator wins from the beginning (its loss is close to 0) and new letters are replaced by known ones, e.g. **k** by **x**
- **Up to size 50 the differences are reliable, between 50 and 200 they are not:** for sizes up to 50 the gaps between sizes are bigger than between two seeds. For 50 and 200 the closest seeds are almost equal (59.3% and 59.9%), so more seeds would be needed to say that 200 is really better
- **The GAN does not copy the example:** the generated images differ from the example by 0.12-0.13 for sizes 10-200 (two random real images of the same letter: 0.19)
- **Size 200 gives less variety:** images generated from one example differ by 0.053, for sizes 10 and 50 by 0.087. A possible reason is that a big embedding already describes the style of the example, so the generator uses the noise less
- **Size 50 is the best compromise:** accuracy close to size 200, but more varied images. Size 200 is the best if only the accuracy matters
- **s** is the easiest new letter (83% for size 200), **k** (51%) and **r** (56%) are harder. The most common mistakes are similar shapes: **k** → **x** or **h**, **r** → **p** or **t**
- **The price of the encoder:** on seen letters the one-shot GAN (about 73%) is worse than the conditional GAN (about 93%). Its task is harder: it has to read the letter from one, sometimes unclear, image instead of getting its number

**Limitations:**
- only two seeds per size and only three held-out letters
- the design was chosen by looking at the same letters **k**, **r** and **s**, so their results can be slightly too optimistic
- new letters are still far from real ones (63% vs. 98%)
