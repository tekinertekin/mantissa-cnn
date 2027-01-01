# mantissa-cnn

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.9%2B-3776AB.svg)
[![Engine](https://img.shields.io/badge/engine-mantissa-00599C.svg)](https://github.com/tekinertekin/mantissa)

**Classic CNNs, with a C engine.**

A small convolutional-network classifier (`fit` / `predict` / `score`) whose
compute runs in [mantissa](https://github.com/tekinertekin/mantissa) — a
fast, memory-lean neural-network core in C. The Python layer is thin on
purpose: convolution (im2col + GEMM), pooling, the dense head, the fused
softmax-cross-entropy loss and the SGD update all execute in C on zero-copy
float32 buffers. A pure-numpy backend with the identical call signatures
(`backend="numpy"`) serves as the correctness oracle in the test suite and
as a fallback when the engine is absent.

Deliberately minimal: NCHW float32 images, integer class labels, softmax
cross-entropy, SGD with optional momentum or Adam. No autograd graph, no data
augmentation. Scratch memory is allocated once and reused, and only what the
backward pass needs is kept: predicting with `minivgg` adds a few MiB, not
hundreds.

## The mantissa family

Part of the **mantissa** family: a low-precision engine written in C, with
small Python packages built on top. Each package sits under the one it depends
on — ⭐ marks where you are, and every other name links to its repo.

- [mantissa](https://github.com/tekinertekin/mantissa) — low-precision neural-network engine in C (the core)
  - [mantissa-perceptron](https://github.com/tekinertekin/mantissa-perceptron) — perceptron & ADALINE, the linear classics
  - [mantissa-nn](https://github.com/tekinertekin/mantissa-nn) — shared neural-net primitives (layers, engine binding)
    - ⭐ **mantissa-cnn** — convolutional networks for images *(you are here)*
      - [mantissa-auto-encoder](https://github.com/tekinertekin/mantissa-auto-encoder) — autoencoders for denoising & super-resolution
      - [mantissa-interpret](https://github.com/tekinertekin/mantissa-interpret) — CNN interpretability (occlusion, saliency, Grad-CAM)
      - [mantissa-embed](https://github.com/tekinertekin/mantissa-embed) — CNN metric learning (image embeddings for similarity & retrieval)
    - [mantissa-mlp](https://github.com/tekinertekin/mantissa-mlp) — multilayer perceptrons, fully-connected nets
    - [mantissa-rnn](https://github.com/tekinertekin/mantissa-rnn) — a simple recurrent network for sequences
      - [mantissa-gru](https://github.com/tekinertekin/mantissa-gru) — a gated recurrent unit


## Install

```sh
pip install mantissa-cnn
```

From a checkout: clone [mantissa](https://github.com/tekinertekin/mantissa),
[mantissa-nn](https://github.com/tekinertekin/mantissa-nn) and this repo, then
`pip install ./mantissa ./mantissa-nn` and `pip install -e ./mantissa-cnn`. The
engine must be `mantissa-core >= 0.3.0`.

## Quickstart

```sh
# datasets never download implicitly — fetch explicitly, once:
python -m mantissa_cnn.datasets download mnist     # or: download all
python -m mantissa_cnn.datasets list
```

```python
from mantissa_cnn import models, datasets

X_train, y_train, X_test, y_test = datasets.load("mnist")
net = models.lenet5()                    # C engine; backend="numpy" also works
print(net.summary())
net.fit(X_train, y_train, epochs=3, batch_size=32, lr=0.01, verbose=True)
print(net.score(X_test, y_test))
```

`net.fit(..., lr=0.004, optimizer="adam", ramp=True)` is more accurate in the same time,
99.1% here instead of 95 to 98: the learning rate rises at first and falls to zero at
the end.

Or compose your own:

```python
from mantissa_cnn import Sequential, Conv2D, MaxPool2D, Flatten, Dense

net = Sequential([
    Conv2D(8, 3, pad=1, act="relu"),
    MaxPool2D(2),
    Flatten(),
    Dense(10),               # identity logits — softmax lives in the loss
], seed=0)
```

## New to CNNs? The three ideas in this package

**Convolutional layer.** Instead of connecting every pixel to every neuron
(a dense layer), a convolutional layer slides a small learned filter — say
5×5 numbers — across the image and, at each position, multiplies and sums
the overlapping values into one output cell. The same filter is reused at
every position, so the layer learns *local* patterns (an edge, a corner, a
stroke) wherever they appear, with a few dozen weights instead of millions
(LeCun, Bottou, Bengio & Haffner, 1998, "Gradient-Based Learning Applied to
Document Recognition", *Proc. IEEE*; the mechanism dates to Fukushima's
neocognitron, 1980). One layer learns many filters; each produces its own
output map ("channel"):

<img src="https://raw.githubusercontent.com/tekinertekin/mantissa-cnn/main/assets/concepts/correlation.svg" width="340" alt="a 2x2 kernel sliding over a 3x3 input producing a 2x2 output">

**Padding.** Each pass of a filter shrinks the image (a 5×5 filter turns
28×28 into 24×24) and reads border pixels fewer times than central ones.
Padding fixes both: rows and columns of zeros around the input let the
filter's center reach the true edges, so the output keeps the input's size
(`pad=1` with 3×3 filters — the VGG recipe) and border information
survives deep stacks. The full input/output-size arithmetic is worked out
in Dumoulin & Visin (2016), "A guide to convolution arithmetic for deep
learning", arXiv:1603.07285:

<img src="https://raw.githubusercontent.com/tekinertekin/mantissa-cnn/main/assets/concepts/conv-pad.svg" width="340" alt="zero padding around an input before convolving">

**Max pooling.** Between convolutions, a pooling layer slides a small
window (here 2×2) and keeps only the largest value in it — the image
halves in width and height, the strongest responses survive, and the exact
pixel position of a feature stops mattering (a slightly shifted "7" is
still a "7"). Max beats average pooling for recognition in the systematic
comparison of Scherer, Müller & Behnke (2010, "Evaluation of Pooling
Operations in Convolutional Architectures for Object Recognition",
*ICANN*):

<img src="https://raw.githubusercontent.com/tekinertekin/mantissa-cnn/main/assets/concepts/pooling.svg" width="300" alt="2x2 max pooling keeping the largest value per window">

Stack these — convolve, pool, convolve, pool, then a couple of dense
layers — and you have every model in the zoo below.

<sub>Concept diagrams by Zhang, Lipton, Li & Smola, [*Dive into Deep
Learning*](https://d2l.ai), CC BY-SA 4.0, unmodified — the same source and
license as the architecture diagrams below.</sub>

## Model zoo

Honest names: these are the classic architectures at small-image scale, not
the ImageNet originals.

| model | architecture | paper |
|-------|--------------|-------|
| `lenet5` | Conv 6@5x5 → pool → Conv 16@5x5 → pool → 120 → 84 → classes; faithful C1..F6 shapes (relu instead of the paper's tanh — flagged deviation) | LeCun, Bottou, Bengio & Haffner (1998), "Gradient-Based Learning Applied to Document Recognition", *Proc. IEEE* 86(11) |
| `minivgg` | [32, 32, pool] → [64, 64, pool] → 128 → classes, all 3x3 pad-1 — VGG-style blocks at CIFAR scale, **not** VGG-16 | Simonyan & Zisserman (2015), "Very Deep Convolutional Networks for Large-Scale Image Recognition", *ICLR* |
| `alexnet_small` | 64 → pool → 192 → pool → 384 → 256 → 256 → pool → 1024 → 512 → classes, 3x3 kernels — AlexNet-style at CIFAR scale, **not** the ImageNet net | Krizhevsky, Sutskever & Hinton (2012), "ImageNet Classification with Deep Convolutional Neural Networks", *NeurIPS* |

### The originals, for reference

What the papers built (our zoo keeps the layer *pattern* and shrinks the
scale — see the honest-name notes above):

**LeNet-5** (LeCun et al., 1998) — `lenet5` keeps these exact C1..F6 shapes:

![LeNet-5 architecture](https://raw.githubusercontent.com/tekinertekin/mantissa-cnn/main/assets/arch/lenet5.svg)

**AlexNet** (Krizhevsky et al., 2012) vs LeNet — `alexnet_small` keeps the
conv-conv-conv stack and the big dense head, at 32×32:

![AlexNet architecture](https://raw.githubusercontent.com/tekinertekin/mantissa-cnn/main/assets/arch/alexnet.svg)

**VGG** (Simonyan & Zisserman, 2015) — `minivgg` keeps the same-width 3×3
conv *blocks* with pooling between, two blocks instead of five:

![VGG block architecture](https://raw.githubusercontent.com/tekinertekin/mantissa-cnn/main/assets/arch/vgg.svg)

<sub>Diagrams by Zhang, Lipton, Li & Smola, [*Dive into Deep Learning*](https://d2l.ai)
(LeNet-5 and AlexNet via Wikimedia Commons), licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) — redistributed
here with attribution, unmodified.</sub>

## Datasets

Five image-classification classics plus one from particle physics.
**Nothing downloads implicitly** — `data/` is gitignored and library code
never touches the network; missing files raise with the exact fix command.

| name | train/test | shape | classes | source |
|------|------------|-------|:-------:|--------|
| mnist | 60k / 10k | 1×28×28 | 10 | LeCun et al. (1998) |
| fashion_mnist | 60k / 10k | 1×28×28 | 10 | Xiao, Rasul & Vollgraf (2017) |
| kmnist | 60k / 10k | 1×28×28 | 10 | Clanuwat et al. (2018) |
| qmnist | 60k / 60k | 1×28×28 | 10 | Yadav & Bottou (2019) |
| cifar10 | 50k / 10k | 3×32×32 | 10 | Krizhevsky (2009) |
| atlas_calo | ~190k / ~48k | 1×24×24 | 2 | ATLAS Collab. (2021) — [CERN Open Data 15012](https://opendata.cern.ch/record/15012), CC0, [DOI](https://doi.org/10.7483/OPENDATA.ATLAS.UXKX.TXBN) |

One test sample from each, with a LeNet-5's output under it (3-epoch
protocol budget; correctly-classified examples — the *measured* accuracy
per dataset is in [Results](#results)):

| mnist | fashion_mnist | kmnist | cifar10 | qmnist | atlas_calo |
|:-----:|:-------------:|:------:|:-------:|:------:|:----------:|
| ![mnist sample](https://raw.githubusercontent.com/tekinertekin/mantissa-cnn/main/assets/samples/mnist.png) | ![fashion sample](https://raw.githubusercontent.com/tekinertekin/mantissa-cnn/main/assets/samples/fashion_mnist.png) | ![kmnist sample](https://raw.githubusercontent.com/tekinertekin/mantissa-cnn/main/assets/samples/kmnist.png) | ![cifar10 sample](https://raw.githubusercontent.com/tekinertekin/mantissa-cnn/main/assets/samples/cifar10.png) | ![qmnist sample](https://raw.githubusercontent.com/tekinertekin/mantissa-cnn/main/assets/samples/qmnist.png) | ![atlas_calo sample](https://raw.githubusercontent.com/tekinertekin/mantissa-cnn/main/assets/samples/atlas_calo.png) |
| → “4” | → “t-shirt” | → “na” (な) | → “airplane” | → “2” | → “photon” |

The last is not a photo: it is a calorimeter shower rendered as a
`(depth × radius)` energy map — see below. `datasets.load(name)` →
`(X_train, y_train, X_test, y_test)`, NCHW float32 in [0, 1], int32 labels.
With `uint8=True` the images stay uint8, a quarter of the memory (CIFAR-10: 266
MiB peak instead of 968); `fit` and `predict` take them as they are and scale
each batch, with identical results.
`datasets.subset(name, n_train, n_test, seed)` gives seeded stratified
subsets (the benchmark protocol uses 2000/1000).

### A CERN dataset in the zoo

`atlas_calo` is real detector physics, from the [CERN Open Data
Portal](https://opendata.cern.ch/record/15012) (record 15012, CC0). When a
particle from an LHC collision enters the ATLAS calorimeter it *showers* — it
splits into a cascade of secondary particles that deposits its energy across
the calorimeter's ~24 concentric sampling layers. **How** it showers betrays
**what** it is: a **photon** showers electromagnetically, a compact cascade
that dumps its energy in the first few layers; a **charged pion** showers
hadronically, a broader cascade that punches deep into the later layers.
Telling the two apart from shower shape is a genuine ATLAS task — here, a
two-class image problem.

The record ships each shower as a flat list of per-voxel energies (the ATLAS
[AtlFast3](https://arxiv.org/abs/2109.02551) fast-simulation GAN training
samples — Aad et al., *Comput. Softw. Big Sci.* **6**, 7, 2022). But the
voxels are spatial: each has a radius `r` and azimuth `α` within its layer.
The loader averages over `α` (showers are ~azimuthally symmetric) and places
each layer's radial bins on a common axis, producing a **(24 layer × 24
radius)** energy map — depth down the rows, lateral spread across the
columns. That is exactly the local, translation-shared spatial
structure a convolution is built to read — a CNN honestly fits here, not by
analogy to photographs but because a shower *is* a 2-D pattern of energy. One
channel: this record stores energy only (the CMS ECAL image sets add a timing
channel); a fabricated second channel would be dishonest.

The record bins photons and pions differently (16 radial bins against 10 in
layer 1, and two deep layers only pions have). Up to v0.2.2 the loader kept
that, so each class filled its own set of pixels and the grid alone gave the
answer: a linear classifier shown only *which* pixels were non-zero scored
99.8%. Both classes are now summed onto the bin edges they share, and the two
pion-only layers are dropped. The same mask classifier now gets 93.2% (8000
train, 4000 test events): that part is physics, how far and how deep a shower
spreads, and it is the number a network on these images has to beat.

## Results

<!-- BEGIN:BENCH (bench/speed.py + bench/accuracy.py + bench/plots.py output; do not edit outside these markers) -->
Protocol: the **same architecture, re-expressed layer-for-layer in each
framework** (`torch.nn.Sequential`, `tf.keras.Sequential`, our `Sequential`),
identical hyperparameters everywhere — plain SGD, lr 0.01, batch 32, 3
epochs, seed 0 — on stratified 2000-train / 1000-test subsets, CPU only.
Fit wall-time is the median of 5 repeats, contenders in random order; test
accuracy is the mean and standard deviation over 5 seeds; peak RSS is one fresh
subprocess per (contender, pair) that fits and predicts once, import cost
included; torch predicts in batches of 32 there, as the others do by
themselves, because all 1000 images at once cost it up to 500 MB more. `vanilla numpy` is
this package's pure-numpy reference backend — no mantissa engine — showing
what the C core buys. scikit-learn is deliberately absent: it offers no
convolutional layers, so it cannot run these architectures.

**LeNet-5 on MNIST** (28×28 grayscale — the architecture's home ground):

| contender | fit (s) ↓ | predict (ms) ↓ | peak RSS (MB) ↓ | test acc |
|-----------|----------:|---------------:|----------------:|---------:|
| **ours (mantissa)** | 0.060 | 2.2 | 44 | 0.743 ± 0.049 |
| vanilla numpy | 0.595 | 32.3 | 73 | as ours |
| torch | 0.519 | 13.3 | 254 | 0.788 ± 0.032 |
| tensorflow | 0.391 | 42.6 | 516 | 0.823 ± 0.036 |

**Mini-VGG on CIFAR-10** (32×32 RGB — the heavy, 3×3-block workload):

| contender | fit (s) ↓ | predict (ms) ↓ | peak RSS (MB) ↓ | test acc |
|-----------|----------:|---------------:|----------------:|---------:|
| **ours (mantissa)** | 0.759 | 32.8 | 95 | 0.292 ± 0.031 |
| vanilla numpy | 9.311 | 464.1 | 233 | as ours |
| torch | 6.376 | 221.4 | 312 | 0.283 ± 0.067 |
| tensorflow | 2.639 | 140.6 | 743 | 0.233 ± 0.048 |

![median fit time per architecture/dataset per contender](https://raw.githubusercontent.com/tekinertekin/mantissa-cnn/main/assets/fit_time.png)
![test accuracy per architecture/dataset](https://raw.githubusercontent.com/tekinertekin/mantissa-cnn/main/assets/accuracy.png)
![peak RSS per contender](https://raw.githubusercontent.com/tekinertekin/mantissa-cnn/main/assets/peak_rss.png)

**What the numbers say**, over all six datasets:

- **LeNet-5: ours is fastest.** torch takes 8.5–9.0× as long to fit, tensorflow
  6.5–6.6×. On predict torch, the nearest, takes 5.0–6.2× as long.
- **Mini-VGG: the same.** tensorflow takes 3.3–3.6× as long to fit, torch 7.4–8.4×.
  On predict both take at least 4.0× as long.
- **These are numbers for an M4.** There mantissa-core runs the larger layers on the
  [matrix unit](https://github.com/tekinertekin/mantissa#the-matrix-unit-arm-sme2).
  Without it Mini-VGG was only 1.03–1.16× ahead of tensorflow, so expect
  smaller margins on other machines.
- **Memory: torch needs 3.3–6.0× as much, tensorflow 7.8–12.3×.** Most of that is
  the price of importing them: 172 MB for torch and 459 for tensorflow before any
  work, 21 for ours. The rest is that ours keeps only what the backward pass reads.
- **Accuracy does not separate the contenders.** Three epochs on 2000 images
  leave every network half trained, and the seed alone moves the score by several
  points. Five are too
  few to compare by: ours scores 0.743 here on LeNet-5/MNIST and 0.788 over 60
  seeds, torch's number.
- **`atlas_calo`** (photon against pion showers): 0.82–0.93. A linear
  classifier that sees only *which* pixels are lit reaches 0.932, with four times
  the training data ([details](#a-cern-dataset-in-the-zoo)). These short runs do
  not show that a network gets beyond that.

**Fairness caveats.** TF's graph tracing is excluded from fit timing: each model
is compiled and reset before the clock starts; torch runs eager, its default mode.
CPU only — no MPS/Metal on any contender. Thread settings left at each
framework's defaults and recorded in the JSON. All raw samples live in
`bench/results/` (regenerable, gitignored).

**Environment.** Apple M4 · Python 3.9.6 · numpy 2.0.2 · torch 2.8.0 ·
tensorflow 2.20.0 · mantissa-core 0.3.0, mantissa-nn 0.3.1 ·
2027-01-01.
Reproduce: `python -m bench.speed && python -m bench.accuracy && python -m
bench.plots`.
<!-- END:BENCH -->

### Methodology

Fixed protocol for every contender: identical architectures, subsets,
epochs, batch size, learning rate and seeds. Timings are medians over
repeats in random order on one machine (library versions and CPU recorded in the
results JSON); peak RSS is measured per contender in a fresh subprocess,
import cost included, because that is what a user pays.
*Measure, don't assume.*

## License

MIT — © Tekin Ertekin. Engine:
[mantissa](https://github.com/tekinertekin/mantissa), same author, MIT.
