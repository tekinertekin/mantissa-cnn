# Changelog

Release notes for **mantissa-cnn**, newest first.

---

## v0.4.0 (January 1, 2027)

- Training repeats the C calls of its first batch without the Python in between: on an M4
  `lenet5` takes 0.88 of the time and `minivgg` 0.98 to 0.99, with the same weights.
- `MaxPool2D` no longer keeps the place of every maximum. `alexnet_small` peaks 4 MiB
  lower and a VGG-11 8, at the same speed and with the same weights. With Adam,
  `alexnet_small` needs another 27 MiB less (mantissa-nn 0.3.0).
- mantissa-core 0.2.14, for the matrix unit of an M4: training `lenet5` takes 0.85 of the
  time and `minivgg` 0.95; predicting with `alexnet_small` peaks at 114 MiB instead of 139.
- Needs mantissa-core 0.3.0 and mantissa-nn 0.3.0.

## v0.3.1 (December 30, 2026)

- Predictions use the matrix unit of both core clusters of an M4: 10 to 20% faster,
  with the same results.
- Training peaks 7 to 13 MiB lower on the larger models (mantissa-nn 0.2.1).
- Needs mantissa-core 0.2.13 and mantissa-nn 0.2.1.

## v0.3.0 (December 29, 2026)

- Layers keep only what the backward pass reads and share the rest of their
  memory. One training step and a prediction add, with identical results:
  `lenet5` 9 MiB (was 38), `minivgg` 42 (497), `alexnet_small` 103 (931).
- Images may stay uint8, in `fit`, in `predict` and in the loaders
  (`uint8=True`): loading CIFAR-10 peaks at 266 MiB instead of 1653.
- `atlas_calo` puts photons and pions on one grid. Before, the binning alone gave
  the class away; accuracies measured on the old images are void.
- `fit(..., momentum=0.9)` and `fit(..., optimizer="adam")`; plain SGD stays the
  default. `fit` refuses nan, and stops with an error when training diverges.
- `fit(..., ramp=True)` raises the learning rate over the first 5% of the steps and
  lowers it to zero over the second half. Accuracy against the best fixed rate:
  LeNet-5 on 54,000 MNIST digits 98.92% instead of 98.39%, Mini-VGG on 10,000
  CIFAR-10 images 62.0% instead of 56.8% (Adam, three seeds each).
- Loading all of `atlas_calo` peaks at 1.1 GiB instead of 2.1.
- Benchmark: TensorFlow is timed without compiling its graph, contenders run in
  random order, accuracy is the mean of five seeds.
- Needs mantissa-core 0.2.12 and mantissa-nn 0.2.0.

Earlier versions: see the [commit history](https://github.com/tekinertekin/mantissa-cnn/commits/main).
