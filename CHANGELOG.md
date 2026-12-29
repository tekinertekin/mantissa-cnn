# Changelog

Release notes for **mantissa-cnn**, newest first.

---

## v0.3.0 — unreleased

- Layers keep only what the backward pass reads and share the rest of their
  memory. One training step and a prediction add, with identical results:
  `lenet5` 9 MiB (was 38), `minivgg` 42 (497), `alexnet_small` 103 (931).
- Images may stay uint8, in `fit`, in `predict` and in the loaders
  (`uint8=True`): loading CIFAR-10 peaks at 266 MiB instead of 1653.
- `atlas_calo` puts photons and pions on one grid. Before, the binning alone gave
  the class away; accuracies measured on the old images are void.
- `fit(..., momentum=0.9)` and `fit(..., optimizer="adam")`; plain SGD stays the
  default. `fit` refuses nan, and stops with an error when training diverges.
- Benchmark: TensorFlow is timed without compiling its graph, contenders run in
  random order, accuracy is the mean of five seeds.
- Needs mantissa-core 0.2.12 and mantissa-nn 0.2.0.

Earlier versions: see the [commit history](https://github.com/tekinertekin/mantissa-cnn/commits/main).
