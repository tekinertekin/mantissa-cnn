# Contributing to mantissa-cnn

`mantissa-cnn` adds convolutional building blocks (Conv2D, pooling, LeNet-style
models) on top of the [mantissa](https://github.com/tekinertekin/mantissa)
low-precision C core, with a thin, NumPy-friendly Python API. Contributions of
all sizes are welcome — bug fixes, new layers/models, benchmarks, examples, docs.

**Anyone is welcome here** — no prior involvement needed. Open an issue to report
a bug, ask a question, or propose an idea, and open a pull request when you have a
change. First-time contributors are especially welcome.

## Getting started

```sh
git clone https://github.com/tekinertekin/cnn mantissa-cnn
cd mantissa-cnn
pip install -e ".[dev]"     # installs mantissa-core + pytest
pytest                      # run the test suite
```

## Backends

Every layer runs on one of two backends, selected per model:

- `backend="mantissa"` (default) — primitives run in the mantissa C core; falls
  back to NumPy automatically if the shared library is missing or too old.
- `backend="numpy"` — a pure-NumPy reference, useful for debugging and for
  running without the compiled core.

The two are kept numerically in step, so a test can assert one against the other.

## Project layout

```
mantissa_cnn/   the package (layers, models, model.py, datasets.py, _engine.py)
tests/          pytest suite (layers, gradients, model, datasets, backends)
bench/          benchmarks vs PyTorch / TensorFlow (accuracy, speed, memory)
```

## Making a change

1. **Open an issue first** for anything non-trivial, so we can agree on the
   approach. Small, obvious fixes can go straight to a PR.
2. Keep the diff focused — one logical change per PR.
3. **Add or update a test.** `pytest` must pass. For a numerical fix, add a case
   that fails before and passes after; new layers should check gradients and
   agree across the mantissa and numpy backends.
4. For performance work, include before/after numbers from `bench/`.
5. Match the surrounding style: clear NumPy-style code, comments only where the
   *why* isn't obvious.

## AI-assisted contributions

Using AI to help write code is **completely fine**. But you are **responsible for
every single line** you submit — you must understand it, be able to explain it,
and stand behind its correctness. Please mention in the PR that AI helped, so
reviewers have the full picture.

## License

By contributing, you agree that your contributions are licensed under the
project's MIT License (see [LICENSE](LICENSE)).
