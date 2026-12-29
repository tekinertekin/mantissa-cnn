"""Sequential CNN classifier: mini-batch SGD on softmax cross-entropy.

Training loop design:
- Shuffled mini-batches (seeded ``np.random.default_rng``), plain SGD
  (Robbins & Monro, 1951; the mini-batch form of LeCun et al., 1998).
- The final layer must be ``Dense(classes)`` with the identity activation:
  it emits logits, and the loss applies softmax itself (fused
  softmax-cross-entropy, numerically stable via max-subtraction). Softmax as
  a layer activation would just be re-deriving the same gradient with more
  round-off.
- Memory: one mini-batch of staging, refilled in place; the epoch's last,
  shorter batch is a view of it. Layer scratch follows the rules in
  :mod:`mantissa_nn.layers`. Steady-state training allocates nothing.

Backends: ``backend="mantissa"`` (default) runs every primitive in the
mantissa C engine and raises with the exact fix command when the engine is
missing or predates the CNN API; ``backend="numpy"`` is the pure-numpy
reference implementation (same call signatures, same semantics).

Data contract: X is NCHW, either float32 (scaled however you like; the datasets
module gives [0,1]) or uint8 images, which stay uint8 in memory and are divided
by 255 batch by batch. y is integer class ids 0..classes-1.
"""
from __future__ import annotations

import numpy as np

from mantissa_nn.batches import (as_samples, check_diverged, check_finite, gather,
                                 infer)
from mantissa_nn.optim import make_optimizer

from . import _numpy_backend
from ._engine import cnn_engine
from .layers import share_scratch

__all__ = ["Sequential"]


class Sequential:
    """A stack of layers trained with softmax cross-entropy + SGD.

    Parameters
    ----------
    layers : list of Layer (Conv2D / MaxPool2D / Flatten / Dense)
    seed : int
        Seeds one rng stream used for both weight init and epoch shuffling —
        two models with the same seed and backend train identically.
    backend : {"mantissa", "numpy"}
        "mantissa" (default) requires the C engine with CNN primitives and
        raises ImportError/RuntimeError with the exact fix otherwise.

    Fitted attributes
    -----------------
    history_ : dict with "loss" (per-epoch mean training loss) and "acc"
        (per-epoch training accuracy, accumulated on the fly from each
        mini-batch's pre-update forward pass).
    """

    def __init__(self, layers, seed: int = 0, backend: str = "mantissa"):
        if backend == "mantissa":
            tk = cnn_engine()                 # raises with the exact fix
            # mantissa >= 0.2.2: a per-model Session memoizes each buffer's
            # ctypes pointer by identity. Our buffers are allocated once and
            # refilled in place, so this turns per-call pointer derivation
            # (~12% of a LeNet-5 fit, measured) into a dict hit. Same
            # signatures; older engines just take the plain methods.
            self._backend = tk.session() if hasattr(tk, "session") else tk
        elif backend == "numpy":
            self._backend = _numpy_backend
        else:
            raise ValueError(f"backend must be 'mantissa' or 'numpy', got {backend!r}")
        self.backend = backend
        self.layers = list(layers)
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        self._built = False

    # -- construction ---------------------------------------------------------

    def build(self, in_shape):
        """Initialize parameters for input shape (c, h, w). Called by fit()
        automatically; call it yourself to inspect summary() before training."""
        shape = tuple(int(d) for d in in_shape)
        for layer in self.layers:
            shape = layer.build(shape, self._rng)
        if len(shape) != 1:
            raise ValueError(f"model output must be flat logits, got shape {shape} "
                             f"— end with Flatten()/Dense(classes)")
        share_scratch(self.layers)
        self.n_classes_ = shape[0]
        self._built = True
        return self

    def summary(self) -> str:
        """Per-layer output shapes and parameter counts (build() first)."""
        if not self._built:
            raise RuntimeError("summary() needs parameters — call build(in_shape) or fit() first")
        rows = [(type(l).__name__, str(l.out_shape), l.param_count())
                for l in self.layers]
        total = sum(r[2] for r in rows)
        w = max(len(r[0]) for r in rows)
        lines = [f"{'layer':<{w}}  {'out shape':<16}  params",
                 "-" * (w + 26)]
        lines += [f"{name:<{w}}  {shape:<16}  {p:,}" for name, shape, p in rows]
        lines.append(f"total params: {total:,}")
        return "\n".join(lines)

    # -- training -------------------------------------------------------------

    def fit(self, X, y, epochs: int = 10, batch_size: int = 32,
            lr: float = 0.01, verbose: bool = False, momentum: float = 0.0,
            optimizer: str = "sgd", ramp: bool = False):
        """Train with softmax cross-entropy.

        optimizer: "sgd", optionally with momentum (0.9 is the usual value), or
        "adam", which wants a smaller lr: 0.001 to 0.003. Either starts from
        rest in every fit.

        ramp: raise lr over the first 5% of the steps and lower it to 0 over the
        second half. It stands two to four times the best fixed lr and usually
        ends up more accurate."""
        X = self._check_X(X, expect=self.layers[0].in_shape)
        check_finite(X)
        y = np.ascontiguousarray(y, dtype=np.int32).ravel()
        n = len(X)
        if len(y) != n:
            raise ValueError(f"X has {n} samples but y has {len(y)}")
        if not self._built:
            self.build(X.shape[1:])
        if y.min() < 0 or y.max() >= self.n_classes_:
            raise ValueError(f"y must be class ids in [0, {self.n_classes_}); "
                             f"got range [{y.min()}, {y.max()}]")

        backend = self._backend
        bs = min(int(batch_size), n)
        classes = self.n_classes_
        self.history_ = {"loss": [], "acc": []}

        # Staging, refilled in place every batch. The epoch's last batch may be
        # shorter; it gets views of the same memory, made once so that the
        # Session recognizes them.
        tail = n % bs
        Xb = np.empty((bs,) + X.shape[1:], dtype=np.float32)
        yb = np.empty(bs, dtype=np.int32)
        dlog = np.empty((bs, classes), dtype=np.float32)
        Xt, yt, dlogt = Xb[:tail], yb[:tail], dlog[:tail]

        steps = int(epochs) * -(-n // bs) if ramp else None
        opt = make_optimizer(optimizer, self.layers, lr, momentum, steps)
        for epoch in range(int(epochs)):
            order = self._rng.permutation(n)
            loss_sum = 0.0
            correct = 0
            for start in range(0, n, bs):
                idx = order[start:start + bs]
                nb = len(idx)
                bx, by, bd = (Xb, yb, dlog) if nb == bs else (Xt, yt, dlogt)
                gather(X, idx, bx)
                gather(y, idx, by)

                out = bx
                for layer in self.layers:
                    out = layer.forward(out, backend)

                loss = backend.softmax_xent(out, by, bd, nb, classes)
                loss_sum += loss * nb
                correct += int(np.count_nonzero(out.argmax(axis=1) == by))

                grad = bd
                for i in range(len(self.layers) - 1, -1, -1):
                    grad = self.layers[i].backward(grad, backend, need_dx=i > 0)
                opt.step(backend)      # after all gradients: dX needs the old weights

            check_diverged(loss_sum, self.layers, lr)
            self.history_["loss"].append(loss_sum / n)
            self.history_["acc"].append(correct / n)
            if verbose:
                print(f"epoch {epoch + 1}/{epochs}  "
                      f"loss {self.history_['loss'][-1]:.4f}  "
                      f"acc {self.history_['acc'][-1]:.4f}")
        opt.close()
        return self

    # -- inference --------------------------------------------------------------

    def _logits(self, X, chunk=None):
        if not self._built:
            raise RuntimeError("model has no parameters — call build(in_shape) or fit() first")
        X = self._check_X(X, expect=self.layers[0].in_shape)
        return infer(self.layers, X, (self.n_classes_,), self._backend, chunk)

    def predict_proba(self, X):
        """Softmax class probabilities, shape (n, classes)."""
        z = self._logits(X)
        z -= z.max(axis=1, keepdims=True)
        np.exp(z, out=z)
        z /= z.sum(axis=1, keepdims=True)
        return z

    def predict(self, X):
        """Predicted class ids, shape (n,)."""
        return self._logits(X).argmax(axis=1)

    def score(self, X, y) -> float:
        """Mean accuracy on (X, y)."""
        return float(np.mean(self.predict(X) == np.asarray(y).ravel()))

    # -- internals ---------------------------------------------------------------

    def _check_X(self, X, expect=None):
        X = as_samples(X, uint8_images=True)
        if X.ndim != 4:
            raise ValueError(f"X must be NCHW (n, c, h, w), got ndim={X.ndim}")
        if expect is not None and tuple(X.shape[1:]) != tuple(expect):
            raise ValueError(f"X has sample shape {tuple(X.shape[1:])}, "
                             f"model was built for {tuple(expect)}")
        return X
