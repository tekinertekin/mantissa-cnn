"""The mantissa engine, checked for what this package needs.

Finding the ``mantissa`` module (an installed one first, then the sibling
checkout) is :mod:`mantissa_nn._engine`'s job. Every engine call in this package
goes through the object returned by :func:`cnn_engine`;
:mod:`mantissa_cnn._numpy_backend` has the same call signatures in pure numpy,
so a model is backend-agnostic.
"""
from __future__ import annotations

from mantissa_nn._engine import MANTISSA_PIP_NAME, load_mantissa

# First release whose max pooling runs without an argmax buffer (inference).
MANTISSA_MIN_VERSION = "0.2.12"

_tk = None  # process-wide engine singleton (one dylib load)


def cnn_engine():
    """The shared ``mantissa.Mantissa`` instance.

    Raises ImportError when mantissa is absent, RuntimeError when it is older
    than MANTISSA_MIN_VERSION (recognized by a method that release added).
    """
    global _tk
    if _tk is None:
        tk = load_mantissa().Mantissa()
        if not hasattr(tk, "bce_logits"):
            raise RuntimeError(
                f"mantissa >= {MANTISSA_MIN_VERSION} required for CNN "
                f"primitives — run: pip install --upgrade {MANTISSA_PIP_NAME}"
            )
        _tk = tk
    return _tk
