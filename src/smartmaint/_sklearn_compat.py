"""Load models saved with scikit-learn 1.5.x on newer scikit-learn releases.

The committed models were trained with scikit-learn 1.5.2 (Python 3.12, the versions behind the
reported results). Their ColumnTransformer pickles reference ``_RemainderColsList``, which later
releases removed. Python 3.13+ environments (for example a newer Streamlit Cloud default) can only
install those later releases, so this module defines an equivalent class when it is missing.
On scikit-learn 1.5.x it does nothing.
"""

from __future__ import annotations

from collections import UserList


def install() -> None:
    try:
        from sklearn.compose import _column_transformer as ct
    except ImportError:  # scikit-learn not installed: nothing to patch
        return
    if hasattr(ct, "_RemainderColsList"):
        return

    class _RemainderColsList(UserList):
        def __init__(self, columns=(), *, future_dtype=None, warning_was_emitted=False, warning_enabled=True):
            super().__init__(columns)
            self.future_dtype = future_dtype
            self.warning_was_emitted = warning_was_emitted
            self.warning_enabled = warning_enabled

    _RemainderColsList.__module__ = ct.__name__
    _RemainderColsList.__qualname__ = "_RemainderColsList"
    ct._RemainderColsList = _RemainderColsList
