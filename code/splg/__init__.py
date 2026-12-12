"""Learned materials for the TorchFDTD Hodge engine.

Keep the model modules usable on their own by the reference scripts.
"""
__all__ = ["Closure"]


def __getattr__(name):
    if name == "Closure":
        from .api import Closure
        return Closure
    raise AttributeError(name)
