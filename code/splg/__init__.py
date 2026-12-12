"""Learned materials for the TorchFDTD Hodge engine.

Keep the model modules usable on their own by the reference scripts.
"""

__all__ = ["Closure"]


def __getattr__(name):
    if name == "Closure":
        try:
            from .api import Closure
        except ModuleNotFoundError as error:
            if error.name not in ("torchfdtd", "torchfdtd.hodge"):
                raise
            raise ImportError(
                "Install TorchFDTD with the experimental hodge module. "
                "See docs/MIGRATION.md for a compatible TorchFDTD checkout."
            ) from error
        return Closure
    raise AttributeError(name)
