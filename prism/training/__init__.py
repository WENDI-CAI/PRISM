"""Training utilities; Lightning callbacks are imported only when requested."""
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from prism.training.ema import EMACallback

__all__ = ["EMACallback"]


def __getattr__(name: str):
    if name == "EMACallback":
        from prism.training.ema import EMACallback
        globals()[name] = EMACallback
        return EMACallback
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
