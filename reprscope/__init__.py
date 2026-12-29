"""ReprScope — PyTorch feature extraction and embedding visualization."""

from .features import FeatureSet
from .reduction import project

__version__ = "2.0.0"


# Keep the NPZ-to-figure path independent of torch initialization.
def __getattr__(name):
    if name in ("Batch", "extract", "extract_many", "pool_features"):
        from . import extraction

        return getattr(extraction, name)
    if name == "load_vision":
        from .vision import load_vision

        return load_vision
    if name in ("visualize", "compare"):
        from . import report

        return getattr(report, name)
    raise AttributeError(name)


__all__ = [
    "Batch",
    "FeatureSet",
    "compare",
    "extract",
    "extract_many",
    "load_vision",
    "pool_features",
    "project",
    "visualize",
]
