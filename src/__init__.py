"""Compatibility imports for the original ResNet-50 project."""

from reprscope import __version__ as __version__

from .feature_extractor import FeatureExtractor
from .utils import load_config, load_features, save_features

__all__ = ["FeatureExtractor", "load_config", "load_features", "save_features"]
