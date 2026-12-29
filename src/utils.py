"""Helpers retained for scripts using the original src.utils API."""

import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from reprscope.extraction import resolve_device


def load_config(config_path):
    with Path(config_path).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_features(features, labels, save_path):
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(save_path, features=features, labels=labels)


def load_features(load_path):
    with np.load(load_path, allow_pickle=False) as data:
        return data["features"], data["labels"]


def create_class_mapping(class_to_idx, save_path=None):
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    if save_path:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(idx_to_class, indent=4), encoding="utf-8")
    return idx_to_class


def set_random_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(device=None):
    if device == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return resolve_device(device)


def calculate_dataset_stats(dataloader):
    """Population statistics over every pixel, including a partial final batch."""
    total = squares = 0
    count = 0
    for images, *_ in dataloader:
        pixels = images.double().transpose(0, 1).flatten(1)
        count += pixels.shape[1]
        total += pixels.sum(1)
        squares += pixels.square().sum(1)
    if not count:
        raise ValueError("Empty dataset")
    mean = total / count
    std = (squares / count - mean.square()).clamp_min(0).sqrt()
    return mean.tolist(), std.tolist()


def print_model_summary(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total:,}\nTrainable parameters: {trainable:,}")
    print(f"Non-trainable parameters: {total - trainable:,}")
