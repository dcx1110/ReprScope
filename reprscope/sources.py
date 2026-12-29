"""Data adapters for image folders, CIFAR, tokenized text and noisy DiT latents."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .extraction import Batch
from .features import strings


def _indices(n, limit, seed):
    if not n:
        raise ValueError("Dataset is empty")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    if limit is None or n <= limit:
        return np.arange(n)
    # Do not take a class-sorted prefix of an ImageFolder.
    return np.sort(np.random.default_rng(seed).choice(n, limit, replace=False))


class _Images(Dataset):
    def __init__(self, source, indices, split):
        self.source = source
        self.indices = indices
        self.split = split

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        i = int(self.indices[item])
        image, label = self.source[i]
        if hasattr(self.source, "samples"):
            sid = Path(self.source.samples[i][0]).relative_to(self.source.root).as_posix()
        else:
            sid = f"{type(self.source).__name__}/{self.split}/{i}"
        return image, self.source.classes[label], sid


def image_loader(
    path,
    transform,
    *,
    dataset="folder",
    split="test",
    batch_size=32,
    workers=0,
    limit=None,
    seed=42,
    download=False,
):
    """Iterate a class-folder root or the train/test split of CIFAR-10/100."""
    from torchvision import datasets

    root = Path(path)
    if dataset == "folder":
        source = datasets.ImageFolder(str(root), transform=transform)
    elif dataset in ("cifar10", "cifar100"):
        if split not in ("train", "val", "test"):
            raise ValueError("CIFAR split must be train, val (test alias), or test")
        cls = datasets.CIFAR10 if dataset == "cifar10" else datasets.CIFAR100
        split = "test" if split == "val" else split
        source = cls(str(root), train=split == "train", transform=transform, download=download)
    else:
        raise ValueError("dataset must be folder, cifar10 or cifar100")
    selected = _Images(source, _indices(len(source), limit, seed), split)
    return DataLoader(selected, batch_size=batch_size, num_workers=workers, shuffle=False)


def text_batches(path, tokenizer, *, batch_size=16, max_length=256, limit=None, seed=42):
    """UTF-8 CSV with text, optional label and optional id. Never embed text in the report."""
    if batch_size < 1 or max_length < 1:
        raise ValueError("batch_size and max_length must be positive")
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if "text" not in (reader.fieldnames or ()):
            raise ValueError("CSV requires a 'text' column")
        rows = list(reader)
    order = _indices(len(rows), limit, seed)
    for start in range(0, len(order), batch_size):
        ix = order[start : start + batch_size]
        sentences = [rows[i]["text"] for i in ix]
        if not all(text and text.strip() for text in sentences):
            raise ValueError("CSV contains missing or empty text")
        if any(not (rows[i].get("id", "_") or "").strip() for i in ix):
            raise ValueError("CSV contains missing or empty id")
        tokens = tokenizer(
            sentences, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
        )
        yield Batch(
            dict(tokens),
            [rows[i].get("label", "Unlabeled") for i in ix],
            [rows[i].get("id", str(i)) for i in ix],
            positional_ids="id" not in rows[0],
        )


def dit_batches(
    path,
    *,
    batch_size=16,
    limit=None,
    seed=42,
    style="diffusers",
):
    """Use ready-to-run x_t, t and y. No implicit VAE, scheduler or noise generation."""
    if batch_size < 1 or style not in ("diffusers", "original"):
        raise ValueError("Use a positive batch_size and style='diffusers' or 'original'")
    with np.load(path, allow_pickle=False) as data:
        if not {"latents", "timesteps", "class_labels"}.issubset(data.files):
            raise ValueError("DiT .npz requires latents, timesteps and class_labels")
        x, t, y = data["latents"], data["timesteps"], data["class_labels"]
        if x.ndim != 4 or x.dtype.kind != "f" or not np.isfinite(x).all():
            raise ValueError("latents must be finite floating-point [N,C,H,W] noise-level inputs")
        n = len(x)
        for key, arr in [("timesteps", t), ("class_labels", y)]:
            if arr.shape != (n,) or arr.dtype.kind not in "iu" or (arr < 0).any():
                raise ValueError(f"{key} must be non-negative integer [N]")
        positional = "ids" not in data
        ids = strings(data.get("ids", [f"{i}@t={step}" for i, step in enumerate(t)]), n, "ids")
        labels = strings(data.get("labels", y), n, "labels")
    order = _indices(n, limit, seed)
    for start in range(0, len(order), batch_size):
        ix = order[start : start + batch_size]
        args = (
            torch.as_tensor(x[ix], dtype=torch.float32),
            torch.as_tensor(t[ix], dtype=torch.long),
            torch.as_tensor(y[ix], dtype=torch.long),
        )
        inputs = (
            dict(zip(("hidden_states", "timestep", "class_labels"), args, strict=True))
            if style == "diffusers"
            else args
        )
        yield Batch(inputs, labels[ix], ids[ix], positional_ids=positional)
