"""Offline example on actual handwritten digits bundled with scikit-learn."""

import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .extraction import extract


def digits_demo(seed=42, architecture="cnn"):
    """Fit a small CNN or ViT, then embed only held-out images."""
    images, targets = load_digits(return_X_y=True)
    x = torch.as_tensor(images, dtype=torch.float32).view(-1, 1, 8, 8) / 16
    y = torch.as_tensor(targets, dtype=torch.long)
    train, test = train_test_split(
        range(len(y)), test_size=0.3, random_state=seed, stratify=targets
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        if architecture == "vit":
            from torchvision.models.vision_transformer import VisionTransformer

            model = VisionTransformer(
                image_size=8,
                patch_size=4,
                num_layers=2,
                num_heads=4,
                hidden_dim=64,
                mlp_dim=128,
                num_classes=10,
            )
            model.conv_proj = nn.Conv2d(1, 64, 4, stride=4)
            layer, pool, epochs, name = "encoder.ln", "cls", 25, "Tiny ViT"
        elif architecture == "cnn":
            model = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1),
                nn.ReLU(),
                nn.Flatten(),
                nn.Linear(32 * 4 * 4, 64),
                nn.ReLU(),
                nn.Linear(64, 10),
            )
            layer, pool, epochs, name = "7", "identity", 10, "Small CNN"
        else:
            raise ValueError("architecture must be cnn or vit")
        batches = DataLoader(TensorDataset(x[train], y[train]), batch_size=64, shuffle=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
        for _ in range(epochs):
            for inputs, labels in batches:
                optimizer.zero_grad(set_to_none=True)
                nn.functional.cross_entropy(model(inputs), labels).backward()
                optimizer.step()
        held_out = DataLoader(TensorDataset(x[test], y[test], torch.tensor(test)), batch_size=128)
        result = extract(model, held_out, layer=layer, pool=pool)
        result.metadata.update(
            model=name,
            dataset="sklearn digits",
            split="test",
            epochs=epochs,
            train_size=len(train),
            training_seed=seed,
        )
        return result
