"""Compatibility wrapper for the original README. Prefer reprscope.extract for new code."""

from pathlib import Path

import numpy as np

from reprscope import extract, load_vision, project
from reprscope.report import draw, palette, save_figure
from reprscope.sources import image_loader


class FeatureExtractor:
    def __init__(
        self,
        model_path=None,
        data_path="./data/cifar10",
        batch_size=32,
        num_classes=10,
        device=None,
        *,
        dataset=None,
        layer="avgpool",
    ):
        self.model_path, self.data_path, self.device = model_path, data_path, device or "auto"
        self.batch_size, self.layer = batch_size, layer
        self.dataset = dataset or (f"cifar{num_classes}" if num_classes in (10, 100) else "folder")

    def load_model(self):
        return load_vision("resnet50", checkpoint=self.model_path)[0]

    def load_data(self, split="val"):
        from torchvision.models import ResNet50_Weights

        return image_loader(
            self.data_path,
            ResNet50_Weights.DEFAULT.transforms(),
            dataset=self.dataset,
            split=split,
            batch_size=self.batch_size,
        )

    def extract_features(self, model, dataloader):
        data = extract(model, dataloader, layer=self.layer, device=self.device)
        return data.features, data.labels

    @staticmethod
    def apply_tsne(features, n_components=2, perplexity=None, random_state=42, n_iter=1000):
        if n_components != 2:
            raise ValueError("ReprScope produces 2D projections")
        return project(features, seed=random_state, perplexity=perplexity, max_iter=n_iter)[0]

    @staticmethod
    def visualize_tsne(
        tsne_features, labels, save_path="./results/tsne.jpg", figsize=(9.6, 6.5), point_size=None
    ):
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        labels = np.asarray(labels, dtype=str)
        fig = draw(
            [(None, np.asarray(tsne_features))],
            labels,
            colors=palette(labels),
            title="ResNet-50",
            subtitle=f"t-SNE     /     {len(labels):,} samples",
            point_size=point_size,
            figsize=figsize,
        )
        save_figure(fig, path)

    def run(self, save_path="./results/tsne.jpg"):
        features, labels = self.extract_features(self.load_model(), self.load_data())
        xy = self.apply_tsne(features)
        self.visualize_tsne(xy, labels, save_path)
        return xy, labels
