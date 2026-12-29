"""One feature vector, label and stable identifier per sample."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

POOLS = ("auto", "identity", "avg", "avg_nhwc", "cls", "mean", "patch", "last", "flatten")


def strings(values, n, name):
    result = np.asarray(values)
    if result.shape != (n,):
        raise ValueError(f"{name} must contain one value per sample, expected ({n},)")
    return result.astype(str)


@dataclass
class FeatureSet:
    features: np.ndarray
    labels: np.ndarray | None = None
    ids: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        x = self.features = np.asarray(self.features)
        if x.ndim != 2 or not all(x.shape) or x.dtype.kind not in "fiu" or not np.isfinite(x).all():
            raise ValueError("features must be a nonempty, finite real matrix [samples, channels]")
        n = len(x)
        self.metadata = dict(self.metadata)
        if self.ids is None:
            self.ids = np.arange(n)
            self.metadata["positional_ids"] = True
        self.ids = strings(self.ids, n, "ids")
        if "" in self.ids or len(set(self.ids)) != n:
            raise ValueError("Sample IDs must be nonempty and unique")
        if self.labels is None:
            self.labels = ["Unlabeled"] * n
        self.labels = strings(self.labels, n, "labels")

    def save(self, path: str | Path) -> None:
        """Persist the raw vectors. Metadata is JSON and never requires pickle."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            np.savez_compressed(
                stream,
                features=self.features,
                labels=self.labels,
                ids=self.ids,
                metadata=json.dumps(self.metadata, ensure_ascii=False, allow_nan=False),
            )

    @classmethod
    def load(cls, path: str | Path) -> FeatureSet:
        with np.load(path, allow_pickle=False) as data:
            if "features" not in data:
                raise ValueError("The .npz archive must contain a 'features' matrix")
            return cls(
                data["features"],
                data.get("labels"),
                data.get("ids"),
                json.loads(str(data["metadata"])) if "metadata" in data else {},
            )
