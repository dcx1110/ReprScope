"""Deterministic two-dimensional projections of per-sample embeddings."""

from __future__ import annotations

import inspect
from numbers import Integral, Real

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import normalize as l2_normalize
from threadpoolctl import threadpool_limits


def _integer(name, value, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _real(name, value):
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return float(value)


def project(
    features,
    *,
    method: str = "tsne",
    seed: int = 42,
    perplexity: float | None = None,
    max_iter: int = 1000,
    pca_dim: int | None = 50,
    normalize: bool = False,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
) -> tuple[np.ndarray, dict]:
    """Return [N, 2] coordinates and JSON-serializable effective parameters.

    L2 normalization, if requested, precedes all reductions. For t-SNE and
    UMAP, set pca_dim=None to disable the optional initial PCA. A requested
    perplexity must be smaller than N. UMAP uses at most N-1 neighbors.
    """
    if method not in ("pca", "tsne", "umap"):
        raise ValueError("method must be 'pca', 'tsne' or 'umap'")
    seed = _integer("seed", seed, 0)
    if seed >= 2**32:
        raise ValueError("seed must be smaller than 2**32")
    if not isinstance(normalize, bool):
        raise TypeError("normalize must be a boolean")
    x = np.asarray(features)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] == 0:
        raise ValueError("features must have shape [N, D] with N >= 2 and D >= 1")
    if x.dtype.kind not in "iuf" or not np.isfinite(x).all():
        raise ValueError("features must contain only finite real numbers")
    x = x.astype(np.float64, copy=False)
    n, d = x.shape
    info = {
        "method": method,
        "seed": seed,
        "normalize": normalize,
        "n_samples": n,
        "n_features": d,
        "pca_dim": None,
    }
    with threadpool_limits(limits=1):
        if normalize:
            x = l2_normalize(x)
        if np.all(x == x[0]):
            raise ValueError(
                "All feature vectors are identical. Check the layer, pooling and inputs."
            )
        if method == "pca":
            if d < 2:
                raise ValueError("2D PCA requires at least two feature dimensions")
            reducer = PCA(n_components=2, random_state=seed)
            coords = reducer.fit_transform(x)
            ratios = reducer.explained_variance_ratio_
            if not np.isfinite(ratios).all():
                raise ValueError("PCA variance is undefined. Check the feature scale.")
            info["explained_variance_ratio"] = ratios.tolist()
        else:
            if method == "tsne":
                reducer = _tsne(n, seed, perplexity, max_iter, info)
            else:
                reducer = _umap(n, seed, n_neighbors, min_dist, info)
            if pca_dim is not None:
                k = _integer("pca_dim", pca_dim, 1)
                if k < min(n, d):
                    x = PCA(n_components=k, random_state=seed).fit_transform(x)
                    info["pca_dim"] = k
            coords = reducer.fit_transform(x)
            if method == "tsne":
                info["learning_rate"] = float(reducer.learning_rate_)
    if coords.shape != (n, 2) or not np.isfinite(coords).all():
        raise ValueError(
            f"{method} failed to produce finite 2D coordinates. Check feature scaling."
        )
    return coords, info


def _tsne(n, seed, perplexity, max_iter, info):
    if perplexity is None:
        perplexity = min(30.0, max(1.0, (n - 1) / 3))
    perplexity = _real("perplexity", perplexity)
    if not 0 < perplexity < n:
        raise ValueError(f"perplexity must be positive and smaller than the sample count ({n})")
    max_iter = _integer("max_iter", max_iter, 250)
    # scikit-learn 1.5 renamed n_iter. Random init also handles D=1.
    arg = "max_iter" if "max_iter" in inspect.signature(TSNE).parameters else "n_iter"
    info.update(perplexity=perplexity, max_iter=max_iter, init="random")
    return TSNE(
        n_components=2,
        random_state=seed,
        perplexity=perplexity,
        init="random",
        learning_rate="auto",
        n_jobs=1,
        **{arg: max_iter},
    )


def _umap(n, seed, n_neighbors, min_dist, info):
    if n < 3:
        raise ValueError("UMAP requires at least three samples")
    k = min(_integer("n_neighbors", n_neighbors, 2), n - 1)
    min_dist = _real("min_dist", min_dist)
    if not 0 <= min_dist <= 1:
        raise ValueError("min_dist must be in [0, 1]")
    try:
        from umap import UMAP
    except ImportError as exc:
        raise ImportError("UMAP requires the optional 'umap-learn' package") from exc
    # Spectral initialization needs more than three samples for a 2D output.
    info.update(n_neighbors=k, min_dist=min_dist, init="random")
    kwargs = {}
    if "compatibility_layout" in inspect.signature(UMAP).parameters:
        kwargs["compatibility_layout"] = True
        info.update(kwargs)
    return UMAP(
        **kwargs,
        n_components=2,
        random_state=seed,
        n_neighbors=k,
        min_dist=min_dist,
        init="random",
        n_jobs=1,
    )
