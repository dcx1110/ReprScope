import json
import sys

import numpy as np
import pytest

from reprscope.reduction import project


@pytest.mark.parametrize("method", ["tsne", "pca"])
def test_repeatable_projection_with_metadata(method):
    features = np.random.default_rng(7).normal(size=(16, 8)).astype("float32")
    original = features.copy()
    kwargs = {"method": method, "normalize": True, "pca_dim": 4, "max_iter": 300, "seed": 9}
    coords, info = project(features, **kwargs)
    again, _ = project(features, **kwargs)
    assert coords.shape == (16, 2)
    assert np.isfinite(coords).all()
    np.testing.assert_allclose(coords, again)
    np.testing.assert_array_equal(features, original)
    assert json.loads(json.dumps(info, allow_nan=False)) == info
    assert info["method"] == method and info["seed"] == 9
    if method == "tsne":
        assert info["pca_dim"] == 4
        assert 0 < info["perplexity"] < len(features)
    else:
        assert info["pca_dim"] is None
        assert len(info["explained_variance_ratio"]) == 2


def test_tsne_small_sample_and_explicit_perplexity():
    coords, info = project([[0], [1]], max_iter=300)
    assert coords.shape == (2, 2) and np.isfinite(coords).all()
    assert info["perplexity"] == 1.0 and info["pca_dim"] is None
    _, info = project(np.eye(8), perplexity=3, pca_dim=None, max_iter=300)
    assert info["perplexity"] == 3 and info["pca_dim"] is None


@pytest.mark.parametrize(
    "features, pattern",
    [
        ([], "shape"),
        ([[1, 2]], "shape"),
        (np.empty((3, 0)), "shape"),
        (np.zeros((2, 3, 4)), "shape"),
        ([[1], [np.nan]], "finite"),
        ([[np.inf], [0]], "finite"),
        ([[1j], [0]], "real"),
        (np.ones((4, 3)), "identical"),
    ],
)
def test_bad_features(features, pattern):
    with pytest.raises(ValueError, match=pattern):
        project(features)


@pytest.mark.parametrize(
    "kwargs, pattern",
    [
        ({"method": "unknown"}, "method"),
        ({"seed": -1}, "seed"),
        ({"seed": 2**32}, "seed"),
        ({"perplexity": 4}, "perplexity"),
        ({"perplexity": 0}, "perplexity"),
        ({"max_iter": 249}, "max_iter"),
        ({"pca_dim": 0}, "pca_dim"),
        ({"method": "umap", "n_neighbors": 1}, "n_neighbors"),
        ({"method": "umap", "min_dist": -1}, "min_dist"),
    ],
)
def test_invalid_parameters(kwargs, pattern):
    with pytest.raises(ValueError, match=pattern):
        project(np.eye(4), **kwargs)


def test_normalization_can_collapse_distinct_vectors():
    with pytest.raises(ValueError, match="identical"):
        project([[1, 0], [2, 0]], normalize=True)


def test_minimum_sample_and_dimension_checks():
    with pytest.raises(ValueError, match="two feature dimensions"):
        project([[0], [1]], method="pca")
    with pytest.raises(ValueError, match="three samples"):
        project(np.eye(2), method="umap")


def test_umap_is_optional(monkeypatch):
    monkeypatch.setitem(sys.modules, "umap", None)
    with pytest.raises(ImportError, match="umap-learn"):
        project(np.eye(5), method="umap")
    project(np.eye(5), method="pca")


def test_umap_small_sample():
    pytest.importorskip("umap")
    coords, info = project(np.eye(3), method="umap")
    assert coords.shape == (3, 2) and np.isfinite(coords).all()
    assert info["n_neighbors"] == 2
