import csv
import json

import numpy as np
import pytest

from reprscope import FeatureSet, compare, visualize
from reprscope.cli import main


def example():
    return FeatureSet(
        np.random.default_rng(32).normal(size=(10, 8)),
        ["alpha", "beta"] * 5,
        [f"id-{i}" for i in range(10)],
        {"model": "tiny"},
    )


def test_artifacts_and_reproject(tmp_path):
    data = example()
    coords = visualize(data, tmp_path, method="pca", formats=["png", "svg", "html", "pdf"])
    saved = FeatureSet.load(tmp_path / "features.npz")
    np.testing.assert_array_equal(saved.features, data.features)
    assert saved.features.shape == (10, 8) and saved.metadata == data.metadata
    with (tmp_path / "embedding.csv").open() as f:
        rows = list(csv.DictReader(f))
        assert [r["sample_id"] for r in rows] == list(data.ids)
        np.testing.assert_allclose([[float(r["x"]), float(r["y"])] for r in rows], coords)
    info = json.loads((tmp_path / "run.json").read_text())
    assert info["projection"]["method"] == "pca"
    assert set(info["colors"]) == {"alpha", "beta"}
    for file in ("embedding.png", "embedding.svg", "explore.html", "embedding.pdf"):
        assert (tmp_path / file).stat().st_size > 500
    main(
        [
            "project",
            str(tmp_path / "features.npz"),
            "--out",
            str(tmp_path / "next"),
            "--formats",
            "html",
        ]
    )
    assert (tmp_path / "next" / "explore.html").exists()
    assert not (tmp_path / "next" / "features.npz").exists()


def test_align_by_id_and_reject_mismatch(tmp_path):
    first = example()
    other = FeatureSet(first.features[::-1], first.labels[::-1], first.ids[::-1])
    assert compare(first, other, tmp_path, method="pca", k=3) == 1
    assert (tmp_path / "comparison.png").exists()
    page = (tmp_path / "comparison.html").read_text()
    records = json.loads(page.split('id="points">')[1].split("</script>")[0])
    assert records["ids"] == first.ids.tolist()
    assert records["neighbors"][0] == records["neighbors"][1]
    assert all(i not in values for i, values in enumerate(records["neighbors"][0]))
    with pytest.raises(ValueError, match="explicit IDs"):
        compare(first, FeatureSet(first.features), tmp_path)
    other.ids[0] = "x"
    with pytest.raises(ValueError, match="same sample IDs"):
        compare(first, other, tmp_path)
    other.ids[0] = first.ids[-1]
    other.labels[0] = "oops"
    with pytest.raises(ValueError, match="Labels"):
        compare(first, other, tmp_path)


def test_npz_validation_and_legacy_cache(tmp_path):
    with pytest.raises(ValueError, match="unique"):
        FeatureSet(np.eye(2), ids=["a", "a"])
    with pytest.raises(ValueError, match="one value"):
        FeatureSet(np.eye(3), labels=["x"])
    np.savez(tmp_path / "old.npz", features=np.eye(5), labels=np.arange(5))
    assert FeatureSet.load(tmp_path / "old.npz").ids.tolist() == list("01234")
    np.savez(tmp_path / "unsafe.npz", features=np.eye(2), labels=np.array([{}, None], dtype=object))
    with pytest.raises(ValueError, match="pickle"):
        FeatureSet.load(tmp_path / "unsafe.npz")
