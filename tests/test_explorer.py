"""Portability, text safety and point identity in the standalone explorer."""

import json
import re

import pytest

from reprscope.explorer import write_html


def test_html_embeds_data_as_text(tmp_path):
    path = tmp_path / "report.html"
    name = '</script><script>alert("x")</script>汉字'
    write_html(
        path,
        [(0, 1), (1, 2), (4, 3)],
        [name, "dog", name],
        ["a", "b", 'c,"\n'],
        title=name,
        method="t-SNE",
        colors={name: "#fedcba", "dog": "#abcdef"},
        metadata={"model": name},
    )
    page = path.read_text(encoding="utf-8")
    assert name not in page
    assert page.count("</script>") == 2
    assert "<script src" not in page
    payload = json.loads(
        re.search(r'<script id="data" type="application/json">(.*?)</script>', page)[1]
    )
    assert payload["title"] == name == payload["metadata"]["model"]
    assert payload["classes"] == [[name, "#fedcba", 2], ["dog", "#abcdef", 1]]
    assert payload["points"] == [[0, 1, 0, "a"], [1, 2, 1, "b"], [4, 3, 0, 'c,"\n']]


@pytest.mark.parametrize("xy", [[], [(0, 1), (2, 3)], [(float("nan"), 1)]])
def test_reject_invalid_embedding(tmp_path, xy):
    path = tmp_path / "report.html"
    with pytest.raises(ValueError):
        write_html(
            path, xy, ["a"], ["id"], title="t", method="PCA", colors={"a": "#fff"}, metadata={}
        )
    assert not path.exists()
