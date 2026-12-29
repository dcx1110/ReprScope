"""Static, interactive and machine-readable views of the same coordinates."""

from __future__ import annotations

import colorsys
import csv
import json
import re
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from . import __version__
from .explorer import write_html
from .features import FeatureSet
from .pair_view import write_pair
from .reduction import project

METHODS = {"tsne": "t-SNE", "umap": "UMAP", "pca": "PCA"}
FORMATS = ("png", "svg", "pdf", "html", "jpg")
PALETTE = (
    "#2959C6",
    "#E6722C",
    "#098574",
    "#9A55C3",
    "#D74467",
    "#36A0CF",
    "#85992D",
    "#A05A3B",
    "#D7A316",
    "#334259",
)


def palette(labels):
    def natural_key(name):
        return [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", name)]

    result = {}
    for i, name in enumerate(sorted(np.unique(labels), key=natural_key)):
        if i < len(PALETTE):
            color = PALETTE[i]
        else:
            rgb = colorsys.hsv_to_rgb(i * 0.618034 % 1, 0.62, 0.8 if i % 2 else 0.62)
            color = "#" + "".join(f"{round(v * 255):02x}" for v in rgb)
        result[str(name)] = color
    return result


def _short(value, n):
    value = str(value).replace("\n", " ")
    return value if len(value) <= n else value[: n - 1] + "…"


def _style(cjk=False):
    from matplotlib import font_manager, rc_context

    fonts = {f.name for f in font_manager.fontManager.ttflist}
    fallback = next(
        (
            s
            for s in (
                "Noto Sans CJK SC",
                "Microsoft YaHei",
                "Hiragino Sans GB",
                "PingFang SC",
                "SimHei",
                "STHeiti",
            )
            if s in fonts
        ),
        None,
    )
    return rc_context(
        {
            "font.family": ["DejaVu Sans"] + ([fallback] if cjk and fallback else []),
            "text.parse_math": False,
            "text.usetex": False,
            "pdf.fonttype": 42,
            "svg.hashsalt": "reprscope",
            "figure.facecolor": "white",
        }
    )


def draw(panels, labels, *, title, subtitle, colors, point_size=None, figsize=None):
    """Build a pyplot-free, headless figure; all panels use an isotropic scale."""
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    n = len(panels)
    fig = Figure(figsize=figsize or (9.6 + (n - 1) * 4.8, 6.5), layout=None)
    ink, muted = "#16263B", "#546579"
    text = " ".join([title, *colors, *(str(t) for t, _ in panels)])
    fig._reprscope_cjk = any(ord(c) > 0x2E80 for c in text)
    with _style(fig._reprscope_cjk):
        fig.text(
            0.049, 0.906, _short(title, 55 + (n - 1) * 26), fontsize=18, weight="bold", color=ink
        )
        fig.text(0.05, 0.852, subtitle, fontsize=10.5, color=muted)
        fig.add_artist(Line2D([0.05, 0.956], [0.813, 0.813], color="#D6DEE7", lw=0.85))
        width = 1 - 0.05 - (2.2 / fig.get_figwidth())
        counts = Counter(labels)
        order = np.random.default_rng(0).permutation(len(labels))
        c = [colors[labels[i]] for i in order]
        size = point_size or np.clip(16000 / len(labels), 4, 40)
        for i, (name, xy) in enumerate(panels):
            ax = fig.add_axes(
                [0.04 + i * width / n, 0.055, width / n - 0.01, 0.68 if name else 0.72]
            )
            if name:
                ax.set_title(_short(name, 38), loc="center", weight="bold", color=ink, fontsize=11)
            ax.scatter(
                *xy[order].T,
                c=c,
                s=size,
                alpha=0.86,
                linewidths=0.4,
                edgecolors="white",
                rasterized=len(xy) > 15000,
            )
            ax.set_aspect("equal", adjustable="box")
            ax.margins(0.055)
            ax.axis("off")
        left = 0.064 + width
        fig.text(left, 0.736, "CLASS", fontsize=9, color=muted, weight="bold")
        fig.text(0.955, 0.736, "N", fontsize=9, color=muted, ha="right", weight="bold")
        visible = list(colors) if len(colors) <= 14 else counts.most_common(13)
        if len(colors) > 14:
            visible = [name for name, _ in visible]
        for i, name in enumerate(visible):
            y = 0.678 - i * min(0.056, 0.59 / max(1, len(visible) - 1))
            fig.add_artist(
                Line2D(
                    [left + 0.005],
                    [y],
                    marker="o",
                    markersize=7.4,
                    markeredgewidth=0,
                    color=colors[name],
                )
            )
            fig.text(
                left + 0.17 / fig.get_figwidth(),
                y,
                _short(name, 12),
                fontsize=10,
                color=ink,
                va="center",
            )
            fig.text(
                0.955, y, f"{counts[name]:,}", fontsize=10, color=muted, va="center", ha="right"
            )
        if len(colors) > 14:
            fig.text(left, 0.037, f"+ {len(colors) - 13:,} more classes", fontsize=9, color=muted)
    return fig


def save_figure(fig, path, dpi=240):
    with _style(getattr(fig, "_reprscope_cjk", False)):
        fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.27)


def _versions():
    result = {"reprscope": __version__}
    for lib in (
        "numpy",
        "scikit-learn",
        "matplotlib",
        "torch",
        "torchvision",
        "timm",
        "umap-learn",
        "transformers",
        "diffusers",
    ):
        try:
            result[lib] = version(lib)
        except PackageNotFoundError:
            pass
    return result


def _csv_cell(value):
    # Avoid spreadsheet formulas when opening an untrusted file name as a text cell.
    return "'" + value if re.match(r"^\s*[=+@-]|^[\t\r\n]", value) else value


def _save_points(path, data, coords):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_id", "label", "x", "y"])
        for sid, label, (x, y) in zip(data.ids, data.labels, coords, strict=True):
            writer.writerow([_csv_cell(sid), _csv_cell(label), x, y])


def _json(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def visualize(
    data: FeatureSet,
    out="runs/default",
    *,
    method="tsne",
    title=None,
    formats=("png", "svg", "html"),
    dpi=240,
    point_size=None,
    save_features=True,
    **options,
):
    """Save one reproducible experiment and return the [N, 2] array."""
    if isinstance(formats, str):
        formats = (formats,)
    if not formats or set(formats).difference(FORMATS):
        raise ValueError(f"Choose at least one format from {FORMATS}")
    if dpi <= 0 or (point_size is not None and point_size <= 0):
        raise ValueError("dpi and point_size must be positive")
    coords, info = project(data.features, method=method, **options)
    name = METHODS[method]
    colors = palette(data.labels)
    title = title or "  /  ".join(
        filter(None, (data.metadata.get("model", "Feature map"), data.metadata.get("layer")))
    )
    n, d = data.features.shape
    subtitle = (
        f"{name}     /     {n:,} samples     /     {d:,} features     /     {len(colors):,} classes"
    )
    if method == "pca":
        subtitle += f"     /     {sum(info['explained_variance_ratio']):.1%} variance"
    meta = dict(
        title=title,
        extraction=data.metadata,
        projection=info,
        versions=_versions(),
        colors=colors,
        formats=list(formats),
        dpi=dpi,
        point_size=point_size,
    )
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if save_features:
        data.save(out / "features.npz")
    _save_points(out / "embedding.csv", data, coords)
    _json(out / "run.json", meta)
    if "html" in formats:
        write_html(
            out / "explore.html",
            coords,
            data.labels,
            data.ids,
            title=title,
            method=name,
            colors=colors,
            metadata={k: meta[k] for k in ("extraction", "projection", "versions")},
        )
    if set(formats) - {"html"}:
        fig = draw(
            [(None, coords)],
            data.labels,
            title=title,
            subtitle=subtitle,
            colors=colors,
            point_size=point_size,
        )
        for ext in set(formats) - {"html"}:
            save_figure(fig, out / f"embedding.{ext}", dpi)
    return coords


def _neighbors(x, k, normalized):
    with threadpool_limits(limits=1):
        index = NearestNeighbors(n_neighbors=k, n_jobs=1, metric="euclidean")
        return index.fit(normalize(x) if normalized else x).kneighbors(return_distance=False)


def compare(
    left: FeatureSet,
    right: FeatureSet,
    out="runs/compare",
    *,
    names=("A", "B"),
    method="tsne",
    k=10,
    title="Representation comparison",
    **options,
):
    """Compare neighborhoods before reduction, with independent 2D views for context."""
    if left.metadata.get("positional_ids") or right.metadata.get("positional_ids"):
        raise ValueError("Comparison requires explicit IDs in both archives")
    if set(left.ids) != set(right.ids):
        raise ValueError("Both feature sets must have the same sample IDs")
    lookup = {sid: i for i, sid in enumerate(right.ids)}
    order = [lookup[sid] for sid in left.ids]
    if not np.array_equal(left.labels, right.labels[order]):
        raise ValueError("Labels for matching IDs differ")
    if k < 1 or len(names) != 2:
        raise ValueError("Provide two names and positive k")
    if len(left.ids) < 3:
        raise ValueError("Comparison requires at least three samples")
    k = min(k, len(left.ids) - 2)
    x, y = left.features, right.features[order]
    a, b = (_neighbors(v, k, options.get("normalize", False)) for v in (x, y))
    overlap = np.array(
        [len(set(row).intersection(other)) / k for row, other in zip(a, b, strict=True)]
    )
    (u, p), (v, q) = [project(matrix, method=method, **options) for matrix in (x, y)]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    score = float(overlap.mean())
    colors = palette(left.labels)
    subtitle = (
        f"Independent {METHODS[method]} maps     /     {len(x):,} matched samples"
        f"     /     {score:.1%} shared neighbors in feature space  (k = {k})"
    )
    fig = draw(
        [(names[0], u), (names[1], v)], left.labels, title=title, subtitle=subtitle, colors=colors
    )
    write_pair(
        out / "comparison.html",
        u,
        v,
        (a, b),
        overlap,
        data=left,
        colors=colors,
        names=names,
        title=title,
        method=METHODS[method],
    )
    for ext in ("png", "svg"):
        save_figure(fig, out / f"comparison.{ext}")
    _json(
        out / "comparison.json",
        dict(
            names=names,
            k=k,
            mean_overlap=score,
            metric="euclidean",
            colors=colors,
            projection=[p, q],
            versions=_versions(),
            extraction=[left.metadata, right.metadata],
        ),
    )
    with (out / "comparison.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "label", "a_x", "a_y", "b_x", "b_y", "neighbor_overlap"])
        for sid, label, xy, uv, ratio in zip(left.ids, left.labels, u, v, overlap, strict=True):
            writer.writerow([_csv_cell(sid), _csv_cell(label), *xy, *uv, ratio])
    return score
