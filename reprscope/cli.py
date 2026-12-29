"""Command-line interface and compatibility entry point."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from . import __version__
from .features import FeatureSet
from .report import FORMATS, METHODS, compare, visualize


def _positive(value):
    if int(value) < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return int(value)


def _projection(p):
    p.add_argument("--out", type=Path, default=Path("runs") / p.prog.split()[-1])
    p.add_argument("--title")
    p.add_argument("--method", choices=METHODS, default="tsne")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--normalize", action="store_true", help="L2-normalize before reduction")
    p.add_argument(
        "--perplexity", type=float, help="t-SNE only, inferred from sample count by default"
    )
    p.add_argument("--max-iter", type=int, default=1000)
    p.add_argument(
        "--pca-dim", type=int, default=50, help="Initial PCA before t-SNE/UMAP, 0 disables"
    )
    p.add_argument("--n-neighbors", type=_positive, default=15, help="UMAP")
    p.add_argument("--min-dist", type=float, default=0.1, help="UMAP")


def _report(p):
    _projection(p)
    p.add_argument("--formats", choices=FORMATS, nargs="+", default=["png", "svg", "html"])
    p.add_argument("--dpi", type=_positive, default=240)
    p.add_argument("--point-size", type=float)


def _source(p, *, image=False):
    from .features import POOLS

    p.add_argument("--model", default="resnet50" if image else None, required=not image)
    p.add_argument("--data", "--data-path", type=Path, required=not image)
    p.add_argument("--layer", help="Dotted path in model.named_modules()")
    p.add_argument("--pool", choices=POOLS, help="Override layout-aware pooling")
    p.add_argument("--device", default="auto", help="auto, cpu, cuda[:index] or mps")
    p.add_argument("--batch-size", type=_positive, default=32 if image else 16)
    p.add_argument("--limit", type=_positive, help="Uniform sample without replacement")
    p.add_argument("--features-only", "--no-visualization", action="store_true")
    _report(p)


def _parser():
    p = argparse.ArgumentParser(prog="reprscope", description="Explore PyTorch representations")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("models", help="List torchvision model, layer and pooling presets")
    layers = sub.add_parser("layers", help="Print named modules without downloading weights")
    layers.add_argument("model")
    demo = sub.add_parser("demo", help="Train and visualize a small CNN or ViT offline")
    demo.add_argument("--architecture", choices=("cnn", "vit"), default="cnn")
    _report(demo)
    images = sub.add_parser("images", help="ImageFolder or CIFAR with torchvision/timm")
    _source(images, image=True)
    images.add_argument("--dataset", choices=["folder", "cifar10", "cifar100"], default="folder")
    images.add_argument("--split", choices=["train", "val", "test"], default="test")
    images.add_argument("--workers", type=int, default=0)
    images.add_argument("--download", action="store_true", help="Allow CIFAR download")
    weights = images.add_mutually_exclusive_group()
    weights.add_argument("--checkpoint", "--model-path", type=Path)
    weights.add_argument("--random-init", action="store_true", help="Skip pretrained weights")
    images.add_argument("--config", type=Path, help="Image experiment YAML")
    images.add_argument("--output-path", type=Path, help="Legacy single figure file")
    text = sub.add_parser("text", help="CSV of text,label,id with a Hugging Face encoder")
    _source(text)
    text.add_argument("--max-length", type=_positive, default=256)
    dit = sub.add_parser("dit", help="Diffusers DiT on prepared .npz latents")
    _source(dit)
    dit.add_argument("--subfolder", help="E.g. transformer for a Diffusers pipeline repository")
    cached = sub.add_parser("project", help="Project existing features without model inference")
    cached.add_argument("archive", type=Path)
    _report(cached)
    pair = sub.add_parser(
        "compare", help="Align two archives by sample ID and compare neighborhoods"
    )
    pair.add_argument("left", type=Path)
    pair.add_argument("right", type=Path)
    pair.add_argument("--names", nargs=2, default=["A", "B"])
    pair.add_argument("-k", type=_positive, default=10)
    _projection(pair)
    return p, images


def _config(path):
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("Expected a mapping in image configuration")
    keys = {
        "model": dict(
            architecture="model", pretrained_path="checkpoint", extract_layer="layer", pool="pool"
        ),
        "data": dict(
            dataset="dataset",
            data_root="data",
            batch_size="batch_size",
            num_workers="workers",
            split="split",
            limit="limit",
            download="download",
        ),
        "system": dict(device="device", seed="seed"),
        "tsne": dict(perplexity="perplexity", n_iter="max_iter", random_state="seed"),
        "projection": {
            k: k
            for k in (
                "method",
                "perplexity",
                "max_iter",
                "pca_dim",
                "normalize",
                "n_neighbors",
                "min_dist",
            )
        },
        "visualization": dict(title="title", dpi="dpi", point_size="point_size", formats="formats"),
        "output": dict(
            directory="out",
            visualization_path="output_path",
            features_path="feature_path",
            save_features="save_features",
        ),
    }
    defaults = {}
    for section, aliases in keys.items():
        if not isinstance(config.get(section, {}), dict):
            raise ValueError(f"Configuration section {section} must be a mapping")
        for key, value in config.get(section, {}).items():
            if key in aliases and value is not None:
                defaults[aliases[key]] = value
    if config.get("model", {}).get("pretrained") is False and not defaults.get("checkpoint"):
        defaults["random_init"] = True
    if "seed" in config.get("system", {}):
        defaults["seed"] = config["system"]["seed"]
    if "out" in defaults:
        defaults["out"] = Path(defaults["out"])
    return defaults


def _inputs(args):
    from .sources import dit_batches, image_loader, text_batches

    common = dict(batch_size=args.batch_size, limit=args.limit, seed=args.seed)
    metadata = dict(
        model=Path(args.model).name if Path(args.model).exists() else args.model,
        batch_size=args.batch_size,
        limit=args.limit,
        sampling_seed=args.seed,
    )
    if args.command == "images":
        from .vision import load_vision

        if args.data is None:
            raise ValueError("Pass --data with the image folder or CIFAR root")
        if not args.data.is_dir() and not (args.download and args.dataset != "folder"):
            raise ValueError(f"Dataset directory does not exist: {args.data}")
        model, transform, layer, pool = load_vision(
            args.model, pretrained=not args.random_init, checkpoint=args.checkpoint
        )
        batches = image_loader(
            args.data,
            transform,
            dataset=args.dataset,
            split=args.split,
            workers=args.workers,
            download=args.download,
            **common,
        )
        weights = (
            args.checkpoint.name
            if args.checkpoint
            else ("random" if args.random_init else "default")
        )
        metadata.update(dataset=args.dataset, weights=weights, transform=str(transform))
        if args.dataset != "folder":
            metadata["split"] = "test" if args.split == "val" else args.split
    elif args.command == "text":
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ImportError("Install the text extra with pip install '.[text]'") from exc
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModel.from_pretrained(args.model)
        batches = text_batches(args.data, tokenizer, max_length=args.max_length, **common)
        layer, pool = "", "mean"
        metadata.update(max_length=args.max_length, adapter="AutoModel")
    else:
        try:
            from diffusers import DiTTransformer2DModel
        except ImportError as exc:
            raise ImportError("Install the DiT extra with pip install '.[dit]'") from exc
        kwargs = {"subfolder": args.subfolder} if args.subfolder else {}
        model = DiTTransformer2DModel.from_pretrained(args.model, **kwargs)
        layer, pool = f"transformer_blocks.{len(model.transformer_blocks) - 1}", "mean"
        batches = dit_batches(args.data, **common)
        metadata.update(adapter="DiTTransformer2DModel", subfolder=args.subfolder)
    if args.layer is not None and args.layer != layer:
        layer, pool = args.layer, "auto"
    return model, batches, layer, args.pool or pool, metadata


def _run(args):
    if args.command in ("models", "layers"):
        from .vision import VISION_MODELS, load_vision

        if args.command == "models":
            for name, (layer, pool) in VISION_MODELS.items():
                print(f"{name:25} {layer:20} {pool}")
        else:
            model, _, default, _ = load_vision(args.model, pretrained=False)
            for name, module in model.named_modules():
                print("*" if name == default else " ", name or "<output>", type(module).__name__)
        return
    options = dict(
        method=args.method,
        seed=args.seed,
        normalize=args.normalize,
        max_iter=args.max_iter,
        perplexity=args.perplexity,
        pca_dim=args.pca_dim or None,
        n_neighbors=args.n_neighbors,
        min_dist=args.min_dist,
    )
    if args.command == "compare":
        score = compare(
            FeatureSet.load(args.left),
            FeatureSet.load(args.right),
            args.out,
            names=args.names,
            title=args.title or "Representation comparison",
            k=args.k,
            **options,
        )
        print(f"Mean neighbor overlap {score:.2%}  ·  {args.out}")
        return
    if args.command == "project":
        data = FeatureSet.load(args.archive)
    elif args.command == "demo":
        from .demo import digits_demo

        data = digits_demo(args.seed, args.architecture)
        args.title = args.title or f"Handwritten digits  /  {data.metadata['model']}"
    else:
        import torch

        from .extraction import extract

        torch.manual_seed(args.seed)
        model, batches, layer, pool, meta = _inputs(args)
        data = extract(model, batches, layer=layer, pool=pool, device=args.device)
        data.metadata.update(meta)
        if getattr(args, "feature_path", None) and (args.features_only or args.save_features):
            data.save(args.feature_path)
        if args.features_only:
            path = getattr(args, "feature_path", None) or args.out / "features.npz"
            if not getattr(args, "feature_path", None):
                data.save(path)
            print(f"Saved {data.features.shape} features to {path}")
            return
    path = getattr(args, "output_path", None)
    if path is not None:
        from shutil import copyfile

        ext = path.suffix.lower().lstrip(".")
        ext = "jpg" if ext == "jpeg" else ext
        if ext not in ("jpg", "png", "pdf", "svg"):
            raise ValueError("Use --output-path with .jpg, .png, .pdf or .svg")
        args.formats = [ext]
        args.out = path.parent / (path.stem + "_run")
    visualize(
        data,
        args.out,
        title=args.title,
        formats=args.formats,
        dpi=args.dpi,
        point_size=args.point_size,
        save_features=args.command != "project"
        and getattr(args, "save_features", True)
        and not getattr(args, "feature_path", None),
        **options,
    )
    if path is not None:
        copyfile(args.out / f"embedding.{ext}", path)
    print(f"{data.features.shape[0]} samples × {data.features.shape[1]} features  ·  {args.out}")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser, images = _parser()
    images.set_defaults(save_features=True)
    try:
        if argv[:1] == ["images"]:
            pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
            pre.add_argument("--config", type=Path)
            config = pre.parse_known_args(argv[1:])[0].config
            if config is not None:
                defaults = _config(config)
                if "--random-init" in argv[1:]:
                    defaults.pop("checkpoint", None)
                images.set_defaults(**defaults)
        _run(parser.parse_args(argv))
    except (OSError, ValueError, RuntimeError, ImportError, yaml.YAMLError) as exc:
        parser.error(str(exc))


def legacy_main():
    args = sys.argv[1:]
    default = Path("config/default_config.yaml")
    if not any(s.split("=")[0] == "--config" for s in args) and default.is_file():
        args = ["--config", str(default), *args]
    main(["images", *args])
