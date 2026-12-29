"""Image-classifier adapters with inference preprocessing and feature defaults."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch

# Each family specifies the hook path, layout-aware pooling and checkpoint head.
_FAMILIES = {
    ("avgpool", "avg", "fc"): (
        "resnet18 resnet34 resnet50 resnet101 resnet152 "
        "resnext50_32x4d resnext101_32x8d resnext101_64x4d wide_resnet50_2 wide_resnet101_2 "
        "regnet_x_400mf regnet_x_800mf regnet_x_1_6gf regnet_x_3_2gf regnet_x_8gf "
        "regnet_x_16gf regnet_x_32gf regnet_y_400mf regnet_y_800mf regnet_y_1_6gf "
        "regnet_y_3_2gf regnet_y_8gf regnet_y_16gf regnet_y_32gf regnet_y_128gf"
    ),
    ("avgpool", "avg", "classifier.1"): (
        "efficientnet_b0 efficientnet_b1 efficientnet_b2 efficientnet_b3 "
        "efficientnet_b4 efficientnet_b5 efficientnet_b6 efficientnet_b7 "
        "efficientnet_v2_s efficientnet_v2_m efficientnet_v2_l"
    ),
    ("features", "avg", "classifier"): "densenet121 densenet161 densenet169 densenet201",
    ("features", "avg", "classifier.1"): "mobilenet_v2",
    ("features", "avg", "classifier.3"): "mobilenet_v3_small mobilenet_v3_large",
    ("layers", "avg", "classifier.1"): "mnasnet0_5 mnasnet0_75 mnasnet1_0 mnasnet1_3",
    ("classifier.1", "identity", "classifier.2"): (
        "convnext_tiny convnext_small convnext_base convnext_large"
    ),
    ("encoder.ln", "cls", "heads.head"): "vit_b_16 vit_b_32 vit_l_16 vit_l_32 vit_h_14",
    ("norm", "avg_nhwc", "head"): "swin_t swin_s swin_b swin_v2_t swin_v2_s swin_v2_b",
}
_SPECS = {name: spec for spec, names in _FAMILIES.items() for name in names.split()}
VISION_MODELS = {name: spec[:2] for name, spec in sorted(_SPECS.items())}


def _read_state(path: str | Path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, Mapping):
        for key in ("state_dict", "model_state_dict", "model"):
            if isinstance(state.get(key), Mapping):
                state = state[key]
                break
    if (
        not isinstance(state, Mapping)
        or not state
        or not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items())
    ):
        raise ValueError("Expected a PyTorch state_dict of named tensors")
    if all(k.startswith("module.") for k in state):
        return {k.removeprefix("module."): v for k, v in state.items()}
    return state


def _num_classes(state, head):
    weight = state.get(f"{head}.weight")
    if weight is not None and weight.ndim >= 2:
        return weight.shape[0]
    return None


def _load_timm(name, pretrained, state):
    if not name:
        raise ValueError("Provide a model name after timm:, e.g. timm:vit_tiny_patch16_224")
    try:
        import timm
        from timm.data import create_transform, resolve_model_data_config
    except ImportError as exc:
        raise ImportError("Install the optional 'timm' package for timm: models") from exc

    # The native pooling head handles prefix/register tokens, spatial layouts, etc.
    model = timm.create_model(name, pretrained=pretrained, num_classes=0)
    if state is not None:
        head = model.pretrained_cfg.get("classifier")
        if isinstance(head, (list, tuple)):
            head = head[0] if head else None
        classes = _num_classes(state, head) if head else None
        if classes is not None:
            model.reset_classifier(classes)
        model.load_state_dict(state, strict=True)
        if classes is not None:
            model.reset_classifier(0)
    transform = create_transform(**resolve_model_data_config(model), is_training=False)
    return model.eval(), transform, "", "identity"


def load_vision(name: str, *, pretrained: bool = True, checkpoint: str | Path | None = None):
    """Return (eval model, PIL transform, hook path, pooling) for a classifier.

    A local checkpoint takes precedence over downloading weights. Use the
    default weights' input geometry and normalization even for random models.
    With custom training transforms, replace the returned transform as needed.
    """
    if name not in _SPECS and not name.startswith("timm:"):
        raise ValueError(
            f"Unknown vision model {name!r}. Choose a VISION_MODELS key or timm:<name>."
        )
    state = _read_state(checkpoint) if checkpoint is not None else None
    use_weights = pretrained and state is None
    if name.startswith("timm:"):
        return _load_timm(name[5:], use_weights, state)

    from torchvision import models

    layer, pool, head = _SPECS[name]
    weights = models.get_model_weights(name).DEFAULT
    kwargs = {}
    if state is not None:
        classes = _num_classes(state, head)
        if classes is not None:
            kwargs["num_classes"] = classes
    # SWAG ViTs use a higher native image size and fixed positional embeddings.
    if name.startswith("vit_") and not use_weights:
        kwargs["image_size"] = weights.meta["min_size"][0]
    model = models.get_model(name, weights=weights if use_weights else None, **kwargs)
    if state is not None:
        model.load_state_dict(state, strict=True)
    return model.eval(), weights.transforms(), layer, pool
