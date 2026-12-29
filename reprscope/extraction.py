"""Non-invasive, single-pass PyTorch feature extraction."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from difflib import get_close_matches
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from .features import POOLS, FeatureSet, strings

Selector = str | int | Callable[[Any], Tensor] | None


@dataclass
class Batch:
    """A tensor, positional arguments or keyword arguments plus display metadata."""

    inputs: Any
    labels: Any = None
    ids: Any = None
    positional_ids: bool = False


def resolve_device(device: str | torch.device | None = "auto") -> torch.device:
    if device is None or device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(device)


def _to_device(value, device):
    if isinstance(value, Tensor):
        return value.to(device)
    if isinstance(value, Mapping):
        return {k: _to_device(v, device) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_to_device(v, device) for v in value)
    return value


def _batch(raw) -> Batch:
    if isinstance(raw, Batch):
        return raw
    if isinstance(raw, (tuple, list)) and len(raw) in (1, 2, 3):
        return Batch(*raw)
    return Batch(raw)


def _select(output, selector: Selector) -> Tensor:
    if callable(selector):
        output = selector(output)
    elif selector is not None:
        output = output[selector]
    elif isinstance(output, Mapping):
        for key in ("last_hidden_state", "pooler_output", "sample"):
            if key in output and output[key] is not None:
                output = output[key]
                break
    elif hasattr(output, "last_hidden_state"):
        output = output.last_hidden_state
    elif isinstance(output, (list, tuple)):
        output = output[0]
    if not isinstance(output, Tensor):
        raise ValueError("Expected a tensor. Pass select= with an output key, index or callable.")
    return output


def pool_features(x: Tensor, pool: str = "auto", mask: Tensor | None = None) -> Tensor:
    """Reduce batch-first activations to [B,D]. Mean/last respect binary attention masks."""
    if pool == "auto":
        pool = {2: "identity", 3: "mean", 4: "avg"}.get(x.ndim, "auto")
    if pool == "identity" and x.ndim == 2:
        return x
    if pool == "flatten" and x.ndim >= 2:
        return x.flatten(1)
    if pool in ("avg", "avg_nhwc") and x.ndim == 4:
        return x.mean(dim=(2, 3) if pool == "avg" else (1, 2))
    if pool in ("cls", "mean", "last", "patch") and x.ndim == 3 and x.size(1):
        if pool == "cls":
            return x[:, 0]
        if pool == "patch":
            if x.size(1) < 2:
                raise ValueError("patch pooling needs tokens after the first token")
            return x[:, 1:].mean(dim=1)
        if mask is None:
            return x[:, -1] if pool == "last" else x.mean(dim=1)
        if mask.shape != x.shape[:2]:
            raise ValueError("attention_mask must match [batch, tokens]")
        valid = mask.bool()
        if not valid.any(dim=1).all():
            raise ValueError("attention_mask contains an empty sequence")
        if pool == "last":
            positions = torch.arange(x.size(1), device=x.device)
            last = (valid * positions).amax(dim=1)
            return x[torch.arange(x.size(0), device=x.device), last]
        dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        return x.masked_fill(~valid.unsqueeze(-1), 0).sum(1, dtype=dtype) / valid.sum(
            1, keepdim=True
        )
    raise ValueError(f"Cannot use pool={pool!r} on shape {tuple(x.shape)}. Options: {POOLS}")


def _invoke(model, inputs):
    if isinstance(inputs, Mapping):
        return model(**inputs)
    if isinstance(inputs, (tuple, list)):
        return model(*inputs)
    return model(inputs)


def _first_tensor(inputs):
    if isinstance(inputs, Tensor) and inputs.ndim:
        return inputs
    if isinstance(inputs, Mapping):
        inputs = list(inputs.values())
    if isinstance(inputs, (list, tuple)):
        for item in inputs:
            found = _first_tensor(item)
            if found is not None:
                return found
    return None


def _array(value):
    return value.detach().cpu().numpy() if isinstance(value, Tensor) else value


def extract_many(
    model: nn.Module,
    batches: Iterable,
    layers: Mapping[str, str],
    *,
    device: str | torch.device | None = None,
    select: Selector = None,
) -> dict[str, FeatureSet]:
    """Capture multiple layers in one forward per batch. An empty path selects model output.

    With device=None the model remains in place. An explicit device moves the model
    there. Training flags and all temporary hooks are restored even on errors.
    """
    if not layers:
        raise ValueError("Specify at least one layer")
    modules = dict(model.named_modules())
    for name in layers:
        if name not in modules:
            hints = get_close_matches(name, modules, n=4, cutoff=0.3)
            raise ValueError(f"Unknown layer {name!r}. Closest paths: {hints}")
    if device is None:
        device = next(model.parameters(), next(model.buffers(), torch.empty(0))).device
    else:
        device = resolve_device(device)
        model.to(device)

    modes = [(m, m.training) for m in modules.values()]
    chunks = {name: [] for name in layers}
    captured = {}
    effective = {}
    labels, ids = [], []
    hooks = []
    signature = None
    mask = None

    def capture(name, pool):
        def hook(module, args, output):
            if name in captured:
                raise ValueError(f"Layer {name!r} ran more than once. Choose an unshared layer.")
            tensor = _select(output, select)
            if name not in effective:
                effective[name] = (
                    {2: "identity", 3: "mean", 4: "avg"}.get(tensor.ndim)
                    if pool == "auto"
                    else pool
                )
            # Snapshot here so a subsequent in-place activation cannot modify this result.
            captured[name] = (
                pool_features(tensor, pool, mask)
                .detach()
                .to(device="cpu", dtype=torch.float32, copy=True)
                .numpy()
            )

        return hook

    try:
        model.eval()
        for name, pool in layers.items():
            hooks.append(modules[name].register_forward_hook(capture(name, pool)))
        with torch.inference_mode():
            for raw in batches:
                batch = _batch(raw)
                inputs = _to_device(batch.inputs, device)
                first = _first_tensor(inputs)
                if first is None:
                    raise ValueError("Expected batch-first tensor inputs")
                n = first.shape[0]
                mask = inputs.get("attention_mask") if isinstance(inputs, Mapping) else None
                captured.clear()
                _invoke(model, inputs)
                for name, arrays in chunks.items():
                    if name not in captured:
                        raise ValueError(f"Layer {name!r} did not run on this batch")
                    if len(captured[name]) != n:
                        raise ValueError(
                            f"Batch dimension changed at {name!r}. Check layout/selector."
                        )
                    if arrays and arrays[0].shape[1] != captured[name].shape[1]:
                        raise ValueError(
                            "Feature width varies between batches. Use pooled features."
                        )
                    arrays.append(captured[name])
                current = (batch.labels is not None, batch.ids is not None, batch.positional_ids)
                if signature is not None and current != signature:
                    raise ValueError("Provide labels and IDs consistently across batches")
                signature = current
                if batch.labels is not None:
                    labels.extend(strings(_array(batch.labels), n, "labels"))
                if batch.ids is not None:
                    ids.extend(strings(_array(batch.ids), n, "ids"))
    finally:
        for handle in hooks:
            handle.remove()
        for module, training in modes:
            module.training = training
    if signature is None:
        raise ValueError("No batches supplied")
    return {
        name: FeatureSet(
            np.concatenate(arrays),
            labels or None,
            ids or None,
            dict(
                model=type(model).__name__,
                layer=name,
                pool=effective[name],
                device=str(device),
                positional_ids=signature[2],
            ),
        )
        for name, arrays in chunks.items()
    }


def extract(
    model: nn.Module,
    batches: Iterable,
    *,
    layer: str = "",
    pool: str = "auto",
    device: str | torch.device | None = None,
    select: Selector = None,
) -> FeatureSet:
    """Extract one vector per sample from a model or a named submodule."""
    return extract_many(model, batches, {layer: pool}, device=device, select=select)[layer]
