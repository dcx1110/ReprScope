"""Compare a DiT block at two noise levels with the same x0, noise draw and condition.

No arguments runs an offline interface demo with random weights. For real analysis
provide a Diffusers pipeline directory and clean, already scaled VAE latents.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from diffusers import DDPMScheduler, DiTTransformer2DModel

from reprscope import Batch, FeatureSet, compare, extract, visualize


def inputs(args):
    if args.pipeline is None:
        if args.clean is not None:
            raise ValueError("--clean requires --pipeline")
        model = DiTTransformer2DModel(
            sample_size=8,
            patch_size=2,
            num_attention_heads=2,
            attention_head_dim=16,
            num_layers=2,
            in_channels=4,
            out_channels=8,
        )
        x0 = torch.randn(96, 4, 8, 8)
        y = torch.arange(96) % 4
        return model, DDPMScheduler(), x0, y, np.arange(96).astype(str)
    if args.clean is None:
        raise ValueError("Provide --clean with the pipeline's scaled clean latents")
    model = DiTTransformer2DModel.from_pretrained(args.pipeline, subfolder="transformer")
    scheduler = DDPMScheduler.from_pretrained(args.pipeline, subfolder="scheduler")
    with np.load(args.clean, allow_pickle=False) as data:
        x0 = torch.as_tensor(data["x0"], dtype=torch.float32)
        y = torch.as_tensor(data["class_labels"], dtype=torch.long)
        ids = data["ids"].astype(str)
    if x0.ndim != 4 or y.shape != (len(x0),) or ids.shape != (len(x0),):
        raise ValueError("Expected x0 [N,C,H,W], class_labels [N] and unique ids [N]")
    return model, scheduler, x0, y, ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline")
    parser.add_argument("--clean", type=Path)
    parser.add_argument("--steps", type=int, nargs=2, default=[50, 800])
    parser.add_argument("--layer", help="Default is the final transformer block")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=Path("runs/dit-time"))
    args = parser.parse_args()
    torch.manual_seed(42)
    model, scheduler, x0, y, ids = inputs(args)
    if (
        len(set(args.steps)) != 2
        or not 0 <= min(args.steps) <= max(args.steps) < scheduler.config.num_train_timesteps
    ):
        parser.error("Choose two distinct steps within the scheduler training range")
    layer = args.layer or f"transformer_blocks.{len(model.transformer_blocks) - 1}"
    noise = torch.randn_like(x0, device="cpu")
    label = "DiT" if args.pipeline else "DiT interface demo (random weights)"
    results = []
    for step in args.steps:
        t = torch.full_like(y, step)
        xt = scheduler.add_noise(x0, noise, t)
        batches = (
            Batch({"hidden_states": xt[s], "timestep": t[s], "class_labels": y[s]}, y[s], ids[s])
            for s in (slice(i, i + 8) for i in range(0, len(y), 8))
        )
        data = extract(model, batches, layer=layer, pool="mean", device=args.device)
        data.metadata.update(model=label, timestep=step, seed=42, condition="class_labels")
        data.save(args.out / f"t{step}.npz")
        results.append(data)
    names = [f"t = {t}" for t in args.steps]
    compare(*results, args.out, names=names, title=label, method="pca")
    joint = FeatureSet(
        np.concatenate([d.features for d in results]),
        np.repeat(names, len(ids)),
        [f"{sid}@t={step}" for step in args.steps for sid in ids],
        {"model": label, "layer": layer, "pool": "mean", "steps": args.steps, "seed": 42},
    )
    visualize(joint, args.out / "joint", title=label, method="pca")
    print(f"Saved {label} to {args.out}")


if __name__ == "__main__":
    main()
