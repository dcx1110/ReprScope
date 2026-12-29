"""Use one forward pass per batch to compare two blocks of a vision model."""

import argparse

from reprscope import compare, extract_many, load_vision
from reprscope.sources import image_loader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", help="Root of a class-per-folder image dataset")
    parser.add_argument("--out", default="runs/depth")
    parser.add_argument("--random-init", action="store_true", help="Offline interface test")
    args = parser.parse_args()
    model, transform, _, _ = load_vision("vit_b_16", pretrained=not args.random_init)
    batches = image_loader(args.folder, transform, limit=1000, batch_size=8)
    layers = {"encoder.layers.encoder_layer_3": "cls", "encoder.ln": "cls"}
    maps = extract_many(model, batches, layers, device="auto")
    for name, data in maps.items():
        data.metadata.update(model="vit_b_16", weights="random" if args.random_init else "default")
        data.save(f"{args.out}/{name}.npz")
    compare(
        *maps.values(),
        args.out,
        names=["Block 4", "Final layer norm"],
        title="ViT-B/16",
        normalize=True,
    )


if __name__ == "__main__":
    main()
