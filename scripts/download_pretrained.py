"""Cache a torchvision image classifier state dict for offline use."""

import argparse
from pathlib import Path

import torch
from torchvision import models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="resnet50")
    parser.add_argument("--source", choices=["imagenet", "url"], default="imagenet")
    parser.add_argument("--url")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    path = args.output or Path("models") / f"{args.model}_pretrained.pth"
    if args.source == "url":
        if not args.url or not args.url.startswith("https://"):
            parser.error("--source url requires --url https://...")
        state = torch.hub.load_state_dict_from_url(args.url, map_location="cpu", weights_only=True)
    else:
        state = models.get_model_weights(args.model).DEFAULT.get_state_dict(
            progress=True, check_hash=True
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
