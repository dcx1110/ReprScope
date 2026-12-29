"""Prepare CIFAR splits or check an existing ImageFolder dataset."""

import argparse
from pathlib import Path

from torchvision import datasets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["cifar10", "cifar100", "custom"], default="cifar10")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    root = args.data_dir
    if args.dataset == "custom":
        dataset = datasets.ImageFolder(str(root))
        print(f"{root}  ·  {len(dataset)} images in {len(dataset.classes)} folders")
        return
    if root.name != args.dataset:
        root = root / args.dataset
    dataset_class = datasets.CIFAR10 if args.dataset == "cifar10" else datasets.CIFAR100
    for split in ("train", "test"):
        dataset = dataset_class(str(root), train=split == "train", download=not args.verify_only)
        print(f"{root}  ·  {split}  ·  {len(dataset)} samples")


if __name__ == "__main__":
    main()
