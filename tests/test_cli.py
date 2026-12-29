import json
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from reprscope import FeatureSet
from reprscope.cli import legacy_main, main


def images(root):
    for i in range(6):
        path = root / str(i % 2) / f"{i}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 32), (i * 35, 120, 220)).save(path)


def test_yaml_cli_override_and_original_entry(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    images(tmp_path / "images")
    (tmp_path / "saved.yaml").write_text("""
model: {architecture: resnet50, pretrained: false}
data: {dataset: folder, data_root: images, batch_size: 2}
system: {device: cpu, seed: 99}
projection: {method: pca}
output: {features_path: original.npz}
""")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--config",
            "saved.yaml",
            "--model",
            "resnet18",
            "--seed",
            "0",
            "--output-path",
            "preview.jpg",
        ],
    )
    legacy_main()
    data = FeatureSet.load("original.npz")
    assert data.features.shape == (6, 512)
    assert data.metadata["weights"] == "random"
    assert data.metadata["sampling_seed"] == 0
    assert list(data.ids) == ["0/0.png", "0/2.png", "0/4.png", "1/1.png", "1/3.png", "1/5.png"]
    assert (tmp_path / "preview.jpg").is_file()
    main(["images", "--config", "saved.yaml", "--features-only", "--limit", "3"])
    assert FeatureSet.load("original.npz").features.shape == (3, 2048)


def test_original_python_api(tmp_path):
    from src.feature_extractor import FeatureExtractor
    from src.utils import load_features, save_features

    app = FeatureExtractor(device="cpu", layer="0")
    features, labels = app.extract_features(
        torch.nn.Sequential(torch.nn.Identity()), [(torch.eye(5), torch.arange(5))]
    )
    save_features(features, labels, tmp_path / "a.npz")
    xy = app.apply_tsne(load_features(tmp_path / "a.npz")[0], n_iter=300)
    app.visualize_tsne(xy, labels, tmp_path / "a.png")
    assert xy.shape == (5, 2) and (tmp_path / "a.png").exists()


def test_dit_local_model_cli(tmp_path):
    diffusers = pytest.importorskip("diffusers")
    model = diffusers.DiTTransformer2DModel(
        num_attention_heads=2,
        attention_head_dim=12,
        num_layers=2,
        sample_size=8,
        patch_size=2,
        in_channels=4,
        out_channels=8,
    )
    model.save_pretrained(tmp_path / "local" / "transformer")
    np.savez(
        tmp_path / "x.npz",
        latents=np.random.default_rng(1).normal(size=(5, 4, 8, 8)),
        timesteps=np.arange(5),
        class_labels=[1, 2, 1, 2, 0],
    )
    main(
        [
            "dit",
            "--model",
            str(tmp_path / "local"),
            "--subfolder",
            "transformer",
            "--data",
            str(tmp_path / "x.npz"),
            "--device",
            "cpu",
            "--method",
            "pca",
            "--formats",
            "html",
            "--out",
            str(tmp_path),
        ]
    )
    data = FeatureSet.load(tmp_path / "features.npz")
    assert data.features.shape == (5, 24)
    assert data.metadata["layer"] == "transformer_blocks.1"


def test_text_local_model_cli(tmp_path):
    hf = pytest.importorskip("transformers")
    tokens = pytest.importorskip("tokenizers")
    vocab = {"[PAD]": 0, "[UNK]": 1, "a": 2, "b": 3}
    backend = tokens.Tokenizer(tokens.models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = tokens.pre_tokenizers.Whitespace()
    tokenizer = hf.PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]"
    )
    tokenizer.save_pretrained(tmp_path / "encoder")
    hf.BertModel(
        hf.BertConfig(
            hidden_size=16,
            num_attention_heads=2,
            intermediate_size=32,
            num_hidden_layers=1,
            vocab_size=4,
        )
    ).save_pretrained(tmp_path / "encoder")
    (tmp_path / "text.csv").write_text("text,label,id\na,x,01\nb b,y,02\na b,x,03\n")
    main(
        [
            "text",
            "--model",
            str(tmp_path / "encoder"),
            "--device",
            "cpu",
            "--data",
            str(tmp_path / "text.csv"),
            "--out",
            str(tmp_path),
            "--formats",
            "html",
            "--method",
            "pca",
        ]
    )
    assert FeatureSet.load(tmp_path / "features.npz").features.shape == (3, 16)
    assert json.loads((tmp_path / "run.json").read_text())["extraction"]["pool"] == "mean"
