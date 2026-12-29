"""Offline numerical checks with tiny, randomly initialized model backends."""

import numpy as np
import pytest
import torch

from reprscope import Batch, extract
from reprscope.sources import dit_batches, text_batches


def test_bert_csv_matches_mean_of_nonpadding_tokens(tmp_path):
    hf = pytest.importorskip("transformers")
    tokens = pytest.importorskip("tokenizers")
    vocab = {"[PAD]": 0, "[UNK]": 1, "red": 2, "green": 3, "blue": 4}
    backend = tokens.Tokenizer(tokens.models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = tokens.pre_tokenizers.Whitespace()
    tokenizer = hf.PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]"
    )
    model = hf.BertModel(
        hf.BertConfig(
            vocab_size=len(vocab),
            hidden_size=16,
            num_attention_heads=2,
            intermediate_size=32,
            num_hidden_layers=1,
        )
    ).eval()
    path = tmp_path / "text.csv"
    path.write_text(
        "id,text,label\na,red,暖\nb,blue green blue red,冷\nc,green blue,冷\n",
        encoding="utf-8-sig",
    )
    batches = list(text_batches(path, tokenizer, batch_size=2, max_length=3))
    assert all(isinstance(batch, Batch) for batch in batches)
    assert batches[0].inputs["attention_mask"].tolist() == [[1, 0, 0], [1, 1, 1]]
    result = extract(model, batches, pool="mean")
    with torch.inference_mode():
        expected = []
        for batch in batches:
            hidden = model(**batch.inputs).last_hidden_state
            for row, mask in zip(hidden, batch.inputs["attention_mask"], strict=True):
                expected.append(row[mask.bool()].mean(dim=0))
    torch.testing.assert_close(torch.from_numpy(result.features), torch.stack(expected))
    assert result.labels.tolist() == ["暖", "冷", "冷"]
    assert result.ids.tolist() == ["a", "b", "c"]


@pytest.mark.parametrize(
    "content,match",
    [("id,body\na,red\n", "text"), ("text,label\n,warm\n", "empty"), ("text\n", "empty")],
)
def test_invalid_text_csv_fails_before_tokenization(tmp_path, content, match):
    path = tmp_path / "invalid.csv"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        list(text_batches(path, None))


@pytest.fixture
def dit_inputs():
    return {
        "latents": np.random.default_rng(7).normal(size=(3, 4, 8, 8)).astype(np.float32),
        "timesteps": np.array([20, 30, 40]),
        "class_labels": np.array([1, 0, 1]),
    }


def test_dit_block_means_match_direct_forward(tmp_path, dit_inputs):
    diffusers = pytest.importorskip("diffusers")
    model = diffusers.DiTTransformer2DModel(
        num_attention_heads=2,
        attention_head_dim=12,
        num_layers=2,
        sample_size=8,
        patch_size=2,
        in_channels=4,
        out_channels=8,
    ).eval()
    path = tmp_path / "dit.npz"
    np.savez(path, **dit_inputs, labels=["cat", "dog", "cat"], ids=["x", "y", "z"])
    result = extract(
        model, dit_batches(path, batch_size=2), layer="transformer_blocks.1", pool="mean"
    )
    hidden = []
    hook = model.transformer_blocks[1].register_forward_hook(
        lambda module, args, out: hidden.append(out.clone())
    )
    try:
        with torch.inference_mode():
            model(
                hidden_states=torch.from_numpy(dit_inputs["latents"]),
                timestep=torch.from_numpy(dit_inputs["timesteps"]),
                class_labels=torch.from_numpy(dit_inputs["class_labels"]),
            )
    finally:
        hook.remove()
    assert hidden[0].shape == (3, 16, 24)
    torch.testing.assert_close(torch.from_numpy(result.features), hidden[0].mean(dim=1))
    assert result.labels.tolist() == ["cat", "dog", "cat"]
    assert result.ids.tolist() == ["x", "y", "z"]


def test_original_dit_positional_inputs(tmp_path, dit_inputs):
    path = tmp_path / "original.npz"
    np.savez(path, **dit_inputs)
    batch = next(dit_batches(path, style="original"))
    assert isinstance(batch, Batch) and isinstance(batch.inputs, tuple)
    for actual, key in zip(batch.inputs, ("latents", "timesteps", "class_labels"), strict=True):
        torch.testing.assert_close(actual, torch.from_numpy(dit_inputs[key]))
    assert batch.labels.tolist() == ["1", "0", "1"]
    assert batch.ids.tolist() == ["0@t=20", "1@t=30", "2@t=40"]


@pytest.mark.parametrize(
    "key,value",
    [
        ("latents", np.zeros((3, 4, 8))),
        ("latents", np.full((3, 4, 8, 8), np.nan)),
        ("class_labels", None),
        ("class_labels", [1.0, 2.0, 3.0]),
        ("timesteps", [0, -1, 2]),
        ("timesteps", [0]),
        ("ids", ["a", "b"]),
    ],
)
def test_reject_invalid_dit_inputs(tmp_path, dit_inputs, key, value):
    if value is None:
        del dit_inputs[key]
    else:
        dit_inputs[key] = value
    path = tmp_path / "invalid.npz"
    np.savez(path, **dit_inputs)
    with pytest.raises(ValueError, match=key):
        list(dit_batches(path))
