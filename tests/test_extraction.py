import numpy as np
import pytest
import torch
from torch import nn

from reprscope import Batch, extract, extract_many, pool_features


def test_one_pass_in_place_snapshot_and_training_modes():
    model = nn.Sequential(nn.Linear(3, 3), nn.ReLU(inplace=True))
    model[0].eval()
    calls = []
    model.register_forward_hook(lambda m, args, out: calls.append(1))
    x = torch.tensor([[-1.0, 2.0, -3.0], [1.0, 0.0, 0.0]])
    with torch.no_grad():
        model[0].weight.copy_(torch.eye(3))
        model[0].bias.zero_()
    result = extract_many(
        model, [(x, torch.tensor([0, 1]), ["a", "b"])], {"0": "identity", "1": "auto"}
    )
    np.testing.assert_array_equal(result["0"].features, x.numpy())
    np.testing.assert_array_equal(result["1"].features, x.relu().numpy())
    assert calls == [1] and len(model._forward_hooks) == 1
    assert not model[0]._forward_hooks and not model[1]._forward_hooks
    assert model.training and not model[0].training and model[1].training


def test_failure_does_not_leak_hooks():
    model = nn.Sequential(nn.Identity())
    with pytest.raises(ValueError, match="shape"):
        extract(model, [torch.randn(2, 4)], layer="0", pool="cls")
    assert not model[0]._forward_hooks and model.training
    with pytest.raises(ValueError, match="Unknown layer"):
        extract(model, [], layer="unknown")
    with pytest.raises(ValueError, match="No batches"):
        extract(model, [])
    with pytest.raises(ValueError, match="consistently"):
        extract(model, [torch.ones(2, 2), (torch.ones(1, 2), [2])])


def test_shared_layer_is_not_silently_overwritten():
    block = nn.Linear(2, 2)
    model = nn.Sequential(block, block)
    with pytest.raises(ValueError, match="more than once"):
        extract(model, [torch.ones(1, 2)], layer="0")
    assert not block._forward_hooks


def test_masks_and_layouts():
    x = torch.tensor([[[2.0], [4.0], [0.0]], [[0.0], [1.0], [7.0]]])
    mask = torch.tensor([[1, 1, 0], [0, 1, 1]])
    torch.testing.assert_close(pool_features(x, "last", mask), torch.tensor([[4.0], [7.0]]))
    torch.testing.assert_close(pool_features(x, "mean", mask), torch.tensor([[3.0], [4.0]]))
    torch.testing.assert_close(pool_features(x, "patch"), x[:, 1:].mean(1))
    full = torch.full((1, 512, 1), 1000, dtype=torch.float16)
    assert pool_features(full, "mean", torch.ones(1, 512)).item() == 1000
    with pytest.raises(ValueError, match="empty sequence"):
        pool_features(x, "mean", torch.zeros_like(mask))
    image = torch.randn(2, 3, 4, 5)
    torch.testing.assert_close(
        pool_features(image), pool_features(image.permute(0, 2, 3, 1), "avg_nhwc")
    )


def test_positional_kwargs_and_custom_selector():
    class Conditional(nn.Module):
        def forward(self, x, t, y):
            return {"z": (x + t[:, None] + y[:, None],)}

    x, t, y = torch.randn(3, 4), torch.arange(3), torch.ones(3)
    left = extract(Conditional(), [Batch((x, t, y))], select=lambda out: out["z"][0])
    right = extract(Conditional(), [{"x": x, "t": t, "y": y}], select=lambda out: out["z"][0])
    np.testing.assert_array_equal(left.features, right.features)
    np.testing.assert_array_equal(left.features, (x + t[:, None] + 1).numpy())


def test_native_transformer_encoder():
    model = nn.TransformerEncoder(
        nn.TransformerEncoderLayer(16, 2, dim_feedforward=32, batch_first=True), num_layers=2
    )
    x = torch.randn(5, 4, 16)
    features = extract(model, [x[:3], x[3:]], layer="layers.0", pool="mean")
    assert features.features.shape == (5, 16)
    assert features.metadata["positional_ids"]
