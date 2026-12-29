import numpy as np
import pytest
import torch
from torch import nn

from reprscope import compare, extract
from reprscope.sources import dit_batches


class Cond(nn.Module):
    def forward(self, x, t, y):
        return x


def test_missing_latent_ids_do_not_enable_unsafe_comparisons(tmp_path):
    path = tmp_path / "a.npz"
    np.savez(path, latents=np.ones((4, 2, 3, 3)), class_labels=np.arange(4), timesteps=np.arange(4))
    data = extract(Cond(), dit_batches(path, style="original"))
    assert data.metadata["pool"] == "avg"
    with pytest.raises(ValueError, match="explicit IDs"):
        compare(data, data, tmp_path)


def test_multiple_sequence_widths_can_be_pooled():
    data = extract(nn.Identity(), [torch.randn(5, 7, 8), torch.randn(3, 6, 8)])
    assert data.metadata["pool"] == "mean"
    assert data.features.shape == (8, 8)
