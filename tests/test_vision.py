import sys

import pytest
import torch
from PIL import Image
from torchvision import models

from reprscope.vision import VISION_MODELS, load_vision


def test_registry_uses_existing_models_with_default_preprocessing():
    assert VISION_MODELS["resnet50"] == ("avgpool", "avg")
    for name in VISION_MODELS:
        assert callable(models.get_model_weights(name).DEFAULT.transforms())


@pytest.mark.parametrize(
    "name,pool,shape",
    [
        ("resnet18", "avg", (1, 512, 1, 1)),
        ("vit_b_32", "cls", (1, 50, 768)),
        ("swin_t", "avg_nhwc", (1, 7, 7, 768)),
        ("convnext_tiny", "identity", (1, 768)),
    ],
)
def test_default_feature_shapes(name, pool, shape):
    model, transform, layer, default_pool = load_vision(name, pretrained=False)
    assert not model.training
    assert default_pool == pool
    batch = transform(Image.new("RGB", (320, 240))).unsqueeze(0)
    shapes = []
    hook = model.get_submodule(layer).register_forward_hook(
        lambda module, inputs, result: shapes.append(tuple(result.shape))
    )
    try:
        with torch.inference_mode():
            model(batch)
    finally:
        hook.remove()
    assert shapes == [shape]


def test_local_checkpoint_takes_precedence_and_preserves_custom_head(tmp_path, monkeypatch):
    def forbid_download(*args, **kwargs):
        pytest.fail("Checkpoint loading should not require pretrained weights")

    monkeypatch.setattr("torchvision.models._api.load_state_dict_from_url", forbid_download)
    path = tmp_path / "local.pt"
    source = models.mobilenet_v3_small(num_classes=7)
    state = {"module." + k: v for k, v in source.state_dict().items()}
    torch.save({"state_dict": state, "epoch": 12}, path)
    model, _, _, _ = load_vision("mobilenet_v3_small", checkpoint=path)
    torch.testing.assert_close(model.classifier[3].weight, source.classifier[3].weight)


def test_invalid_checkpoint_is_not_partially_loaded(tmp_path):
    path = tmp_path / "incomplete.pt"
    torch.save({"unexpected": torch.ones(3)}, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        load_vision("mobilenet_v2", checkpoint=path)
    torch.save({"metadata": "no weights"}, path)
    with pytest.raises(ValueError, match="state_dict"):
        load_vision("resnet50", checkpoint=path)


def test_optional_timm_and_unknown_models(monkeypatch):
    with pytest.raises(ValueError, match="Unknown vision model"):
        load_vision("does_not_exist")
    monkeypatch.setitem(sys.modules, "timm", None)
    with pytest.raises(ImportError, match="timm"):
        load_vision("timm:vit_tiny_patch16_224", pretrained=False)


def test_timm_native_pooling_with_finetuned_classifier(tmp_path):
    timm = pytest.importorskip("timm")
    path = tmp_path / "timm.pt"
    name = "vit_tiny_patch16_224"
    source = timm.create_model(name, pretrained=False, num_classes=3)
    torch.save(source.state_dict(), path)
    model, transform, layer, pool = load_vision("timm:" + name, checkpoint=path)
    assert (layer, pool) == ("", "identity")
    batch = transform(Image.new("RGB", (320, 240))).unsqueeze(0)
    with torch.inference_mode():
        features = model(batch)
    assert features.shape == (1, 192)
    torch.testing.assert_close(features, source.eval().forward_features(batch)[:, 0])
