# ReprScope · Model and pooling guide

[English quick start](../README.md) · [中文说明](../README.zh-CN.md)

The extraction contract is one row per sample. Inputs are batch-first. Each selected module must run exactly once per forward pass and produce the same number of channels across batches.

## Model adapters

| Family | Preset module | Reduction |
| --- | --- | --- |
| ResNet, ResNeXt, RegNet, EfficientNet | `avgpool` | Average spatial axes |
| MobileNet, DenseNet | `features` | Average spatial axes of the selected module |
| MNASNet | `layers` | Average spatial axes |
| ConvNeXt | `classifier.1` | Flattened, normalized features |
| torchvision ViT | `encoder.ln` | First token |
| torchvision Swin | `norm` | Mean of H and W in NHWC |
| timm classifiers | Model output with `num_classes=0` | Native pooled vector |
| BERT-style encoders | `last_hidden_state` | Mean of valid tokens |
| Diffusers DiT | Last `transformer_blocks.*` | Mean of all image tokens |

Inspect an image backbone with `reprscope layers resnet50`. The star marks the preset. In Python, inspect `dict(model.named_modules())` for any model. Set `layer=""` to read the model output. For a classifier that output often contains logits. Use the preset or a named intermediate layer to study hidden representations.

The DenseNet preset captures the feature module before the final functional ReLU. A timm model with a nonstandard head may require an explicit layer or a custom selector. The default torchvision transform follows the default weight geometry, even when loading a local state dict. For a different training recipe, pass its own preprocessing to your loader.

```python
from reprscope import extract_many, load_vision
from reprscope.sources import image_loader

model, preprocess, _, _ = load_vision("resnet50", checkpoint="models/custom.pth")
batches = image_loader("images", preprocess, batch_size=16, limit=500, seed=42)
features = extract_many(model, batches, {"layer2": "avg", "avgpool": "avg"}, device="auto")
for layer, data in features.items():
    data.save(f"runs/depth/{layer}.npz")
```

Torchvision checkpoints can be plain state dicts or dictionaries under `state_dict`, `model_state_dict` or `model`. Uniform `module.` prefixes are removed. For supported classifier heads, the number of classes comes from the saved weight. Loading is strict and uses `weights_only=True`. If a model changes the architecture or resolution, instantiate the training architecture yourself. Use only trusted files.

## Batches and selectors

A loader can yield a tensor, a dictionary of model keywords, `(inputs, labels)`, `(inputs, labels, ids)` or a `Batch`. Pass multiple positional inputs **inside** `Batch`. Dictionary values and tuple elements are moved recursively. A plain triple is interpreted as inputs, display labels and IDs.

```python
from reprscope import Batch, extract

batches = [
    Batch({"input_ids": tokens, "attention_mask": mask}, labels, ids),
]
data = extract(encoder, batches, pool="mean", select="last_hidden_state")
```

Tensor outputs work directly. For tuples the default selects element zero. For mappings it checks `last_hidden_state`, `pooler_output`, then `sample`. Pass `select=1`, `select="key"` or a function such as `select=lambda out: out.hidden_states[-2]`. Enable hidden state output on the model before selecting it. The selector applies to the output of the hooked layer. With multiple different output formats, hook modules whose individual outputs can be selected consistently.

| Pool | Expected layout | Meaning |
| --- | --- | --- |
| `auto` | 2D / 3D / 4D | Identity / token mean / spatial NCHW mean |
| `identity` | B × D | Keep each vector |
| `avg` | B × C × H × W | Spatial mean |
| `avg_nhwc` | B × H × W × C | Spatial mean |
| `cls` | B × T × D | First token, including when it is padding |
| `mean` | B × T × D | Mean of tokens allowed by the binary attention mask, otherwise all |
| `last` | B × T × D | Last valid token, including for left-padded batches |
| `patch` | B × T × D | Drop exactly one prefix token, then average |
| `flatten` | B × … | Flatten all non-batch axes, which must retain fixed size |

For ViTs with several prefix tokens, slice precisely with `select=lambda tensor: tensor[:, 5:]` and use `pool="mean"` if the model has five such tokens. For text, special tokens are retained if the mask marks them valid. For variable text lengths, masked pooling is preferable to flattening. The text command expects a tokenizer with padding support and an encoder returning hidden states. Supply a custom loader for generative models with other conventions.

`extract` uses inference mode and restores per-module training flags, removing its hooks even on errors. By default it keeps the model on its current device. Passing a device moves the model and leaves it there. The CLI defaults to CUDA, then MPS, then CPU. Use `--device cpu` if a backend lacks a required kernel. Use the ordinary, uncompiled model on one device. Sequence-first, distributed and reused-module layouts may require a wrapper.

## Diffusion Transformers

The CLI targets class-conditional **Diffusers DiTTransformer2DModel**. It inspects patch tokens inside a transformer block, before the prediction head. A class condition is a model input. The display label is independent and defaults to that condition. A visible class cluster may simply reflect conditioning.

For noise-level inputs, use a NumPy archive with no pickle objects. The model determines the channel count, spatial resolution, latent scaling, valid time range and class vocabulary.

```python
import numpy as np

np.savez_compressed(
    "noisy.npz",
    latents=x_t.detach().cpu().float().numpy(),
    timesteps=t.detach().cpu().long().numpy(),
    class_labels=y.detach().cpu().long().numpy(),
    ids=np.asarray(sample_ids, dtype=str),
    labels=np.asarray(display_labels, dtype=str),
)
```

Use a pair of archives with stable unique IDs across time steps. If storing multiple steps in the same archive, use a distinct ID per row such as `image-17@t=250`. The CLI does no VAE encoding, timestep sampling or noise addition. A raw RGB image is inappropriate for a latent-space checkpoint. For a standalone transformer directory omit `--subfolder`.

An original-style PyTorch DiT with positional `forward(x, t, y)` can reuse the same archive.

```python
from reprscope import extract, visualize
from reprscope.sources import dit_batches

batches = dit_batches("noisy.npz", style="original", batch_size=8)
data = extract(my_dit, batches, layer="blocks.3", pool="mean", device="auto")
visualize(data, "runs/original-dit", method="pca")
```

For **clean** VAE latents, see [the paired experiment](../examples/dit_timesteps.py). Provide `x0`, `class_labels` and `ids`. Use a pipeline with a DDPM-compatible forward noise schedule. The script draws one noise tensor and reuses it across both timesteps. It emits two per-step caches, a comparison of local neighborhoods and a **joint PCA fit** over concatenated vectors. Only the joint projection uses the same coordinate basis. A random-weight run validates the interface and cannot establish properties of trained DiT representations. Other backbones such as joint text/image attention models need their own input dictionaries and selectors.

## Comparisons and reproducibility

`compare` matches rows by unique ID and rejects mismatched ID sets or labels. Provide real stable IDs for both sides. Row numbers generated for unlabeled archives, text or latent inputs cannot establish identity. Reuse both the seed and the ordered dataset when subsampling. Each representation may have a different feature width.

For each sample, find its k nearest **other** samples by Euclidean distance within each original feature space. With `--normalize`, first L2-normalize each sample independently. The overlap is the number of shared IDs divided by k, averaged over samples. Ties in distance can affect the selected neighbors. The default k is 10, capped at N − 2 to avoid comparing every available neighbor. A comparison requires at least three samples. Exact nearest-neighbor search can be expensive on large inputs.

The two projections are fitted independently with matching settings. Treat t-SNE as a view of local neighborhoods. Check several seeds and perplexities before interpreting a pattern. Do not compare intercluster distances, rotations or areas between two plots. For data in a common representation space, concatenate the original features and fit one projection if a single coordinate system is needed.

- PCA requires at least two features and two rows. The figure reports the sum of the first two variance ratios.
- t-SNE defaults to `min(30, max(1, (N-1)/3))` perplexity and 1,000 iterations. Explicit perplexity must be positive and below N. Two-point plots are useful only for smoke tests.
- The optional UMAP backend requires at least three samples. Its neighbor count is capped at N − 1.
- For nonlinear methods, initial PCA runs only if the requested width is smaller than both matrix dimensions. Disable it with `--pca-dim 0` or `pca_dim=None` in Python.
- Pooled features accumulate on CPU as float32. Projection and exact neighbor search operate in memory. Use `--limit` for large datasets. Static legends show at most 14 classes, with the full palette in JSON and the full class list in the single-view HTML.
- Seeds help reproduce runs within the same environment. Record the dataset version, preprocessing, checkpoint revision and package versions. Hardware and library changes may alter results. The viewer embeds IDs, labels and the displayed metadata. CSV files prefix potentially active spreadsheet text with an apostrophe. NPZ preserves the original strings.

## Existing checkouts

If your local `origin` points to this project's earlier GitHub address, update it from your existing checkout. Run the following commands on a clean `main` branch. A fork should keep its own origin and update the upstream remote instead.

```bash
git remote set-url origin https://github.com/dcx1110/ReprScope.git
git pull --ff-only
python -m pip install -e .
reprscope --version
```

Use `reprscope`, `python -m reprscope` or, in a source checkout, `python main.py`. All three accept the same subcommands. The source script also accepts image-only flags for existing automation.

### Image configuration

The [example YAML](../config/default_config.yaml) accepts a model preset and a dataset. Paths are relative to the working directory. For example, download CIFAR-10 and cache torchvision weights before running an offline experiment.

```bash
python scripts/prepare_data.py --dataset cifar10
python scripts/download_pretrained.py --model resnet50 --output models/resnet50.pth
reprscope images --config config/default_config.yaml --checkpoint models/resnet50.pth \
  --batch-size 16 --device cpu --limit 500 --out runs/cifar
```

The `val` split aliases the CIFAR test split. For an ImageFolder, supply the split's class-folder root directly. The image adapter also accepts `tsne.perplexity`, `tsne.n_iter`, `tsne.random_state`, `output.visualization_path` and `output.features_path` from existing configurations.

### Cached features

Use `reprscope project` with numeric NPZ archives containing a `features` matrix and optional `labels`. A cache of two-dimensional plotting coordinates cannot recover the original high-dimensional vectors. Re-extract from the model in that case. Comparisons require stable, matching `ids`.
