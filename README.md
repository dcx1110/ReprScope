# ReprScope · PyTorch feature visualization

[English](README.md) · [简体中文](README.zh-CN.md) · [Download v2.0.1](https://github.com/dcx1110/ReprScope/releases/tag/v2.0.1) · [Model and pooling guide](docs/guide.md) · [Examples](examples) · [MIT license](LICENSE)

**Which samples does a model consider similar?** ReprScope lets you compare the neighbors of the same sample across CNNs, vision and text Transformers, and diffusion Transformers (DiT). Inspect different layers or noise levels, then explore the results with t-SNE, PCA or UMAP.

**Try it without Python.** [Download the interactive demos](https://github.com/dcx1110/ReprScope/releases/download/v2.0.1/ReprScope-2.0.1-demos.zip), unzip the archive and open `comparison.html` in a browser. Click a sample to inspect its neighbors in both models. The pages work offline.

![CNN and ViT features of the same 540 test images, colored by digit](docs/assets/digits.png)

The two maps show the same 540 held-out handwritten digits. In this run, the small CNN and tiny ViT shared **44.5%** of their ten nearest neighbors on average, measured in the original 64-dimensional feature spaces. The panels use independent t-SNE fits. Their axes and cluster positions cannot be compared directly.

## Install ReprScope

For the CLI and Python API, [download the wheel](https://github.com/dcx1110/ReprScope/releases/download/v2.0.1/reprscope-2.0.1-py3-none-any.whl). In a Python 3.10+ environment, run the following commands from the download directory.

```bash
python -m pip install ./reprscope-2.0.1-py3-none-any.whl
reprscope demo --architecture vit --out runs/vit
```

Open `runs/vit/explore.html` to inspect the result. If you also want the example scripts, configuration files and tests, use the source installation below instead.

### Install from source

Use Python 3.10 or newer. If you already have a checkout, [update its remote](docs/guide.md#existing-checkouts) and skip the first two commands. On Windows PowerShell, activate the virtual environment with `.venv\Scripts\Activate.ps1`.

```bash
git clone https://github.com/dcx1110/ReprScope.git
cd ReprScope
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
reprscope --version
```

For a specific CUDA build, install the matching PyTorch and torchvision packages in the environment before installing ReprScope. Run the commands below from the repository root. The wheel includes the Python API and the `reprscope` command. The example scripts, YAML file and `main.py` are in the source checkout.

## Try it offline

After installation, this example needs no downloads. Run the first line for one plot or all three commands for a linked comparison.

```bash
reprscope demo --architecture cnn --out runs/cnn
reprscope demo --architecture vit --out runs/vit
reprscope compare runs/cnn/features.npz runs/vit/features.npz \
  --names "Small CNN" "Tiny ViT" --title "Handwritten digits" --out runs/pair
```

Open **`runs/pair/comparison.html`** in a browser. Select a point to locate the same digit on both sides. Click **Lowest overlap** to find samples whose neighborhoods changed the most. The two networks train locally on the same 1,257 images from scikit-learn's digits dataset. The CNN trains for 10 epochs and the ViT for 25. The example illustrates representation analysis, with no claim about model superiority.

Open **`runs/vit/explore.html`** to zoom, search by ID, filter classes and export the visible subset. The HTML files work without a server or CDN.

## Choose an input

| Input | Model and default representation | Install |
| --- | --- | --- |
| Image folders, CIFAR-10/100 | 62 torchvision presets, including ResNet, ViT, Swin and ConvNeXt | Base |
| Image folders, CIFAR-10/100 | `timm:<name>` with native pre-classifier pooling | `python -m pip install -e '.[vision]'` |
| UTF-8 CSV | Hugging Face `AutoModel` encoder, masked token mean | `python -m pip install -e '.[text]'` |
| Prepared latent tensors | Diffusers `DiTTransformer2DModel`, mean over final block tokens | `python -m pip install -e '.[dit]'` |
| PyTorch batches | Named modules, tensor / tuple / dictionary outputs | Base |
| Saved feature matrix | PCA, t-SNE, optional UMAP | `python -m pip install -e '.[umap]'` for UMAP |

### Images

Point `--data` at the directory **containing class folders**, for example `images/cat/001.jpg` and `images/dog/002.jpg`. Relative paths become sample IDs. The default uses each model's pretrained weights and preprocessing. First use can download weights. Use `--checkpoint local.pth` for a matching state dict or `--random-init` to test the pipeline offline.

```bash
reprscope models
reprscope layers vit_b_16
reprscope images --data images --model resnet50 --out runs/resnet
reprscope images --data images --model vit_b_16 --out runs/vit16
reprscope images --data images --model swin_t --method pca --out runs/swin
reprscope compare runs/resnet/features.npz runs/vit16/features.npz \
  --names ResNet-50 ViT-B/16 --normalize --out runs/image-pair
```

Use `--limit 1000 --seed 42` to sample consistently across runs. Choose a new output directory for each experiment. [Compare two blocks with a single forward pass per batch](examples/multilayer.py).

To use the optional timm backend, run these commands from the checkout.

```bash
python -m pip install -e '.[vision]'
reprscope images --data images --model timm:vit_tiny_patch16_224 --out runs/timm
```

### Text Transformers

```bash
python -m pip install -e '.[text]'
reprscope text --model bert-base-uncased --data examples/text.csv \
  --pool mean --method pca --out runs/bert
```

Use a local model directory or a Hugging Face identifier. The [example CSV](examples/text.csv) has columns `id,text,label`. Only `text` is required for a single plot. Give stable IDs for comparisons. Mean and last-token pooling respect the attention mask. For BERT's first token, use `--pool cls`.

### Diffusion Transformers

```bash
# Offline interface demo with a tiny, randomly initialized DiT
python -m pip install -e '.[dit]'
python examples/dit_timesteps.py
```

Open `runs/dit-time/joint/explore.html` to inspect both noise levels on a shared PCA basis. Open `runs/dit-time/comparison.html` to inspect neighborhood changes. The random-weight demo checks the interface only. For a trained class-conditional DiT, replace the model and data paths below.

```bash
reprscope dit --model ./my-pipeline --subfolder transformer --data noisy.npz \
  --layer transformer_blocks.3 --pool mean --out runs/dit
```

The archive contains **already noised** `latents[N,C,H,W]`, integer `timesteps[N]` and `class_labels[N]`. Supply optional `ids[N]` and display `labels[N]`. [The DiT guide](docs/guide.md#diffusion-transformers) covers clean latents, paired noise levels, original `model(x,t,y)` implementations and interpretation limits.

### Your own model

```python
from reprscope import extract, visualize

# loader yields (inputs, labels, sample_ids). The layer path comes from model.named_modules().
data = extract(model, loader, layer="blocks.5", pool="mean", device="auto")
xy = visualize(data, "runs/block-5", method="tsne", normalize=True)
```

For your own matrix, start with `FeatureSet(features, labels, ids)`. For multiple layers, use `extract_many(model, loader, {"layer2": "avg", "layer4": "avg"})`. See the [API recipes](docs/guide.md) for selectors, masks and multi-input batches.

## Reuse an experiment

```bash
reprscope project runs/cnn/features.npz --method pca --formats png pdf html --out runs/pca
python -m pip install -e '.[umap]'
reprscope project runs/cnn/features.npz --method umap --n-neighbors 20 --out runs/umap
```

| Output | Contents |
| --- | --- |
| `features.npz` | Original vectors, display labels, IDs and extraction metadata. Use `--features-only` to stop here. |
| `embedding.csv` | Sample IDs, labels and the two coordinates used in every view |
| `embedding.png`, `embedding.svg` | Static exports with matched colors. Also supports PDF and JPG. |
| `explore.html` | Offline viewer with class filters, ID search and visible-point export |
| `run.json` | Model, layer, pooling, effective reduction parameters, versions and palette |
| `comparison.*` | Linked HTML, PNG, SVG, per-sample CSV and JSON summary for a pair |

HTML embeds sample IDs and labels. Review them before sharing. `project` reads a cache without copying it. The [guide](docs/guide.md) explains how neighborhood overlap is computed, how to choose pooling and what to do for large datasets.

## Configure an image experiment

Use [the example YAML](config/default_config.yaml) to choose a model, dataset, batch size and projection. Command-line arguments override the file. Run each experiment in a separate directory. These examples compare two backbones on the same sample of CIFAR-10.

```bash
reprscope images --config config/default_config.yaml --model resnet50 --download --limit 500 --out runs/cnn-cifar
reprscope images --config config/default_config.yaml --model vit_b_16 --limit 500 --out runs/vit-cifar
reprscope compare runs/cnn-cifar/features.npz runs/vit-cifar/features.npz --names ResNet-50 ViT-B/16 --out runs/cifar-pair
```

From the repository root, `python main.py` shows all commands. For example, `python main.py demo --architecture vit` runs the offline ViT experiment. See the [guide](docs/guide.md#existing-checkouts) for existing checkouts and cached features.

## Development

```bash
python -m pip install -e '.[dev,vision,text,dit,umap]'
python -m pytest -q
ruff check .
python -m build
```

Tests initialize small local models and need no remote checkpoints. Optional integrations skip when the corresponding extra is absent. For a new adapter, include the layer path, tensor layout, preprocessing and an offline test against the model's direct forward output.

The [GitHub Actions template](docs/ci/tests.yml) runs the base suite on Python 3.10 and the extended suite on Python 3.13. It is inactive in `docs/ci/`. To enable automatic checks on pushes and pull requests, a maintainer with workflow permissions can copy it to `.github/workflows/tests.yml` and commit the file.

[MIT](LICENSE) · Chenxun Deng
