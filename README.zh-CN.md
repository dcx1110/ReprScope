# ReprScope · PyTorch 特征可视化与模型对比

[English](README.md) · [简体中文](README.zh-CN.md) · [下载 v2.0.1](https://github.com/dcx1110/ReprScope/releases/tag/v2.0.1) · [模型与池化指南](docs/guide.md) · [示例代码](examples) · [MIT 开源许可](LICENSE)

**不同模型会认为哪些样本最相似？** ReprScope 可以提取 CNN、视觉与文本 Transformer、扩散 Transformer（DiT）的中间特征。选中一个样本，就能比较不同模型、网络层或扩散时间步为它找出的近邻。支持 t-SNE、PCA 和 UMAP 三种降维方法。

**免安装体验**　[下载交互示例](https://github.com/dcx1110/ReprScope/releases/download/v2.0.1/ReprScope-2.0.1-demos.zip)，解压后用浏览器打开 `comparison.html`。点击一个样本即可查看两个模型各自的近邻。所有页面都能离线使用，无需安装 Python。

![同一批手写数字的 CNN 与 ViT 特征分布](docs/assets/digits.png)

这张图来自实际训练的小型 CNN 和 ViT。两者使用相同的 1,257 张训练图和 540 张测试图。CNN 训练 10 轮，ViT 训练 25 轮。上图只展示测试集。两个模型分别在 64 维空间中为每张图找出最近的 10 张图，平均有 **44.5%** 的近邻重合。这个指标衡量局部相似性，不能据此判断准确率高低。左右两图各自拟合 t-SNE，坐标和簇的位置不能跨图直接比较。

## 安装 ReprScope

使用命令行和 Python API 时，可直接[下载 wheel 安装包](https://github.com/dcx1110/ReprScope/releases/download/v2.0.1/reprscope-2.0.1-py3-none-any.whl)。在 Python 3.10 或更高版本的环境中，进入下载目录后运行以下命令。

```bash
python -m pip install ./reprscope-2.0.1-py3-none-any.whl
reprscope demo --architecture vit --out runs/vit
```

打开 `runs/vit/explore.html` 即可查看结果。需要示例脚本、配置文件或测试代码时，可选用下方的源码安装方式。

### 从源码安装

请使用 Python 3.10 或更高版本。如果已有本地仓库，请先[更新远端地址](docs/guide.md#existing-checkouts)，再跳过前两行。Windows PowerShell 用户请用 `.venv\Scripts\Activate.ps1` 激活虚拟环境。

```bash
git clone https://github.com/dcx1110/ReprScope.git
cd ReprScope
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
reprscope --version
```

需要特定 CUDA 版本时，请在激活虚拟环境后、安装 ReprScope 前，先安装与设备匹配的 PyTorch 和 torchvision。下文命令默认从仓库根目录执行。单独安装 wheel 可使用 Python 包和 `reprscope` 命令，示例脚本、YAML 配置和 `main.py` 随源码提供。

## 先跑一个离线实验

只想看单张图时运行第一行即可。要比较两个模型，请依次运行三条命令。

```bash
reprscope demo --architecture cnn --out runs/cnn
reprscope demo --architecture vit --out runs/vit
reprscope compare runs/cnn/features.npz runs/vit/features.npz \
  --names "Small CNN" "Tiny ViT" --title "Handwritten digits" --out runs/pair
```

安装完成后，示例使用 scikit-learn 自带的手写数字数据，无需下载模型或数据集。

- 打开 `runs/pair/comparison.html`。点选样本，左右两侧会同时定位。绿色圈出共同近邻，橙色圈出仅在该模型中出现的近邻。点击 **Lowest overlap** 可以从分歧最大的样本开始检查。下方列出的近邻 ID 也可以直接点击。
- 打开 `runs/vit/explore.html`。滚轮缩放，拖动平移，在右侧筛选类别。输入 ID 查找样本，点击 **Export visible CSV** 导出视野内的数据，点击 **Run details** 查看参数。
- 两个页面都可直接在浏览器中离线使用。文件会嵌入样本 ID 和类别名称，分享前请确认这些信息可以公开。

## 用自己的图片

按类别分文件夹，例如 `images/cat/001.jpg` 和 `images/dog/002.jpg`。传入 `images` 这一层目录。每张图的相对路径就是它的 ID。默认使用预训练权重及对应的预处理，首次运行可能联网下载权重。

```bash
reprscope models
reprscope layers vit_b_16
reprscope images --model resnet50 --data images --out runs/resnet
reprscope images --model vit_b_16 --data images --out runs/vit16
reprscope images --model swin_t --data images --method pca --out runs/swin
reprscope compare runs/resnet/features.npz runs/vit16/features.npz \
  --names ResNet-50 ViT-B/16 --normalize --out runs/pair-images
```

| 目标 | 设置 |
| --- | --- |
| 查看 CNN 的中间层 | `--model resnet50 --layer layer3 --pool avg` |
| 提取 ViT 的第 6 个 block | `--model vit_b_16 --layer encoder.layers.encoder_layer_5 --pool cls` |
| 只平均 ViT 的图像 token | 对只有一个前缀 token 的 ViT 使用 `--pool patch` |
| 自定义 Swin 层 | 输出为 `[B,H,W,C]` 时选 `--pool avg_nhwc` |
| 加载本地分类权重 | `--checkpoint ./models/model.pth`，严格检查权重匹配 |
| 经 timm 加载其他图像模型 | 先安装 `python -m pip install -e '.[vision]'`，再用 `--model timm:vit_tiny_patch16_224` |
| 减少计算量 | `--limit 1000 --seed 42 --batch-size 8` |
| 仅验证网络结构，跳过预训练权重 | `--random-init`，结果不代表已训练模型 |
| 指定设备 | `--device cpu`、`mps`、`cuda:0` 或默认的 `auto` |

内置 **62 个 torchvision 预设**，包括 ResNet、ResNeXt、RegNet、EfficientNet、DenseNet、MobileNet、MNASNet、ConvNeXt、ViT 和 Swin 等系列。用 [多层示例](examples/multilayer.py) 可在每个 batch 中只运行一次模型，同时提取多个层。

## 文本 Transformer

```bash
python -m pip install -e '.[text]'
reprscope text --model bert-base-uncased --data examples/text.csv \
  --pool mean --method pca --out runs/bert
```

[示例 CSV](examples/text.csv) 用 UTF-8 编码，包含 `id,text,label`。单独查看一份数据时只需 `text` 列。比较两份数据时请提供稳定且唯一的 `id`。模型可以使用本地 Hugging Face 编码器目录。默认对最后隐藏层求均值，按 `attention_mask` 排除 padding。可改用 `cls` 取第一个 token，或 `last` 取最后一个有效 token。

## DiT 与时间步

```bash
python -m pip install -e '.[dit]'
python examples/dit_timesteps.py
```

这个离线示例用随机初始化的小型 Diffusers DiT 和合成潜变量验证代码流程。两次前向计算使用相同的初始潜变量、类别和噪声，仅改变时间步。打开 `runs/dit-time/joint/explore.html` 查看把两组向量放在一起拟合的 PCA，打开 `runs/dit-time/comparison.html` 查看各自的近邻关系。

如果已有按训练配置缩放的干净潜变量，在 `clean.npz` 中提供 `x0[N,C,H,W]`、`class_labels[N]` 和 `ids[N]`。使用含 `transformer/` 和兼容 DDPM 前向加噪的 `scheduler/` 的本地 Diffusers 模型目录。

```bash
python examples/dit_timesteps.py --pipeline ./my-pipeline --clean clean.npz \
  --steps 50 800 --layer transformer_blocks.3 --out runs/noise
```

如果已经有带噪潜变量，直接使用下面的命令。

```bash
reprscope dit --model ./my-pipeline --subfolder transformer --data noisy.npz \
  --pool mean --out runs/dit
```

`noisy.npz` 必须包含浮点 `latents[N,C,H,W]`、整数 `timesteps[N]` 和 `class_labels[N]`。可附加 `ids` 与着色用的 `labels`。默认取最后一个 Transformer block 的 token 均值。把条件标签作为图例时，聚类可能受条件输入影响。该命令针对 Diffusers 的 `DiTTransformer2DModel`。原版 `model(x,t,y)` 的接入方式见 [DiT 接口](docs/guide.md#diffusion-transformers)。

## 接入自己的模型

```python
from reprscope import extract, visualize

# loader 每批返回 (inputs, labels, sample_ids)
data = extract(model, loader, layer="blocks.5", pool="mean", device="auto")
xy = visualize(data, "runs/block-5", method="tsne", normalize=True)
```

如果已有形状为 `[样本数, 特征维度]` 的特征矩阵，可直接用 `FeatureSet(features, labels, ids)` 创建数据对象。多输入模型使用 `Batch((x, t, y), labels, ids)` 或 `Batch({"input_ids": x, "attention_mask": mask}, labels, ids)`。复杂输出使用 `select=` 指定字典键、元组索引或函数。用 `from reprscope import Batch, FeatureSet` 导入这两个类。

## 复用特征与导出

```bash
reprscope project runs/cnn/features.npz --method pca --formats png pdf html --out runs/pca
python -m pip install -e '.[umap]'
reprscope project runs/cnn/features.npz --method umap --n-neighbors 20 --out runs/umap
```

每次实验请指定独立的 `--out` 目录。同名文件会覆盖。图像、文本和 DiT 命令加 `--features-only` 可跳过降维。再次投影时无需运行模型。

| 文件 | 内容 |
| --- | --- |
| `features.npz` | 降维前的原始特征、标签、ID 与提取参数 |
| `embedding.csv` | 样本 ID、类别和二维坐标 |
| `embedding.png`、`embedding.svg` | 同配色静态图，也可导出 PDF、JPG |
| `explore.html` | 独立交互图 |
| `run.json` | 模型、层、池化、降维参数、颜色与库版本 |
| `comparison.*` | 联动页面、静态图、逐样本近邻重合率和汇总数据 |

默认 t-SNE 会根据样本数设置 perplexity。若自行设置，需满足 `0 < perplexity < N`。大数据集可先随机抽样并用 PCA 预览。对比时两份数据必须有相同的样本 ID 集合和一致的标签。特征维度可以不同。

## 用配置文件对比图像模型

在 [YAML 配置文件](config/default_config.yaml) 中设置模型、数据集、批量大小和降维方法。命令行参数优先，同一份配置可以用于多个模型。下面的命令在 CIFAR-10 中选取相同的 500 张图，分别提取 ResNet-50 和 ViT 的特征，然后按样本 ID 对齐比较。

```bash
reprscope images --config config/default_config.yaml --model resnet50 --download --limit 500 --out runs/cnn-cifar
reprscope images --config config/default_config.yaml --model vit_b_16 --limit 500 --out runs/vit-cifar
reprscope compare runs/cnn-cifar/features.npz runs/vit-cifar/features.npz --names ResNet-50 ViT-B/16 --out runs/cifar-pair
```

从仓库根目录运行 `python main.py` 可以查看全部命令。例如，`python main.py demo --architecture vit` 会运行离线 ViT 实验。已有本地仓库的用户可以用 `git remote set-url origin https://github.com/dcx1110/ReprScope.git` 更新远端地址。

## 开发验证

```bash
python -m pip install -e '.[dev,vision,text,dit,umap]'
python -m pytest -q
ruff check .
python -m build
```

未安装的可选后端会跳过对应测试。测试使用本地模型结构，运行时无需下载预训练权重。

仓库提供 [GitHub Actions 测试模板](docs/ci/tests.yml)，分别在 Python 3.10 和 3.13 上运行基础测试和扩展测试。模板放在 `docs/ci/` 下，默认不自动运行。具有工作流权限的维护者可将其复制到 `.github/workflows/tests.yml` 并提交，以便在推送和拉取请求时自动检查。
