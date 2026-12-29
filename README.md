<p align="center">
  <img src="docs/assets/alvenx-wordmark.svg" width="320" alt="AlvenX">
  <br>
  <sub>SINGLE-IMAGE NOVEL VIEWS</sub>
</p>

# NovelView P12

从一张室内照片生成新视角。试着把相机移到显示器旁边，观察桌面上刚露出来的部分。P12 能定位到已学习的房间时，会投影三维高斯场来补充遮挡处的颜色。定位不可靠时，模型保留 P11 的单图预测。

**[打开交互演示](https://alvenx.com/demos/novel-view/p12/) · [离线演示 ZIP](https://github.com/AlbertXXuu/NovelView/releases/download/p12-demo/NovelView-P12-demo.zip) · [下载模型](https://github.com/AlbertXXuu/NovelView/releases/tag/p12-v1.0.0) · [技术与实验](docs/p12/) · [实测数据](docs/p12/results.json)**

| 一张输入照片 · Source | P12 生成的 40 个视角 · Novel views |
|:---:|:---:|
| <img src="docs/p12/source.png" width="320" alt="输入照片中的双屏办公桌"> | <img src="docs/p12/desk.gif" width="320" alt="相机移动时，近处显示器相对远处墙面产生位移"> |

**NovelView** generates 160 × 120 views from a single RGB image, intrinsics and relative poses. It combines monocular depth, image reprojection and a learned Gaussian field for a known scene. When alignment is unreliable it falls back to the previous predictor. [Explore the 3D scene](https://alvenx.com/demos/novel-view/p12/) to inspect precomputed predictions, or run the PyTorch model locally on CPU.

## 本地预测 · CPU quickstart

使用 Python 3.12 或更高版本，推荐在独立虚拟环境中运行。下列命令先下载并校验 4 个权重包（约 115 MB），再生成一个桌面视角。已安装并校验的权重可以离线使用。

Run in a fresh Python 3.12+ environment. The installer verifies the archive and file hashes before installing 23 files in `weights/p12/`. The desk example exercises the Gaussian branch.

```bash
git clone https://github.com/AlbertXXuu/NovelView.git
cd NovelView
python -m pip install -r requirements-p12.txt
python -m novel_view.p12.weights
python -m novel_view.p12 --image docs/p12/source.png --camera examples/p12/desk.json --output outputs/desk
```

打开 `outputs/desk/frames/frame-000.png` 查看结果。接下来用默认样图和 [24 个相机位姿](docs/p12/camera.json) 生成一段动画。每次使用新输出目录。

The next command renders the [24-frame example](docs/p12/trajectory.gif). Each run needs a new output directory. Open `outputs/trajectory/demo.gif` for playback or use the lossless PNGs in `frames/` for comparisons. The manifest records camera matrices, input hashes, pose order and timing.

```bash
python -m novel_view.p12 --output outputs/trajectory
```

- **自己的照片 / Custom views** — 用 `--image photo.png --camera camera.json` 指定输入。图像将缩放到 160 × 120。按[单帧示例](examples/p12/one.json)填写缩放后的 3 × 3 内参和 4 × 4 源到目标相机变换，平移单位为米。建议先试小幅移动。Use intrinsics for the resized image and a rigid source-to-target transform in metres.
- **离线安装 / Offline install** — 将[发布页](https://github.com/AlbertXXuu/NovelView/releases/tag/p12-v1.0.0)上的四个 `p12-*.zip` 放到 `downloads/`，保留原文件名，执行 `python -m novel_view.p12.weights --from-dir downloads`。Use `python -m novel_view.p12.weights --check` to recheck the installed files against the [manifest](novel_view/p12/manifest.json).
- [早期基础版 / Original CPU baseline](docs/baseline.md) 使用独立的 `python -m novel_view` 入口和权重。

## 结果与适用范围 · Results

TUM RGB-D **freiburg1_xyz** 公开自测共 96 对图像。单线程 CPU，批次大小 8，分辨率 160 × 120。P12 平均每对用时 **4.6794 秒**。网页播放的是预先生成的画面。

| Model | PSNR ↑ | SSIM ↑ | MSE ↓ |
|---|---:|---:|---:|
| P11 | 20.9325 dB | 0.796645 | 0.00806764 |
| P12 · guarded | **21.0627 dB** | 0.795571 | **0.00782940** |

P12 的均方误差下降 2.95%，SSIM 略降。已学习场景的几何信息能帮助还原被遮挡的桌面。换到陌生房间，强行使用这份几何信息可能产生重影。在另外四条序列的 64 对样本上，保护机制保留了 P11 的结果。[查看逐像素对比、消融和跨场景测试](docs/p12/)

The scores cover one public trajectory. P12 reduces mean squared error but slightly lowers SSIM. On 64 pairs from four unfamiliar sequences, the guard retained P11's predictions. See the [machine-readable results](docs/p12/results.json) for the evaluation scope.

## 场景拟合 · Scene fitting

使用发布包里的 209 个 RGB-D 训练视图重新拟合高斯场，默认 12 轮。脚本在新目录中写出 `p12.pt`，推理时用 `--refit` 指定自己的实验结果。仅重放标定时加 `--reuse-field`。

```bash
python -m novel_view.p12.train --output outputs/refit
python -m novel_view.p12 --refit outputs/refit/p12.pt --image docs/p12/source.png --camera examples/p12/desk.json --output outputs/desk-refit
```

The [fitting entry point](novel_view/p12/train.py) reuses frozen auxiliary networks and selects CUDA when available, otherwise CPU. The [research code](research/) covers additional decoder, ablation and distillation experiments. Training all stages from scratch requires external data, earlier models and intermediate caches described there.

## 署名与许可 · Credit

如果项目帮到了你，欢迎在 [GitHub 点 Star](https://github.com/AlbertXXuu/NovelView) 或[关注 AlbertXXuu](https://github.com/AlbertXXuu)。引用实验时请注明 [P12 版本](https://github.com/AlbertXXuu/NovelView/releases/tag/p12-v1.0.0)、数据集及对应的权重校验和。

**AlbertXXuu (2026). [NovelView P12](CITATION.cff), v1.0.0.** If you find this useful, consider starring the repository or [following the author](https://github.com/AlbertXXuu).

原创代码与自训练参数中的原创贡献采用 [MIT](LICENSE)。第三方模型、数据、代码及品牌素材保留各自条款。示例来自 Sturm 等人的 [TUM RGB-D Benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset#license)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用，经缩放、重投影和动画编码。[完整来源与修改说明 / Third-party notices](THIRD_PARTY.md)
