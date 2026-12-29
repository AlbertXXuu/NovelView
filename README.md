<p align="center">
  <img src="docs/assets/alvenx-wordmark.svg" width="320" alt="AlvenX">
  <br>
  <sub>SINGLE-IMAGE NOVEL VIEWS</sub>
</p>

# NovelView

NovelView 从一张室内照片和相机轨迹生成新视角。拖动右侧画面，观察显示器相对墙面的移动。切到三维场景后，沿相机轨迹查看被遮挡的桌面怎样露出来。

**[打开 P12 交互演示](https://alvenx.com/demos/novel-view/p12/)　·　[下载离线演示](https://github.com/AlbertXXuu/NovelView/releases/download/p12-demo/NovelView-P12-demo.zip)　·　[技术与实验](docs/p12/)　·　[实测数据](docs/p12/results.json)**

| 输入照片 | P12 生成的 40 个视角 |
|:---:|:---:|
| <img src="docs/p12/source.png" width="320" alt="一张双屏办公桌的输入照片"> | <img src="docs/p12/desk.gif" width="320" alt="新视角中近处的显示器相对远处墙面发生位移"> |

**P12 保护版**在 TUM RGB-D 的一条公开轨迹上测试了 96 对图像，PSNR 为 **21.0627 dB**，SSIM 为 **0.795571**，单线程 CPU 平均每对 **4.6794 秒**。网页展示预先生成的帧和可交互的三维场景。P12 训练代码、推理实现和权重暂未发布。

**Public release scope.** [Try P12](https://alvenx.com/demos/novel-view/p12/) or [download the offline viewer](https://github.com/AlbertXXuu/NovelView/releases/download/p12-demo/NovelView-P12-demo.zip). The viewer replays precomputed predictions and lets you rotate the 3D scene. P12 code and weights are currently private. The CPU instructions below run the earlier baseline.

[基础版本地运行](#基础版本地运行) · [English CPU setup](#english-cpu-setup) · [许可与署名](#许可与署名)

## 基础版本地运行

下面的命令运行仓库已公开的基础版。P12 的评测数字只适用于上方演示对应的模型。

使用 Python 3.12 或更新版本。以下命令在仓库根目录的 Windows PowerShell 中按顺序运行。先确认 `python --version` 指向符合要求的解释器，再创建虚拟环境并安装依赖。

```powershell
python --version
python -m venv .venv
$novelPython = '.\.venv\Scripts\python.exe'
& $novelPython -m pip install -r requirements.txt
```

下载官方 Hypersim Small 权重到临时位置，校验 SHA-256 后再放入模型目录。

```powershell
$weightUrl = 'https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small/resolve/3bc65d4e14a6786a61acec16453c50e12bf5f338/depth_anything_v2_metric_hypersim_vits.pth'
$temporaryWeight = 'outputs/weights/depth_weights.pth'
$expectedHash = 'b782898d8a3e8be1f639de33837ed85e9b4b73e40f8f5e5cd99067588d722545'

New-Item -ItemType Directory -Force (Split-Path -Parent $temporaryWeight) | Out-Null
curl.exe --fail --location --output $temporaryWeight $weightUrl
if ($LASTEXITCODE -ne 0) { throw '权重下载失败。' }
if ((Get-FileHash -LiteralPath $temporaryWeight -Algorithm SHA256).Hash -ine $expectedHash) {
    throw '权重的 SHA-256 与固定版本不符。'
}
Move-Item -LiteralPath $temporaryWeight -Destination 'novel_view/model/depth_weights.pth' -ErrorAction Stop
```

安装依赖后，如已放置通过校验的权重，可跳过下载步骤。另可使用 `--model-dir` 或环境变量 `NOVELVIEW_MODEL_DIR`，指向同时包含 `model.pt` 和 `depth_weights.pth` 的目录。CLI 会再次校验两份文件，随后可离线推理。

```powershell
& $novelPython -B -m novel_view --image examples/tum-rpy/source.png --camera examples/tum-rpy/camera.json --output outputs/tum-rpy
```

`outputs/tum-rpy/` 包含 24 张独立 PNG 帧、动画 `demo.gif`、缩放后的 `source.png` 和 `manifest.json`。清单记录相机内参、相对位姿、输入文件与模型的 SHA-256、帧顺序及当前 CPU 耗时。再次运行时可指向另一个空输出目录。

| 文件 | SHA-256 |
|---|---|
| `model.pt` | `fa7ffbca306701930b7bc5b13df451bede2f7aef0cb4ca3e4487e583d90e1475` |
| `depth_weights.pth`（99,222,290 字节） | `b782898d8a3e8be1f639de33837ed85e9b4b73e40f8f5e5cd99067588d722545` |

## English CPU setup

NovelView renders new views from one RGB image and a camera path. The bundled sample is a CPU reproduction of a coursework experiment and uses small indoor camera motion.

From the repository root in Windows PowerShell, use Python 3.12 or newer. Install the dependencies, then download the pinned upstream Hypersim Small weights. Check the SHA-256 before moving the file into the model directory. If the verified weights already exist there, skip the download and move steps.

```powershell
python --version
python -m venv .venv
$novelPython = '.\.venv\Scripts\python.exe'
& $novelPython -m pip install -r requirements.txt

$weightUrl = 'https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small/resolve/3bc65d4e14a6786a61acec16453c50e12bf5f338/depth_anything_v2_metric_hypersim_vits.pth'
$temporaryWeight = 'outputs/weights/depth_weights.pth'
$expectedHash = 'b782898d8a3e8be1f639de33837ed85e9b4b73e40f8f5e5cd99067588d722545'
New-Item -ItemType Directory -Force (Split-Path -Parent $temporaryWeight) | Out-Null
curl.exe --fail --location --output $temporaryWeight $weightUrl
if ($LASTEXITCODE -ne 0) { throw 'Weight download failed.' }
if ((Get-FileHash -LiteralPath $temporaryWeight -Algorithm SHA256).Hash -ine $expectedHash) {
    throw 'The downloaded weights do not match the pinned SHA-256.'
}
Move-Item -LiteralPath $temporaryWeight -Destination 'novel_view/model/depth_weights.pth' -ErrorAction Stop
```

Run the bundled trajectory. The CLI verifies both model files before running inference on one CPU thread by default.

```powershell
& $novelPython -B -m novel_view --image examples/tum-rpy/source.png --camera examples/tum-rpy/camera.json --output outputs/tum-rpy
```

The output directory contains 24 PNG frames, `demo.gif`, the resized source image, and a camera manifest. Choose a new empty output directory for another run. The source image is a resized TUM RGB-D Benchmark Freiburg 1 RPY frame, `rgb/1305031229.966160.png`, licensed under CC BY 4.0. [Dataset and license](https://cvg.cit.tum.de/data/datasets/rgbd-dataset#license) · [Depth Anything V2 attribution](novel_view/model/vendor_depth_anything_v2/SOURCE.md) · [Browser replay](https://alvenx.com/demos/novel-view/)

## 基础版相机输入与运行方式

- `--image` 指向本机 RGB 照片。程序将图像双线性缩放至 160×120。
- `--camera` 指向 JSON。请按 160×120 像素尺寸提供 `source_intrinsics` 和 `target_intrinsics`，形状为 3×3。目标内参也可按位姿分别提供。
- `target_from_source` 可为一个 4×4 刚体变换，也可为它们组成的数组。它把源相机坐标系中的点变换到目标相机坐标系，平移以米计。单个变换只输出一张新视角图片。
- 默认使用 1 个 CPU 线程。每张源图只估计一次深度，随后按相机轨迹批量调用冻结的投影与填补逻辑。该尺度在室内课程数据上拟合，视野外区域使用边界延拓，平移较大时可能出现条带。

## 源码、样例与网站入口

- [novel_view/__main__.py](novel_view/__main__.py) 读取图像和相机轨迹，调用模型并导出生成帧与清单。
- [novel_view/model/](novel_view/model/) 保留冻结的深度预处理、遮挡投影、平面边界延拓和加载代码。第三方文件保留固定版本和许可。[Depth Anything V2 来源与许可](novel_view/model/vendor_depth_anything_v2/SOURCE.md)
- [examples/tum-rpy/](examples/tum-rpy/) 的样图取自 TUM RGB-D Benchmark 的 Freiburg 1 RPY 序列，由 `rgb/1305031229.966160.png` 从 640×480 双线性缩放至 160×120。随附相机文件记录本项目的 24 帧演示轨迹。原图采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可。[TUM RGB-D 数据集及授权](https://cvg.cit.tum.de/data/datasets/rgbd-dataset#license)
  数据集论文为 Jürgen Sturm、Nikolas Engelhard、Felix Endres、Wolfram Burgard 和 Daniel Cremers，[*A Benchmark for the Evaluation of RGB-D SLAM Systems*](https://doi.org/10.1109/IROS.2012.6385773)，IROS 2012。
- [P12 网页演示](https://alvenx.com/demos/novel-view/p12/)使用独立生成的模型输出。[基础版示例](https://alvenx.com/demos/novel-view/)对应下方命令行说明。

## 早期基础版的本地验收

2026-12-01 在 Windows、Python 3.13.5、PyTorch 2.14.1+cu130 上以单线程 CPU 执行上述入口。模型加载耗时 0.620 秒，包含一次深度估计的 24 帧生成耗时 1.663 秒。24 张 PNG、GIF 帧数及相机矩阵一一对应，零位姿第一帧和源图像素一致。另在禁用 Python 出站套接字的进程中复现单帧，结果与多帧运行的同一姿态逐像素一致。无效刚体变换被拒绝。此处耗时为该单图轨迹的记录。
## 许可与署名

本仓库已发布的原创代码采用 [MIT 许可](LICENSE)。第三方代码、数据、字体、模型与品牌素材保留各自的许可和权利。TUM 图像及衍生演示的作者、数据来源与处理说明见 [P12 的动画与来源](docs/p12/README.md#动画与来源)。网页内也提供相关字体和数据声明。

The MIT license covers original code published here. Third-party software, models, images, fonts and brand assets retain their respective rights and terms. See [P12 attribution](docs/p12/README.md#动画与来源) and [upstream notices](novel_view/model/vendor_depth_anything_v2/SOURCE.md).
