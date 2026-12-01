# NovelView

NovelView 从单张 RGB 照片和一段相机轨迹生成新视角。项目源于《深度学习》课程的单图新视角生成实验，保留已核验的 CPU 推理实现和本地复现入口。展示的相机运动适合小幅室内视差。

## 本地运行

使用 Python 3.12 及以上，并从此目录运行以下命令。已有相同版本的 Python 环境可直接复用。

```powershell
python -m pip install -r requirements.txt
python -B -m novel_view --image examples/tum-rpy/source.png --camera examples/tum-rpy/camera.json --output outputs/tum-rpy
```

`outputs/tum-rpy/` 包含 24 张独立 PNG 帧、动画 `demo.gif`、缩放后的 `source.png` 和 `manifest.json`。清单记录相机内参、相对位姿、输入文件与模型的 SHA-256、帧顺序及当前 CPU 耗时。再次运行时可指向另一个空输出目录。

模型权重在本机已置于 `novel_view/model/depth_weights.pth`，本地 Git 忽略此文件。新安装可以将官方 Hypersim Small 权重重命名为 `depth_weights.pth` 并放到同一目录，或用 `--model-dir`（也可设环境变量 `NOVELVIEW_MODEL_DIR`）指向同时包含 `model.pt` 和权重的冻结目录。CLI 校验文件 SHA-256，加载后整条推理链可离线运行。[官方权重](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small/resolve/3bc65d4e14a6786a61acec16453c50e12bf5f338/depth_anything_v2_metric_hypersim_vits.pth)

| 文件 | SHA-256 |
|---|---|
| `model.pt` | `fa7ffbca306701930b7bc5b13df451bede2f7aef0cb4ca3e4487e583d90e1475` |
| `depth_weights.pth`（99,222,290 字节） | `b782898d8a3e8be1f639de33837ed85e9b4b73e40f8f5e5cd99067588d722545` |

## 相机输入与运行方式

- `--image` 指向本机 RGB 照片。程序将图像双线性缩放至 160×120。
- `--camera` 指向 JSON。请按 160×120 像素尺寸提供 `source_intrinsics` 和 `target_intrinsics`，形状为 3×3。目标内参也可按位姿分别提供。
- `target_from_source` 可为一个 4×4 刚体变换，也可为它们组成的数组。它把源相机坐标系中的点变换到目标相机坐标系，平移以米计。单个变换只输出一张新视角图片。
- 默认使用 1 个 CPU 线程。每张源图只估计一次深度，随后按相机轨迹批量调用冻结的投影与填补逻辑。该尺度在室内课程数据上拟合，视野外区域使用边界延拓，平移较大时可能出现条带。

## 源码、样例与网站入口

- [novel_view/__main__.py](novel_view/__main__.py) 读取图像和相机轨迹，调用模型并导出生成帧与清单。
- [novel_view/model/](novel_view/model/) 保留冻结的深度预处理、遮挡投影、平面边界延拓和加载代码。第三方文件保留固定版本和许可。[Depth Anything V2 来源与许可](novel_view/model/vendor_depth_anything_v2/SOURCE.md)
- [examples/tum-rpy/](examples/tum-rpy/) 保留 TUM RGB-D Freiburg 1 RPY 的一张公开样例。源图为帧 `1305031229.966160.png` 的 160×120 缩放图。相机文件中的 24 帧是固定演示轨迹。[TUM RGB-D 数据集与许可](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)
- AlvenX 官网的本地集成入口为 `/#demos` 中的 `/demos/novel-view/`。网页所需素材可从导出目录取用，其中逐帧 PNG 与清单用于查看实测生成结果。

## 本地验收

2026-12-01 在 Windows、Python 3.13.5、PyTorch 2.14.1+cu130 上以单线程 CPU 执行上述入口。模型加载耗时 0.620 秒，包含一次深度估计的 24 帧生成耗时 1.663 秒。24 张 PNG、GIF 帧数及相机矩阵一一对应，零位姿第一帧和源图像素一致。另在禁用 Python 出站套接字的进程中复现单帧，结果与多帧运行的同一姿态逐像素一致。无效刚体变换被拒绝。此处耗时为该单图轨迹的记录。
