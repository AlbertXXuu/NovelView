# NovelView P12　单图新视角生成

[交互演示](https://alvenx.com/demos/novel-view/p12/) · [离线演示 ZIP](https://github.com/AlbertXXuu/NovelView/releases/download/p12-demo/NovelView-P12-demo.zip) · [实测数据 JSON](results.json) · [评测摘要](metrics.txt) · [返回项目](../../)

相机移到桌边时，原图里被显示器挡住的桌面会露出来。P12 尝试从训练时见过的场景中找回这部分颜色。定位不可靠时，系统保留上一版 P11 的预测。

[P12 推理源码](../../novel_view/p12/) · [权重与校验和](https://github.com/AlbertXXuu/NovelView/releases/tag/p12-v1.0.0) · [训练与消融代码](../../research/) · [第三方来源](../../THIRD_PARTY.md)

**Reproduce a prediction.** Follow the [CPU quickstart](../../README.md) to render the desk example or the 24-pose trajectory below. The published weights also support refitting the Gaussian field and replaying the calibration. The [research notes](../../research/) list the data and intermediate caches needed for the other training stages.

## 亲手检查一个像素

1. 打开「视角回放」，选择「双屏办公桌」和「并排」。横向拖动右图，观察显示器相对墙面的位移。
2. 在「三维场景」拖动旋转，开启「相机轨迹」。下方滑块移动到第 11 帧附近，右下角会显示对应预测。这里使用量化后的展示数据。
3. 打开「像素对比」，选择「平移细节」。在第 44 对图像中，整图 PSNR 从 23.099 升到 24.256 dB。取坐标 (154, 102)，实拍红色通道为 65，P11 预测 99，P12 预测 184。这个像素的误差反而更大。
4. 选择「平移退步」看第 51 对，整图 PSNR 下降 0.638 dB。两组样本都来自开发集。整图分数按浮点预测计算，取色器展示 8 位颜色。

离线使用时解压 ZIP，用桌面 Edge 或 Chrome 打开 `NovelView-P12.html`。浏览器本地回放 5 组共 184 帧，支持三维旋转和像素对照，无需安装 Python。网页回放速度与 CPU 生成新视角的耗时分开计算。

## 公开自测

在 TUM RGB-D 的 freiburg1_xyz 轨迹上测量 96 对图像。分辨率为 160 × 120，单线程 CPU，批次大小 8。评测规则为 `single-image-view-evaluation-v2`。全部像素的均方误差用于计算 PSNR，SSIM 衡量局部结构相似性。

| 方法 | PSNR（dB） | SSIM | 均方误差 |
|---|---:|---:|---:|
| P11 | 20.932532 | 0.796645 | 0.00806764 |
| P12，全量修正 | 21.056923 | 0.795554 | 0.00783985 |
| **P12，保护版** | **21.062714** | **0.795571** | **0.00782940** |

与 P11 相比，保护版的均方误差下降 2.95%，SSIM 下降约 0.00107。桌沿等区域仍然会出现模糊或错位。这组数字反映本机公开自测，只覆盖一条轨迹。

保护版相关文件共 134,983,466 字节。模型导入与加载用时 2.713 秒，平均每对预测 4.6794 秒。环境为 Windows、Python 3.13.5、PyTorch 2.14.1+cu130，推理使用 CPU。

## 哪些改动起作用

**三维几何。** 从 209 个带深度的训练视图拟合 207,016 个三维高斯。预测时输入一张彩色照片、相机内参和相对位姿。若能对齐训练场景，模型将三维高斯投影到新视角，优先保留前方可见表面的颜色。为控制 CPU 计算量，每个投影只计算邻近九个位置的贡献。

**取色和修正。** 两路解码器分别学习常规样本与加入扰动的样本。网络在三个尺度上比较颜色、深度和可见度，横向与纵向各最多调整 1.7 个像素。两路输出取平均后，按相机运动类型融合不同频率的修正量。

**训练与验证。** 两次高斯拟合都跑了 12 轮。调小高斯和相机学习率后，训练覆盖区的 PSNR 从首轮 20.02 提高到末轮 25.55 dB。这个指标只用于训练诊断。两路解码器使用 618 对训练样本和 63 对同场景验证样本，各训练 16 轮，分别保留第 15、16 轮。

| 首次定位成功的 143 对开发样本 | PSNR（dB） | SSIM |
|---|---:|---:|
| 仅初始化高斯，其余步骤保持一致 | 20.1899 | 0.77876 |
| 拟合高斯，关闭相机微调 | 20.2268 | 0.78151 |
| 拟合高斯及微调相机，关闭分频融合 | 20.2001 | 0.78272 |
| 拟合高斯、微调相机并分频融合 | 20.3565 | 0.78419 |

与最后一行分别比较，拟合高斯带来约 0.17 dB，微调相机带来约 0.13 dB。两项共用同一个参照，收益不能相加。

在全部 194 对开发样本中，P11 的 PSNR 为 19.3112 dB，加入高斯分支后达到 19.5291 dB，保护版为 19.5312 dB。按逐对均方误差比较，保护版有 110 对改善，63 对退步，21 对持平。

## 换到陌生房间

Mac Studio 使用 MPS 进行跨场景训练。ARKitScenes 训练集有 793 个地点、14,543 对图像，验证集有 12 个地点、432 对，独立测试集另有 12 个地点、280 对。三个集合没有重复地点或图像。

- 使用传感器深度辅助投影时，蒸馏把学生模型在独立测试集上的 PSNR 从 20.2418 提升至 20.3044 dB。
- 转到单图输入后，在 Windows 上使用 5,869 对训练与 584 对验证。相同预算下，预训练和随机初始化分别得到 19.1878 和 19.1873 dB。这次差异很小。
- 在另外四段 TUM 陌生序列的 64 对样本中，强行修正导致 48 对退步。开启保护后，64 对输出均与 P11 逐像素一致。这个实验说明回退避免了错误修正，陌生场景的补全能力仍有待提高。

## 动画与来源

下面是用 P12 保护版和一张 RPY 序列照片生成的 24 帧动画。[下载相机轨迹](camera.json) 对应这组动画。上方公开自测使用另一条 XYZ 轨迹。

<img src="trajectory.gif" width="360" alt="沿指定的二十四个相机位置观察键盘与桌沿">

- 本页和仓库首页的样例取自 [TUM RGB-D Benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset#license)。Jürgen Sturm、Nikolas Engelhard、Felix Endres、Wolfram Burgard 与 Daniel Cremers，[A Benchmark for the Evaluation of RGB-D SLAM Systems](https://doi.org/10.1109/IROS.2012.6385773)，IROS 2012。[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。图像经缩放、重投影、模型生成与动画编码。办公桌来自 freiburg1_desk，24 帧动画的源图是 freiburg1_rpy 的 rgb/1305031239.193706.png。
- [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) 提供单目深度估计。[上游版本与许可](../../novel_view/model/vendor_depth_anything_v2/SOURCE.md)。
- [ARKitScenes](https://github.com/apple-aiml-research/ARKitScenes) 用于外部训练和跨场景对照。发布包包含经过单图适配的学生模型，原始数据需另行获取。
- [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) 是三维表示的研究参考。P12 使用有限邻域、前表面可见性与归一化加权的 CPU 近似渲染。
