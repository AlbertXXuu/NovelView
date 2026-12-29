# P12 研究代码

这里保留从场景拟合、几何对照、纹理解码器到跨场景蒸馏和单图适配的实验代码。使用公开的冻结模型做预测请看[项目主页](../README.md)。这里不提供课程数据、评分程序或所有历史缓存。单独运行某一阶段不会重新生成全部发布权重。

## 用公开的训练记忆拟合高斯场

从仓库根目录运行。先按主页安装依赖、取得权重。拟合代码使用支持 CUDA 的 PyTorch、融合 Adam 和 GPU，原实验使用 PyTorch 2.14.1 和 RTX 4060 Laptop。请使用一个新的实验输出目录。

```bash
python -m research.p12.fit stable
```

默认读取 `weights/p12/memory.pt` 和 `weights/p12/online.pt` 中的 209 张 RGB-D 训练视图。可以用 `NOVELVIEW_P12_WEIGHTS` 指向另一份相同结构的权重。输出根目录默认为 `outputs/research/p12`，可以用 `NOVELVIEW_RESEARCH` 改写。第 3、7、12 轮的场景参数写入其 `cache` 子目录。日志 `stablefit.json` 中的 `supported_db` 只衡量训练覆盖区。省略 `stable` 会运行原来的大步幅对照。GPU 累加顺序和软件环境会影响结果。

## 需要额外数据的实验

以下模块保留历史训练与验证逻辑。公开权重不包含下列中间文件，目录均相对于实验输出根目录。请只使用可信缓存。运行时用 `python -m research.p12.<模块名>`，避免直接执行目录内的脚本。

- **folds** 从 `cache/pairs-fit.pt` 和 `cache/pairs-fit-desk.pt` 读取配准样本。字典包含通道优先的 8 位彩色 `src,y`、内参 `ks,kt`、变换 `pose,loc`、布尔矩阵 `allow[N,209]`。每行排除距任一端点不超过 0.65 秒的参考视图。样本与下述 P11 缓存一一对齐，按时间分六组，每组重新拟合六轮。
- **train rgb robust** 使用 `cache/folds.pt` 及包含 SHA-256 的 `folds.json`。输入字典的 `a,gs,y` 各有 3、15、3 个通道，`cal` 为验证掩码。原实验 618 对训练、63 对选模。两路网络各训练 16 轮，按验证 PSNR 加 14 倍 SSIM 选模。使用 CUDA BF16 和 AdamW。
- **probe stablefield12**、**compare**、**bands**、**analyze**、**calibrate** 使用历史开发张量 `cache/dev.pt`，包括 `first,reg,trans,src,ks,kt,pose,loc,out,y,b,mask`。其中 98 对为平移留出样本，96 对为旋转验证样本。**selection**、**choose**、**evaluate** 还涉及重试渲染缓存 `cache/retry.pt`。消融需要 `dev-init.pt`、`dev-stablefield12-raw.pt` 和 `dev-stablefield12.pt`。evaluate 只做本地开发对照，采用独立实现的 RGB SSIM 和均方误差。
- **adapt** 以转移后的学生权重 `mac.pt` 与随机初始化做对照，使用 5,869 对训练和 584 对验证。与 folds 共用上一级的 `p11/cache.json` 和 `p11/full-<组名>.pt`。前者记录各组的 `split` 和 `sha`，后者按 NHWC 保存 43 通道特征及监督信号。P11 的配准、数据整理和特征缓存生成管线不在此快照中。

## Mac Studio 上的教师与学生

`mac_train.py` 使用 Apple Silicon、PyTorch MPS 和 NumPy。原实验关闭 CPU 回退，设置 `PYTORCH_ENABLE_MPS_FALLBACK=0`。默认数据根目录为 `outputs/research/mps`，可由 `NOVELVIEW_MPS_ROOT` 指定。原始数据来自 [Apple ARKitScenes](https://github.com/apple/ARKitScenes) 的 Training 划分。训练、验证和独立测试按地点与图像隔离，分别为 793、12、12 个地点和 14,543、432、280 对图像。

历史流程需要 p8-real 至 p12-real 中相关的划分记录、渲染结果、配对和特权几何缓存，以及 P10 纹理网络参数、P11 配对校验记录和 P12 采集状态。遮挡验证还依赖外部 P8 的 `render_cache` 模块。缺少这些资料时无法完整重跑。教师预热 6 轮、扩充后 4 轮，学生和无蒸馏对照各 10 轮。后续单图适配单独比较两种初始化。原始采集、预处理和数据下载不在本目录中。

## 实现来源

本项目 P12 研究脚本已改为包内导入和可配置目录。共享的几何、解码器和推理网络见 [novel_view/p12](../novel_view/p12)。texture.py 提取本项目 P10 的纹理模型与 SSIM，structural.py 来自早期补全研究，data.py 适配 P11 分组和本地权重读取。场景训练视图来自 [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)，Sturm 等，IROS 2012，依据 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 缩放、重投影和整合为训练记忆。
