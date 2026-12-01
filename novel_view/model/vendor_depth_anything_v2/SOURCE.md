# Depth Anything V2 third-party source and checkpoint

The vendored model is the Depth Anything V2 metric depth model by Lihe Yang et al.
The upstream files come from `metric_depth/depth_anything_v2` at
[a561b849ebae10a6f5ef49e26c83cbbcd36c71bf](https://github.com/DepthAnything/Depth-Anything-V2/tree/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf/metric_depth).
See the included [Apache License 2.0](LICENSE). The DINOv2 files retain their upstream
Meta Platforms copyright and reference headers.

`dpt.py` uses the upstream model architecture and dense forward path. The project adapter
in `../metric_depth.py` implements batched tensor preprocessing, using cubic resampling and the
upstream lower-bound sizing, ImageNet normalization and bilinear depth resizing. The vendored
attention, blocks and SwiGLU select the upstream dense PyTorch paths.

The local `depth_weights.pth` is the [published Hypersim Small checkpoint](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small/resolve/3bc65d4e14a6786a61acec16453c50e12bf5f338/depth_anything_v2_metric_hypersim_vits.pth), revision
`3bc65d4e14a6786a61acec16453c50e12bf5f338`, original name
`depth_anything_v2_metric_hypersim_vits.pth`. The model card declares Apache License 2.0.

- Length: 99,222,290 bytes
- SHA-256: `b782898d8a3e8be1f639de33837ed85e9b4b73e40f8f5e5cd99067588d722545`
- Reference: [Depth Anything V2](https://arxiv.org/abs/2406.09414), NeurIPS 2024
