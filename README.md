# Reading and Writing Residual States for Diffusion Transformers (ICLR 2027)

**[Mingjia Li](https://openreview.net/profile?id=~Mingjia_Li1), [Zhao Zhang](https://openreview.net/profile?id=~Zhao_Zhang6), [Dexiang Hong](https://openreview.net/profile?id=~Dexiang_Hong1), [Haorui Ji](https://openreview.net/profile?id=~Haorui_Ji2), [Hainuo Wang](https://openreview.net/profile?id=~Hainuo_Wang1), [Yuhui Yuan](https://openreview.net/profile?id=~Yuhui_Yuan1), [Xiaojie Guo](https://openreview.net/profile?id=~Xiaojie_Guo2)**

Official PyTorch and CuTe/Triton implementation of **"Reading and Writing Residual States for Diffusion Transformers"** (*ICLR 2027*).

---

## Overview

Instead of routing features through a single fixed residual stream, we equip Diffusion Transformers with a lightweight multi-state residual read/write interface ($K$ persistent width-$D$ states per token, while evaluating every Attention and MLP sublayer **once** at width $D$):

1. **Direction-Calibrated Reader (`Sec. 3.2`, Eq. 1–2, 5)**: Preserves the adaptive channel-wise mixture direction selected by learned bottleneck sigmoid gates while calibrating the readout RMS magnitude to the ungated reference $\frac{1}{K}\sum_{k=1}^K \hat{x}_k$ at **zero extra parameters**.
2. **Noise-Conditioned Tangent Writer (`Sec. 3.3`, Eq. 3, 6–8)**: Decomposes each branch update relative to its destination residual stream and modulates the orthogonal tangent component $u_{k,\perp}$ conditioned on the diffusion timestep embedding, with exact identity behavior at initialization.
3. **Custom Fused CuTe/Triton Kernels (`Sec. 5.1`, `Appendix C–D`, `Algorithms 1–3`)**: Fused forward+backward (`fused_train`), multi-stream $K \in \{2, 4, 6, 8\}$ (`fused_multistream`), and in-place inference (`fused_inference`) backends.

---

## Quick Start: Standalone PyTorch Module (`residual_states/`)

For researchers integrating our method into their own DiT codebase, [`residual_states/`](residual_states/interface.py) provides a self-contained, zero-dependency PyTorch implementation (100% `state_dict`-compatible with all trained checkpoints):

```python
import torch
from residual_states import DirectionCalibratedReader, ResidualStateInterface

B, T, D, K = 4, 256, 768, 2
iface = ResidualStateInterface(hidden_size=D, num_branches=K, bottleneck_dim=24)
final_reader = DirectionCalibratedReader(hidden_size=D, num_branches=K, bottleneck_dim=24)

x = torch.randn(B, T, D)
t_emb = torch.randn(B, D)          # Timestep-only conditioning embedding
streams = iface.expand(x)         # [B, T, K * D] FP32 multi-stream carrier

# Around any width-D Attention or MLP sublayer:
view, cache = iface.mix(streams)  # [B, T, D] direction-calibrated read
sublayer_out = view               # Replace with adaLN + Attention / MLP
streams = iface.combine(sublayer_out, cache, diffusion_cond=t_emb)

# Final readout before output head:
out, _ = final_reader.mix(streams)
```

You can also wrap an existing DiT block (`attn`, `mlp`, `adaLN_modulation`) directly via `ResidualStateBlockWrapper(block, hidden_size=D, num_branches=2, bottleneck_dim=24)`.

---

## Repository Structure

```text
.
├── residual_states/                 # Standalone, plug-and-play PyTorch reference implementation
│   └── interface.py                 # ResidualStateInterface, DirectionCalibratedReader, UpdateGeometry
├── paired_official/                 # Official training & 50K ADM eval for JiT-B/16, JiT-H/16, SiT-XL/2 + REPA
├── latent_official/                 # Official training & 50K ADM eval for SiT-XL/2 and LightningDiT-XL/1
├── lakonlab/
│   ├── models/architectures/lightningdit/
│   │   ├── modules.py               # Transformer blocks & GatedResidual interface
│   │   ├── residual_geometry.py     # Reader calibration & UpdateGeometry (Tables 3–5, Finding 5)
│   │   └── jit.py                   # JiT pixel-space Diffusion Transformer backbone
│   └── ops/                         # Fused CuTe/Triton backends (fused_train, fused_multistream, fused_inference)
├── configs/                         # Reproducible JiT configs organized by paper tables
│   ├── _base_/                      # Base JiT-B/16 ImageNet-256 recipe (8x GPU, global batch 1024)
│   ├── table1_adaptive_access/      # Table 1: Static / Read-only / Write-only / Shared-write / GR
│   ├── table2_routing_location/     # Table 2: Attention-only / MLP-only / Attention + MLP
│   ├── table3_reader_geometry/      # Table 3: GR (s=1) / Read x2 / Magnitude-only / Direction-calibrated
│   ├── table4_writer_geometry/      # Table 4 & Finding 5: Whole / Radial / Static / Noise-conditioned tangent
│   ├── table5_combined_interface/   # Table 5: Single-state tangent / Equal-weight read / Full Ours
│   └── main_jit/                    # Tables 6–7: JiT-B/16 (200ep & 600ep) and JiT-H/16 (200ep)
├── external/                        # Pinned upstream sources (SiT, LightningDiT, REPA, ADM evaluator)
├── tools/                           # Training runners, 50K ADM evaluators, kernel benchmarks, checkpoint sanitizer
└── tests/                           # Unit tests & bit-for-bit numerical parity suite
```

---

## Installation

- Linux with NVIDIA GPU (tested with CUDA 12.8 and PyTorch 2.6+ / 2.10)
- Python 3.10+ (the standalone `residual_states` module requires only `torch`)

```bash
uv venv --python 3.10
source .venv/bin/activate

# Install PyTorch (adjust CUDA wheel index for your system)
uv pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128

# Install package and dependencies
uv pip install -e . --no-build-isolation
```

---

## Pretrained Checkpoints (ImageNet 256×256)

Pretrained EMA checkpoints on ImageNet-256 (Hugging Face release links coming soon):

| Backbone | Method | Params (M) | Rank $r$ | Epochs | w/o CFG FID ↓ | w/ CFG FID ↓ | w/ CFG IS ↑ | Checkpoint |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **JiT-B/16** | `+ Ours` ($K=2$) | 133.1 | 24 | 200 | 28.69 | **4.32** (`CFG=3.0`) | 249.62 | `jit_b16_ours_200ep.pth` |
| **JiT-B/16** | `+ Ours` ($K=4 / 6 / 8$) | 135.4 / 137.6 / 140.0 | 24 | 200 | 28.60 / 27.76 / 27.95 | **4.13 / 4.19 / 4.11** | 258.05 / 255.92 / 256.68 | `jit_b16_ours_k{4,6,8}_200ep.pt` |
| **JiT-B/16** | `+ Ours` ($K=2$) | 133.1 | 24 | 600 | 22.86 | **3.55** (`CFG=2.7`) | 272.35 | `jit_b16_ours_600ep.pth` |
| **JiT-H/16** | `+ Ours` ($K=2$) | 974.3 | 64 | 200 | 10.07 | **2.46** (`CFG=2.2`) | 286.44 | `jit_h16_ours_200ep.pt` |
| **PixelDiT-XL/16** | `+ Ours` ($K=2$) | 813.4 | 64 | 80 / 160 | 16.59 / 14.14 | **2.08 / 1.96** (`CFG=3.25`) | 282.58 / 298.48 | `pixeldit_xl16_ours_{80,160}ep.pt` |
| **SiT-XL/2** | `+ Ours` ($K=2$) | 681.9 | 24 | 80 (400K) | 13.70 | **3.88** (`CFG=1.5`) | 193.60 | `sit_xl2_ours_80ep.pt` |
| **LightningDiT-XL/1** | `+ Ours` ($K=2$) | 681.9 | 24 | 64 (80K) | 4.82 | **1.88** (`CFG=10.0`) | 254.80 | `lightningdit_xl1_ours_64ep.pt` |
| **SiT-XL/2 + REPA** | `+ Ours` ($K=2$) | 692.4 | 64 | 80 / 120 | 7.70 / — | **1.79 / 1.64** (`CFG=1.8`) | 273.99 / 283.61 | `sit_xl2_repa_ours_{80,120}ep.pt` |

---

## Training

### 1. `JiT-B/16`, `JiT-H/16`, and `SiT-XL/2 + REPA` (`paired_official`)

```bash
# JiT-B/16 + Ours (K=2, r=24, 200 epochs, with fused CuTe/Triton training kernel)
torchrun --nproc_per_node=8 -m paired_official.train \
  --family jit-b --variant ours \
  --e8-backend fused_train \
  --compile \
  --data-path /path/to/imagenet/train \
  --output ./runs/jitb_ours_200ep \
  --microbatch 128

# Multi-state scaling: JiT-B/16 with K=4 streams (Table 8)
torchrun --nproc_per_node=8 -m paired_official.train \
  --family jit-b --variant ours-k4 \
  --e8-backend fused_multistream \
  --compile \
  --data-path /path/to/imagenet/train \
  --output ./runs/jitb_k4_200ep \
  --microbatch 32 --gradient-accumulation 4

# SiT-XL/2 + REPA + Ours (r=64, 80 epochs = 400,320 steps)
torchrun --nproc_per_node=8 -m paired_official.train \
  --family repa --variant ours-r64 \
  --compile \
  --data-path /path/to/imagenet/train \
  --assets /path/to/frozen_repa_assets \
  --output ./runs/repa_ours_80ep \
  --microbatch 32
```

*(Legacy checkpoint variant names `e8`, `e8-r64`, `e8-4stream`, `gr-s1`, `k1-gated-e8` and backend names `pipelined_native_cute_joint_lut_tail`, `multistream_native_v47` are preserved as aliases.)*

### 2. `SiT-XL/2` and `LightningDiT-XL/1` (`latent_official`)

```bash
# SiT-XL/2 + Ours (80 epochs = 400,000 steps, global batch 256)
torchrun --nproc_per_node=8 tools/train_official_latent.py \
  --family sit --variant ours \
  --data-path /path/to/imagenet/train \
  --output ./runs/sit_xl2_ours \
  --microbatch 32

# LightningDiT-XL/1 + Ours (64 epochs = 80,000 steps, global batch 1024)
torchrun --nproc_per_node=8 tools/train_official_latent.py \
  --family lightning --variant ours \
  --data-path /path/to/imagenet/train \
  --va-vae-path /path/to/vavae-imagenet256-f16d32-dinov2.pt \
  --latent-stats-path /path/to/latents_stats.pt \
  --output ./runs/lightningdit_xl1_ours \
  --microbatch 32
```

### 3. Controlled Ablations & 600-Epoch `JiT-B/16` (`Tables 1–7`, `configs/`)

```bash
# Table 6: JiT-B/16 + Ours (600 epochs)
torchrun --nnodes=1 --nproc_per_node=8 train.py \
  configs/main_jit/jit_b16_ours_600ep.py \
  --launcher pytorch --diff_seed

# Any ablation from Tables 1-5 (e.g. Table 3 direction-calibrated reader)
torchrun --nnodes=1 --nproc_per_node=8 train.py \
  configs/table3_reader_geometry/direction_calibrated.py \
  --launcher pytorch --diff_seed
```

---

## Evaluation & Fused Kernel Benchmarking

### 50K ADM Evaluation (`SiT-XL/2` & `LightningDiT-XL/1`)

```bash
torchrun --nproc_per_node=8 tools/eval_sit_sde250_ddp.py \
  --checkpoint /path/to/sit_xl2_ours_80ep.pt \
  --variant e8 --cfg 1.5 \
  --output ./eval_out/sit_xl2_cfg1p5
```

### Fused CuTe/Triton Training & Inference Kernel Benchmarks (`Appendix C–D`, `Tables 8–9`)

```bash
# Single-GPU training throughput benchmark (Table 8 protocol)
python3 tools/benchmark_e8_local.py \
  --family jit-b --variant ours \
  --e8-backend fused_train \
  --mode train --batch 128 --compile \
  --output ./bench_train_k2.json

# Fused in-place inference benchmark (Table 9 protocol, batch=4096)
python3 tools/run_e8_inference_paper.py \
  --gpu 0 --batch 4096 \
  --cases baseline reference fused_inference \
  --output ./bench_inference_b4096
```

---

## Acknowledgements & License

This codebase builds upon open-source implementations from [JiT](https://github.com/LTH14/JiT), [SiT](https://github.com/willisma/SiT), [LightningDiT](https://github.com/hustvl/LightningDiT), [REPA](https://github.com/sihyun-yu/REPA), [ADM](https://github.com/openai/guided-diffusion), and [LakonLab](https://github.com/Lakonik/LakonLab). Released under the [Apache-2.0 License](LICENSE).

## Citation

```bibtex
@inproceedings{li2027rwdit,
  title     = {Reading and Writing Residual States for Diffusion Transformers},
  author    = {Li, Mingjia and Zhang, Zhao and Hong, Dexiang and Ji, Haorui and Wang, Hainuo and Yuan, Yuhui and Guo, Xiaojie},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://github.com/lime-j/rw-dit}
}
```
