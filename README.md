# Monocular Metric Depth Estimation, Calibration & Video Consistency

**AIAA 3201 — Introduction to Computer Vision (Topic 3 Final Project)**  
**Authors:** Junhong Zhuang (50027230), Yidan Zhong  
**Institution:** The Hong Kong University of Science and Technology (Guangzhou)

---

## Overview

This repository contains the complete reproduction, controlled ablation suite, and depth-aware applications for **Monocular Metric Depth Estimation & Video Consistency**:

1. **Part 1 — Classical Stereo & Frame-Wise Baseline:**
   - Rectified binocular matching (`StereoSGBM` / `StereoBM`) and metric triangulation on **Middlebury Stereo v3** (`trainQ`, 15 scenes): baseline `MAE = 2.164 px` (`6.23 cm` metric MAE, `67.92%` coverage), with full 8-path `HH8Dir` + explicit bidirectional Left-Right Consistency (`LRC <= 1.0 px`) cutting 15-scene `MAE` by **36.5%** to **`1.375 px`** (`4.54 cm`) and asymmetric-lighting `PianoL` error by **80.9%** (`6.742 -> 1.289 px`).
   - Frame-wise relative depth baseline using **Depth Anything V2-Small** (`DAV2-S`) on `davis_rollercoaster.mp4` (70 native frames, frozen clip-wide normalization).
2. **Part 2 — Zero-Shot Metric & Temporally Consistent SOTA Reproduction:**
   - Single-image zero-shot metric depth evaluation with **UniDepthV2-ViT-S** (`lpiccinelli/unidepth-v2-vits14`) on **NYU Depth V2** (654 test images, Eigen crop `[45:471, 41:601]`, no test-set scale alignment).
   - Offline temporal video depth with **Video Depth Anything-Small** (`VDA-S`), plus hardware-matched FP16 latency, peak VRAM, and optical-flow-warped consistency diagnostics.
3. **Part 3 — Pre-Registered Calibration, Consistency & Physical Applications:**
   - **Oracle Scale Decomposition:** Demonstrates that **47.3%** of zero-shot `UniDepthV2-S` `AbsRel` (`0.1145 -> 0.0604`) stems from per-image global scale drift, and explains why naive focal-ratio rescaling (`B2`) fails (`0.1666`) due to damped focal-depth coupling (`slope = 0.19`).
   - **Two-Stage Pre-Registered Candidate Suite (`B1–B5`, `C`, `D`):** Selected purely via 5-fold out-of-fold CV on the 795 NYU training images before frozen test evaluation.
     - **`B3` (True-`K` Ray Conditioning, 0-train):** `AbsRel = 0.0922` (**-19.52%**), `δ1 = 92.63%`.
     - **`B5` (Feature+Focal Log-Scale Ridge, RGB-only at test time — Selected Primary):** `AbsRel = 0.0893` (**-22.04%**), `RMSE = 0.3532 m`, `δ1 = 93.25%` (**+4.02 pp**).
     - **`B5+C` (`B5` + High-Gradient Log-Depth Guided Filter):** `AbsRel = 0.0891` (**-22.18%**), `RMSE = 0.3507 m`, `δ1 = 93.27%`.
   - **Video Flow-Guided Confidence Fusion (`Direction A`):** Reduces `DAV2-S` flow-warped temporal discrepancy by **9.94%** without spatial edge blurring under frozen `DAV2` normalization.
   - **Downstream Applications (`A1–A3`):** Physical thin-lens metric bokeh evaluated quantitatively against GT-depth bokeh across all 654 NYU test scenes (`+1.19 dB` mean PSNR, up to `+13.14 dB` on scale-drifted scenes), 3D metric point clouds (`.ply`), and stabilized video background bokeh.

---

## Key Quantitative Results

### NYU Depth V2 Metric Evaluation (654 Test Images, Frozen Train Parameters)

| ID | Method | Uses True `K` | Test AbsRel ↓ | Test RMSE (m) ↓ | Test δ1 (%) ↑ | Rel. vs. B0 |
|---|---|:---:|---:|---:|---:|---:|
| `B0` | Raw RGB-only Baseline (`UniDepthV2-S`) | No | 0.1145 | 0.3988 | 89.23 | — |
| `B1` | Global Train Median Scale (`0.9564`) | No | 0.1020 | 0.3892 | 89.95 | -10.91% |
| `B2` | Naive Focal-Ratio Scaling (`d * f_true / f_pred`) | Yes | 0.1666 | 0.5964 | 86.38 | +45.48% |
| `B3` | Ray-Conditioned Inference w/ True `K` (0-train) | Yes | 0.0922 | 0.3579 | 92.63 | -19.52% |
| `B4b` | `B3` + Residual Global Scale (`0.9889`) | Yes | 0.0908 | 0.3590 | 92.89 | -20.74% |
| **`B5`** | **Feature+Focal Log-Scale Ridge (RGB-only, Selected)** | **No** | **0.0893** | **0.3532** | **93.25** | **-22.04%** |
| **`B5+C`** | **`B5` + Edge-Guided Filter (`r=4, eps=1e-3`)** | **No** | **0.0891** | **0.3507** | **93.27** | **-22.18%** |
| *`O`* | *Oracle Per-Image Median GT Scale (Upper Bound\*)* | *Test GT* | *0.0604* | *0.2957* | *94.94* | *-47.28%* |

### Representative Visual Results

![Candidate Ladder](figures/fig1_candidate_ladder_and_oracle.png)
![Focal Coupling](figures/fig2_focal_coupling_and_scale_collapse.png)
![Qualitative Improvements](figures/fig5_nyu_qualitative_improvements.png)
![Metric Applications](figures/fig7_metric_applications.png)

---

## Repository Structure

```text
.
├── scripts/
│   ├── stereo_baseline.py          # Part 1a: Middlebury StereoSGBM baseline & synthetic check
│   ├── stereo_ablation.py          # Part 1a: Matcher, block-size, ndisp & explicit LRC ablations
│   ├── nyu_eval.py                 # Part 2a: Zero-shot UniDepthV2 evaluation on NYU Depth V2
│   ├── nyu_infer_cache.py          # Part 3: One-shot multi-variant inference & feature/K cache
│   ├── nyu_candidates.py           # Part 3: Strict two-stage train-CV selection & frozen test eval
│   ├── nyu_p3_deep_dive.py         # Part 3: Bokeh PSNR eval, 3D point clouds, edge F1 & figures
│   ├── video_depth.py              # Part 1b/2b: Frame-wise DAV2-S vs. temporal VDA-S pipeline
│   ├── video_efficiency_fair.py    # Hardware-matched FP32/FP16 latency & VRAM benchmark
│   └── video_apps_and_fusion.py    # Part 3 Dir. A flow-guided fusion & App A3 video bokeh
├── results/                        # Verified CSV & JSON metric summaries (Stereo, NYU, Video)
├── figures/                        # Representative quantitative & qualitative figures
├── requirements-stereo.txt         # Lightweight CPU dependencies for stereo & post-processing
└── requirements-gpu.txt            # GPU environment specification (PyTorch 2.4.1+cu121)
```

---

## Environment Setup

### 1. CPU Environment (Stereo, Candidate Selection & Post-Processing)
```bash
python -m venv .venv-cpu
source .venv-cpu/bin/activate   # Windows: .venv-cpu\Scripts\activate
pip install -r requirements-stereo.txt
```

### 2. GPU Environment (UniDepthV2, Depth Anything V2 & Video Depth Anything)
Tested on Linux with **NVIDIA RTX 5880 Ada Generation**, Python 3.12, and **PyTorch 2.4.1+cu121**:
```bash
python -m venv .venv-gpu
source .venv-gpu/bin/activate
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-gpu.txt

# Clone upstream model repositories into third_party/
mkdir -p third_party checkpoints
git clone https://github.com/lpiccinelli-eth/UniDepth.git third_party/UniDepth
pip install -e third_party/UniDepth --no-deps
git clone https://github.com/DepthAnything/Depth-Anything-V2.git third_party/Depth-Anything-V2
git clone https://github.com/DepthAnything/Video-Depth-Anything.git third_party/Video-Depth-Anything
```

---

## Data & Pretrained Weights Preparation

1. **Middlebury Stereo v3 (`trainQ`, 15 scenes):**
   Download [`MiddEval3-data-Q.zip`](https://vision.middlebury.edu/stereo/submit3/zip/MiddEval3-data-Q.zip) and [`MiddEval3-GT0-Q.zip`](https://vision.middlebury.edu/stereo/submit3/zip/MiddEval3-GT0-Q.zip) and extract the `trainingQ/` scenes into `data/`.
2. **NYU Depth V2:**
   Download [`nyu_depth_v2_labeled.mat`](https://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat) (~2.8 GB) and [`splits.mat`](https://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat) into `data/nyu/`.
3. **Pretrained Checkpoints:**
   - **UniDepthV2-ViT-S:** Automatically fetched from Hugging Face (`lpiccinelli/unidepth-v2-vits14`, SHA-256 `93705cb3295dd7476b44911b8a55f5215bf74e8d5eccd27cecdb1b338270a648`).
   - **Depth Anything V2-Small:** Download [`depth_anything_v2_vits.pth`](https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/main/depth_anything_v2_vits.pth?download=true) into `checkpoints/`.
   - **Video Depth Anything-Small:** Download [`video_depth_anything_vits.pth`](https://huggingface.co/depth-anything/Video-Depth-Anything-Small/resolve/main/video_depth_anything_vits.pth?download=true) into `checkpoints/`.
   - **Example Video:** Included at `third_party/Video-Depth-Anything/assets/example_videos/davis_rollercoaster.mp4` (70 native frames at 24 fps).

---

## Reproduction Commands

```bash
# 1. Classical Stereo Baseline & Ablation Suite (CPU)
python scripts/stereo_baseline.py --data-root data --output experiments/stereo_baseline
python scripts/stereo_ablation.py --data-root data --out-dir experiments/stereo_ablation

# 2. NYU Zero-Shot Baseline & Multi-Variant Inference Cache (GPU)
python scripts/nyu_eval.py --nyu-mat data/nyu/nyu_depth_v2_labeled.mat --splits data/nyu/splits.mat --out experiments/nyu_baseline
python scripts/nyu_infer_cache.py --nyu-mat data/nyu/nyu_depth_v2_labeled.mat --splits data/nyu/splits.mat --model lpiccinelli/unidepth-v2-vits14 --out experiments/nyu_cache

# 3. Strict Two-Stage Candidate Selection (Train 5-Fold CV -> Frozen Test Eval) & Applications (CPU)
python scripts/nyu_candidates.py --cache-dir experiments/nyu_cache --nyu-mat data/nyu/nyu_depth_v2_labeled.mat --splits data/nyu/splits.mat --stage select
python scripts/nyu_candidates.py --cache-dir experiments/nyu_cache --nyu-mat data/nyu/nyu_depth_v2_labeled.mat --splits data/nyu/splits.mat --stage test
python scripts/nyu_p3_deep_dive.py --cache-dir experiments/nyu_cache --nyu-mat data/nyu/nyu_depth_v2_labeled.mat --splits data/nyu/splits.mat --out-dir experiments/nyu_p3_deep_dive

# 4. Video Depth Comparison, Fair FP16 Benchmark & Video Bokeh / Flow Fusion
python scripts/video_depth.py --video third_party/Video-Depth-Anything/assets/example_videos/davis_rollercoaster.mp4 --dav2-ckpt checkpoints/depth_anything_v2_vits.pth --vda-ckpt checkpoints/video_depth_anything_vits.pth --out experiments/video_baseline
python scripts/video_efficiency_fair.py --video third_party/Video-Depth-Anything/assets/example_videos/davis_rollercoaster.mp4 --dav2-ckpt checkpoints/depth_anything_v2_vits.pth --vda-ckpt checkpoints/video_depth_anything_vits.pth --out experiments/video_efficiency
python scripts/video_apps_and_fusion.py --in-dir experiments/video_baseline --out-dir experiments/video_apps_and_fusion
```

---

## Citation & Acknowledgements

This project builds upon [Middlebury Stereo v3](https://vision.middlebury.edu/stereo/submit3/), [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html), [UniDepthV2](https://github.com/lpiccinelli-eth/UniDepth), [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2), and [Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything). Please refer to our accompanying CVPR-format project report for full citations and methodological details.
