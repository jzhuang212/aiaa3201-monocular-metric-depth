# Monocular Metric Depth Estimation, Calibration & Video Consistency

**AIAA 3201 — Introduction to Computer Vision (Topic 3 Final Project)**  
**Authors:** Junhong Zhuang (50027230), Yidan Zhong (50027072)

**Institution:** The Hong Kong University of Science and Technology (Guangzhou)

---

## Overview

This repository contains the implementation, saved-result reproduction, controlled ablation suite, and depth-aware applications for **Monocular Metric Depth Estimation & Video Consistency**:

1. **Part 1 — Classical Stereo & Frame-Wise Baseline:**
   - Rectified binocular matching (`StereoSGBM` / `StereoBM`) and metric triangulation on **Middlebury Stereo v3** (`trainQ`, 15 scenes): baseline `MAE = 2.164 px` (`6.23 cm` metric MAE, `67.92%` coverage), with full 8-path `HH8Dir` + explicit bidirectional Left-Right Consistency (`LRC <= 1.0 px`) cutting 15-scene `MAE` by **36.5%** to **`1.375 px`** (`4.54 cm`, coverage `51.19%`) and asymmetric-lighting `PianoL` error by **80.9%** (`6.742 -> 1.289 px`).
   - Frame-wise relative depth baseline using **Depth Anything V2-Small** (`DAV2-S`) on `davis_rollercoaster.mp4` (70 native frames, frozen clip-wide normalization).
2. **Part 2 — Zero-Shot Metric & Temporally Consistent SOTA Reproduction:**
   - Single-image zero-shot metric depth evaluation with **UniDepthV2-ViT-S** (`lpiccinelli/unidepth-v2-vits14`) on **NYU Depth V2** (654 test images, Eigen crop `[45:471, 41:601]`, no test-set scale alignment).
   - Offline temporal video depth with **Video Depth Anything-Small** (`VDA-S`), plus hardware-matched FP16 latency, peak VRAM, and optical-flow-warped consistency diagnostics.
3. **Part 3 — Train-Selected Calibration, Consistency & Depth-Aware Applications:**
   - **GT-Assisted Scale Diagnostic:** Per-image GT median alignment reduces mean `AbsRel` by **47.3%** (`0.1145 -> 0.0604`). This is a diagnostic reference, not an optimal-error bound or an exact causal decomposition. Naive focal-ratio rescaling (`B2`) worsens `AbsRel` to `0.1666`; the observed cross-image log-log slope is `0.19`, rather than the unit-slope relation assumed by this correction.
   - **Two-Stage Candidate Suite (`B1–B5`, `C`, `D`):** Parameters and the primary method were selected using the 795 NYU training images, then evaluated on the 654 test images. See the protocol limitations below; the study is exploratory rather than a prospectively registered blind test.
     - **`B3` (True-`K` Ray Conditioning, 0-train):** `AbsRel = 0.0922` (**-19.52%**), `δ1 = 92.63%`.
     - **`B5` (Feature+Focal Log-Scale Ridge, RGB-only at test time — Selected Primary):** `AbsRel = 0.0893` (**-22.04%**), `RMSE = 0.3532 m`, `δ1 = 93.25%` (**+4.02 pp**).
     - **`B5+C` (`B5` + High-Gradient Log-Depth Guided Filter):** `AbsRel = 0.0891` (**-22.18%**), `RMSE = 0.3507 m`, `δ1 = 93.27%`.
   - **Video Flow-Guided Confidence Fusion (`Direction A`):** Reduces `DAV2-S` flow-warped temporal discrepancy by **9.94%** with no decrease in the measured mean spatial-gradient magnitude under frozen `DAV2` normalization. This analysis uses cached FP32 DAV2 predictions; it is separate from the FP16 timing benchmark.
   - **Downstream Applications (`A1–A3`):** Thin-lens-inspired metric bokeh evaluated against synthetic bokeh rendered from GT depth across all 654 NYU test scenes (`+1.19 dB` mean PSNR, up to `+13.14 dB` on scale-drifted scenes), 3D metric point clouds (`.ply`), and stabilized video background bokeh.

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
| *`O`* | *GT-Assisted Per-Image Median Alignment (Diagnostic)* | *N/A (uses GT depth)* | *0.0604* | *0.2957* | *94.94* | *-47.28%* |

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
│   ├── nyu_candidates.py           # Part 3: Train-based candidate selection & test evaluation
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
git -C third_party/UniDepth checkout 8d8cfe4c7ee15297099983607febf0d4f32eb3d6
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
   - **UniDepthV2-ViT-S:** Use Hugging Face repository `lpiccinelli/unidepth-v2-vits14`, revision `038c238f06c87b6c2f5b3749fd51fbf442b1f218`. The recorded `model.safetensors` SHA-256 is `93705cb3295dd7476b44911b8a55f5215bf74e8d5eccd27cecdb1b338270a648`. Download the pinned snapshot with the command below, and pass the resulting local directory to both NYU scripts.
   - **Depth Anything V2-Small:** Download [`depth_anything_v2_vits.pth`](https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/main/depth_anything_v2_vits.pth?download=true) into `checkpoints/`.
   - **Video Depth Anything-Small:** Download [`video_depth_anything_vits.pth`](https://huggingface.co/depth-anything/Video-Depth-Anything-Small/resolve/main/video_depth_anything_vits.pth?download=true) into `checkpoints/`.
   - **Example Video:** Included at `third_party/Video-Depth-Anything/assets/example_videos/davis_rollercoaster.mp4` (70 native frames at 24 fps).

---

### Pin the UniDepth checkpoint

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='lpiccinelli/unidepth-v2-vits14', revision='038c238f06c87b6c2f5b3749fd51fbf442b1f218', local_dir='checkpoints/unidepth-v2-vits14')"
python -c "import hashlib,pathlib; p=pathlib.Path('checkpoints/unidepth-v2-vits14/model.safetensors'); print(hashlib.sha256(p.read_bytes()).hexdigest())"
python -c "from unidepth.models import UniDepthV2; print('UNIDEPTH_IMPORT_OK')"
```

The dependency versions in `requirements-gpu.txt` are drawn from the recorded Linux server environment, including `wandb`, which UniDepth imports through its visualization utilities. The original full package listing is retained in `environment/server_pip_freeze_2026-11-27.txt` as provenance, not as a claim that every package is required. A clean-machine GPU reinstall was not performed during final document revision. DAV2/VDA upstream commits were not captured, so reproducing their historical source state remains a limitation; record their commits when cloning. Do not install the upstream VDA requirements wholesale into this environment: they specify a different Torch version.

## Reproduction Commands

```bash
# 1. Classical Stereo Baseline & Ablation Suite (CPU)
python scripts/stereo_baseline.py --data-root data --output experiments/stereo_baseline
python scripts/stereo_ablation.py --data-root data --out-dir experiments/stereo_ablation

# 2. NYU Zero-Shot Baseline & Multi-Variant Inference Cache (GPU)
python scripts/nyu_eval.py --model checkpoints/unidepth-v2-vits14 --nyu-mat data/nyu/nyu_depth_v2_labeled.mat --splits data/nyu/splits.mat --out experiments/nyu_baseline
python scripts/nyu_infer_cache.py --nyu-mat data/nyu/nyu_depth_v2_labeled.mat --splits data/nyu/splits.mat --model checkpoints/unidepth-v2-vits14 --out experiments/nyu_cache

# 3. Train-Based Candidate Selection and Test Evaluation, then Applications (CPU)
python scripts/nyu_candidates.py --cache-dir experiments/nyu_cache --nyu-mat data/nyu/nyu_depth_v2_labeled.mat --splits data/nyu/splits.mat --stage select
python scripts/nyu_candidates.py --cache-dir experiments/nyu_cache --nyu-mat data/nyu/nyu_depth_v2_labeled.mat --splits data/nyu/splits.mat --stage test
python scripts/nyu_p3_deep_dive.py --cache-dir experiments/nyu_cache --nyu-mat data/nyu/nyu_depth_v2_labeled.mat --splits data/nyu/splits.mat --out-dir experiments/nyu_p3_deep_dive

# 4. Video Depth Comparison, Fair FP16 Benchmark & Video Bokeh / Flow Fusion
python scripts/video_depth.py --video third_party/Video-Depth-Anything/assets/example_videos/davis_rollercoaster.mp4 --dav2-ckpt checkpoints/depth_anything_v2_vits.pth --vda-ckpt checkpoints/video_depth_anything_vits.pth --out experiments/video_baseline
python scripts/video_efficiency_fair.py --video third_party/Video-Depth-Anything/assets/example_videos/davis_rollercoaster.mp4 --dav2-ckpt checkpoints/depth_anything_v2_vits.pth --vda-ckpt checkpoints/video_depth_anything_vits.pth --out experiments/video_efficiency
python scripts/video_apps_and_fusion.py --in-dir experiments/video_baseline --out-dir experiments/video_apps_and_fusion
```

---

## Protocol and interpretation notes

- `B5` is the primary selected method; `B5+C` is an additional refinement. B5 uses predicted intrinsics, depth/confidence statistics, and pooled **decoder depth features** (523 features), with supervision from the NYU training split. No new depth backbone was trained.
- The saved B5 outer-fold predictions exclude each validation fold's labels from fitting. However, the inner regularization search standardizes features before its inner splits; the composite filter search also reuses OOF base predictions rather than a fully nested pipeline. CV scores are development estimates. Earlier test diagnostics and a correction to composite OOF construction preceded the final selection; we do not claim prospective preregistration. Published test scores are saved evaluations, not new runs performed during report revision.
- GT median alignment (`O`) uses test GT only as a diagnostic, not as a deployable model. The 47.3% reduction does not establish an additive causal scale-error fraction. Focal-error correlation does not establish a controlled causal mechanism.
- `B1` improves 411 and worsens 243 test images. These are error-change counts, not counts of initially over-/under-estimated images.
- DAV2/VDA each use their own whole-clip p2/p98 normalization. Flow fusion reuses DAV2's bounds. The flow-warped measure is a temporal diagnostic on one 70-frame clip, not metric depth accuracy; local blur cannot be excluded by a global gradient statistic.
- FP16 runtime comparison: DAV2 25.53 ms/frame versus offline VDA 32.80 ms/frame. The separate FP32-cache fusion experiment gives 0.01328245 to 0.01196205 (9.94% decrease). No matched end-to-end B5 runtime or fusion peak GPU memory was measured; do not treat a hard-coded plotting estimate as a benchmark.
- Bokeh is a four-radius, depth-weighted rendering approximation with effective coefficient 14 px·m and maximum radius 10 px, evaluated against a render using GT depth. Mean PSNR improves by 1.19 dB; median PSNR changes from 41.58 to 43.09 dB, not a measured median per-image gain of 1.51 dB.
- The native provided rollercoaster file has 70 frames. We process all of them rather than repeat frames to reach the handout's stated 100 frames.
- Plotting functions in the experiment scripts reproduce historical exploratory figures. The report uses reviewed figures under `figures/`; interpret historical labels such as "oracle upper bound" using the diagnostic definition above.

---

## Citation & Acknowledgements

This project builds upon [Middlebury Stereo v3](https://vision.middlebury.edu/stereo/submit3/), [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html), [UniDepthV2](https://github.com/lpiccinelli-eth/UniDepth), [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2), and [Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything). Please refer to our accompanying CVPR-format project report for full citations and methodological details.
