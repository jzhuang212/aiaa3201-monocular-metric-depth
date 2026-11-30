"""Fair efficiency & precision comparison for DAV2-S (FP32 vs FP16) and VDA-S (FP16).

Writes exclusively to an explicit --out directory without touching original video/ outputs.
Matches warm-up, GPU synchronization, and input_size across methods.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VITS = {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]}


def cuda_stats(torch, fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, time.perf_counter() - started, float(torch.cuda.max_memory_allocated() / 2 ** 20)


def flow_to_previous(frames, max_fb_px=1.0):
    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    h, w = gray[0].shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    flow = lambda a, b: cv2.calcOpticalFlowFarneback(a, b, None, .5, 3, 15, 3, 5, 1.2, 0)
    warps, masks = [], []
    for t in range(1, len(gray)):
        back = flow(gray[t], gray[t - 1])
        fwd = flow(gray[t - 1], gray[t])
        map_x, map_y = xs + back[..., 0], ys + back[..., 1]
        fwd_there = cv2.remap(fwd, map_x, map_y, cv2.INTER_LINEAR)
        inside = (map_x >= 0) & (map_x <= w - 1) & (map_y >= 0) & (map_y <= h - 1)
        masks.append(inside & (np.linalg.norm(back + fwd_there, axis=-1) < max_fb_px))
        warps.append(lambda m, mx=map_x, my=map_y: cv2.remap(m.astype(np.float32), mx, my, cv2.INTER_LINEAR))
    return warps, masks


def temporal_diag(depth, warps, masks):
    lo, hi = [float(v) for v in np.percentile(depth, [2, 98])]
    n = np.clip((depth - lo) / (hi - lo), 0.0, 1.0)
    raw = np.abs(np.diff(n, axis=0)).mean(axis=(1, 2))
    warped = np.array([np.abs(n[t] - warp(n[t - 1]))[m].mean() for t, warp, m in zip(range(1, len(n)), warps, masks)])
    return {
        'norm_bounds_p2_p98': [lo, hi],
        'mean_abs_frame_change': float(raw.mean()),
        'mean_flow_warped_error': float(warped.mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--dav2-repo', type=Path, default=ROOT / 'third_party' / 'Depth-Anything-V2')
    parser.add_argument('--vda-repo', type=Path, default=ROOT / 'third_party' / 'Video-Depth-Anything')
    parser.add_argument('--dav2-ckpt', type=Path, default=ROOT / 'checkpoints' / 'depth_anything_v2_vits.pth')
    parser.add_argument('--vda-ckpt', type=Path, default=ROOT / 'checkpoints' / 'video_depth_anything_vits.pth')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--frames', type=int, default=100)
    parser.add_argument('--max-res', type=int, default=640)
    parser.add_argument('--input-size', type=int, default=518)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    import torch
    sys.path[:0] = [str(args.vda_repo), str(args.dav2_repo)]
    from utils.dc_utils import read_video_frames
    from video_depth_anything.video_depth import VideoDepthAnything
    from depth_anything_v2.dpt import DepthAnythingV2

    frames, fps = read_video_frames(str(args.video), args.frames, -1, args.max_res)
    bgr_frames = [f[..., ::-1].copy() for f in frames]
    warps, masks = flow_to_previous(frames)

    report = {
        'frames': int(len(frames)),
        'frame_hw': list(frames.shape[1:3]),
        'fps': float(fps),
        'input_size': args.input_size,
        'max_res': args.max_res,
        'gpu': torch.cuda.get_device_name(),
        'torch': torch.__version__,
        'valid_flow_fraction': float(np.mean([m.mean() for m in masks])),
        'runs': {},
    }

    # 1. DAV2 FP32 + FP16 autocast (each with explicit warm-up)
    dav2 = DepthAnythingV2(**VITS)
    dav2.load_state_dict(torch.load(args.dav2_ckpt, map_location='cpu', weights_only=True))
    dav2 = dav2.cuda().eval()

    dav2.infer_image(bgr_frames[0], args.input_size)
    d_fp32, sec_32, peak_32 = cuda_stats(
        torch,
        lambda: np.stack([dav2.infer_image(b, args.input_size) for b in bgr_frames]),
    )
    report['runs']['dav2_fp32'] = {
        'precision': 'fp32',
        'warmup': '1 frame',
        'ms_per_frame': 1000.0 * sec_32 / len(frames),
        'peak_MiB': peak_32,
        **temporal_diag(d_fp32, warps, masks),
    }

    def run_dav2_fp16():
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
            return np.stack([dav2.infer_image(b, args.input_size) for b in bgr_frames])

    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
        dav2.infer_image(bgr_frames[0], args.input_size)
    d_fp16, sec_16, peak_16 = cuda_stats(torch, run_dav2_fp16)
    report['runs']['dav2_fp16'] = {
        'precision': 'fp16 autocast',
        'warmup': '1 frame',
        'ms_per_frame': 1000.0 * sec_16 / len(frames),
        'peak_MiB': peak_16,
        'mean_abs_diff_vs_fp32': float(np.mean(np.abs(d_fp16 - d_fp32))),
        **temporal_diag(d_fp16, warps, masks),
    }
    del dav2
    torch.cuda.empty_cache()

    # 2. VDA FP16 autocast (with matched warm-up pass before timing)
    vda = VideoDepthAnything(**VITS, metric=False)
    vda.load_state_dict(torch.load(args.vda_ckpt, map_location='cpu', weights_only=True), strict=True)
    vda = vda.cuda().eval()

    vda.infer_video_depth(frames[: min(16, len(frames))], fps, input_size=args.input_size, device='cuda', fp32=False)
    (d_vda, _), sec_vda, peak_vda = cuda_stats(
        torch,
        lambda: vda.infer_video_depth(frames, fps, input_size=args.input_size, device='cuda', fp32=False),
    )
    report['runs']['vda_fp16'] = {
        'precision': 'fp16 autocast (offline clip)',
        'warmup': '16-frame clip pass',
        'ms_per_frame': 1000.0 * sec_vda / len(frames),
        'peak_MiB': peak_vda,
        **temporal_diag(d_vda, warps, masks),
    }

    (args.out / 'video_efficiency_fair.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
