"""Part 1b + 2b: frame-wise DAV2-S vs Video Depth Anything-S on the same frames.

Both outputs are RELATIVE depth (disparity-like, larger = nearer). Colors never mean meters.
Each method gets ONE normalization fixed over the whole clip, so flicker stays visible.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
VITS = {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]}
METHODS = {'dav2': 'Frame-wise DAV2-S', 'vda': 'Video Depth Anything-S'}


def cuda_stats(torch, fn):
    """Run fn, return (result, seconds, peak_MiB). Synchronizes so GPU time is counted."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, time.perf_counter() - started, torch.cuda.max_memory_allocated() / 2 ** 20


def infer(args):
    import torch
    sys.path[:0] = [str(args.vda_repo), str(args.dav2_repo)]
    from utils.dc_utils import read_video_frames            # Video-Depth-Anything
    from video_depth_anything.video_depth import VideoDepthAnything
    from depth_anything_v2.dpt import DepthAnythingV2

    # VDA's own reader defines "the frames": first max_len frames, original fps, long side <= max_res.
    frames, fps = read_video_frames(str(args.video), args.frames, -1, args.max_res)
    print(f'{len(frames)} frames, {frames.shape[2]}x{frames.shape[1]}, {fps:.2f} fps', flush=True)
    stats = {'frames': int(len(frames)), 'frame_hw': list(frames.shape[1:3]), 'fps': float(fps),
             'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
             'input_size': args.input_size, 'max_res': args.max_res}

    dav2 = DepthAnythingV2(**VITS)
    dav2.load_state_dict(torch.load(args.dav2_ckpt, map_location='cpu', weights_only=True))
    dav2 = dav2.cuda().eval()
    dav2.infer_image(frames[0][..., ::-1].copy(), args.input_size)  # warm-up, not timed
    # infer_image expects BGR; read_video_frames returns RGB. Official DAV2 runs FP32.
    dav2_depth, seconds, peak = cuda_stats(torch, lambda: np.stack(
        [dav2.infer_image(f[..., ::-1].copy(), args.input_size) for f in frames]))
    stats['dav2'] = {'precision': 'fp32', 'ms_per_frame': 1000 * seconds / len(frames), 'peak_MiB': peak}
    del dav2
    torch.cuda.empty_cache()

    vda = VideoDepthAnything(**VITS, metric=False)
    vda.load_state_dict(torch.load(args.vda_ckpt, map_location='cpu', weights_only=True), strict=True)
    vda = vda.cuda().eval()
    # Default FP16 autocast, offline inference over the whole clip (course resource rule).
    (vda_depth, _), seconds, peak = cuda_stats(torch, lambda: vda.infer_video_depth(
        frames, fps, input_size=args.input_size, device='cuda', fp32=False))
    stats['vda'] = {'precision': 'fp16 autocast', 'ms_per_frame': 1000 * seconds / len(frames), 'peak_MiB': peak}

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / 'frames_rgb.npz', frames=frames)
    np.savez_compressed(args.out / 'dav2_relative_depth.npz', depth=dav2_depth.astype(np.float32))
    np.savez_compressed(args.out / 'vda_relative_depth.npz', depth=vda_depth.astype(np.float32))
    (args.out / 'run.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    print(json.dumps(stats, indent=2), flush=True)


def flow_to_previous(frames, max_fb_px=1.0):
    """For each t >= 1: a function warping a map from frame t-1 into frame t, and a validity mask."""
    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    h, w = gray[0].shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    flow = lambda a, b: cv2.calcOpticalFlowFarneback(a, b, None, .5, 3, 15, 3, 5, 1.2, 0)
    warps, masks = [], []
    for t in range(1, len(gray)):
        back = flow(gray[t], gray[t - 1])        # pixel in t -> its position in t-1
        fwd = flow(gray[t - 1], gray[t])
        map_x, map_y = xs + back[..., 0], ys + back[..., 1]
        fwd_there = cv2.remap(fwd, map_x, map_y, cv2.INTER_LINEAR)
        inside = (map_x >= 0) & (map_x <= w - 1) & (map_y >= 0) & (map_y <= h - 1)
        masks.append(inside & (np.linalg.norm(back + fwd_there, axis=-1) < max_fb_px))
        warps.append(lambda m, mx=map_x, my=map_y: cv2.remap(m.astype(np.float32), mx, my, cv2.INTER_LINEAR))
    return warps, masks


def colorize(depth, lo, hi):
    lut = (plt.get_cmap('inferno')(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
    index = np.clip((depth - lo) / (hi - lo), 0, 1) * 255
    return lut[index.astype(np.uint8)]


def label(image, text):
    image = image.copy()
    cv2.rectangle(image, (0, 0), (image.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(image, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
    return image


def write_video(path, images, fps):
    try:
        import imageio.v2 as imageio  # H.264: plays in PowerPoint / browsers
        with imageio.get_writer(path, fps=fps, codec='libx264', quality=8, macro_block_size=1) as writer:
            for image in images:
                writer.append_data(image)
    except Exception as error:  # fall back to OpenCV mp4v
        print(f'imageio failed ({error}); using OpenCV mp4v', flush=True)
        h, w = images[0].shape[:2]
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        for image in images:
            writer.write(image[..., ::-1])
        writer.release()


def render(args):
    frames = np.load(args.out / 'frames_rgb.npz')['frames']
    fps = json.loads((args.out / 'run.json').read_text())['fps']
    depth = {k: np.load(args.out / f'{k}_relative_depth.npz')['depth'] for k in METHODS}
    # One (lo, hi) per method over ALL frames -- never per-frame normalization.
    bounds = {k: tuple(float(v) for v in np.percentile(d, [2, 98])) for k, d in depth.items()}
    color = {k: colorize(d, *bounds[k]) for k, d in depth.items()}

    panels = [np.concatenate([label(frames[t], f'RGB  frame {t}'),
                              label(color['dav2'][t], 'Frame-wise DAV2-S (relative)'),
                              label(color['vda'][t], 'Video Depth Anything-S (relative)')], axis=1)
              for t in range(len(frames))]
    write_video(args.out / 'side_by_side.mp4', panels, fps)

    # Static figure for slides: 4 frames x (RGB, DAV2, VDA).
    picks = np.linspace(0, len(frames) - 1, 4).round().astype(int)
    fig, axes = plt.subplots(3, 4, figsize=(16, 7), constrained_layout=True)
    for col, t in enumerate(picks):
        for row, (image, name) in enumerate([(frames[t], 'RGB'), (color['dav2'][t], METHODS['dav2']),
                                             (color['vda'][t], METHODS['vda'])]):
            axes[row, col].imshow(image)
            axes[row, col].set_xticks([]), axes[row, col].set_yticks([])
            if col == 0:
                axes[row, col].set_ylabel(name)
        axes[0, col].set_title(f'frame {t}')
    fig.suptitle('Relative depth, fixed per-method normalization over the clip (bright = near)')
    fig.savefig(args.out / 'frame_grid.png', dpi=150)
    plt.close(fig)

    # Temporal diagnostics. x-t slice: one image row stacked over time; flicker = horizontal streaks.
    row = frames.shape[1] // 2 if args.slice_row is None else args.slice_row
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), constrained_layout=True)
    axes[0].imshow(frames[:, row], aspect='auto')
    axes[0].set_title(f'RGB, row {row} over time')
    for axis, k in zip(axes[1:], METHODS):
        axis.imshow(color[k][:, row], aspect='auto')
        axis.set_title(f'{METHODS[k]}, row {row} over time')
    for axis in axes:
        axis.set_xlabel('x (pixels)'), axis.set_ylabel('frame')
    fig.savefig(args.out / 'xt_slice.png', dpi=150)
    plt.close(fig)

    # Raw |D(t) - D(t-1)| is dominated by camera motion on this clip, so compensate it:
    # warp D(t-1) into frame t with RGB optical flow and compare only where the flow passes a
    # forward-backward check (rejects inconsistent matches, including some occlusions).
    # The same flow/mask is used for both methods; its errors can affect them differently.
    # Diagnostic only: Farneback flow has its own errors; not a ground-truth temporal error.
    warps, masks = flow_to_previous(frames)
    fig, axis = plt.subplots(figsize=(8, 3.5), constrained_layout=True)
    summary = {'valid_flow_fraction': float(np.mean([m.mean() for m in masks]))}
    for k, d in depth.items():
        lo, hi = bounds[k]
        n = np.clip((d - lo) / (hi - lo), 0, 1)
        raw = np.abs(np.diff(n, axis=0)).mean(axis=(1, 2))
        warped = np.array([np.abs(n[t] - warp(n[t - 1]))[m].mean()
                           for t, warp, m in zip(range(1, len(n)), warps, masks)])
        summary[k] = {'norm_bounds_p2_p98': bounds[k], 'mean_abs_frame_change': float(raw.mean()),
                      'mean_flow_warped_error': float(warped.mean())}
        axis.plot(np.arange(1, len(n)), warped, label=METHODS[k])
    axis.set_xlabel('frame t'), axis.set_ylabel('|D(t) - warp(D(t-1))|, normalized')
    axis.set_title('Flow-warped temporal error (lower = more stable)')
    axis.legend()
    fig.savefig(args.out / 'temporal_change.png', dpi=150)
    plt.close(fig)
    (args.out / 'render.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', type=Path)
    parser.add_argument('--dav2-repo', type=Path, default=ROOT / 'third_party' / 'Depth-Anything-V2')
    parser.add_argument('--vda-repo', type=Path, default=ROOT / 'third_party' / 'Video-Depth-Anything')
    parser.add_argument('--dav2-ckpt', type=Path)
    parser.add_argument('--vda-ckpt', type=Path)
    parser.add_argument('--out', type=Path, default=ROOT / 'outputs' / 'video')
    parser.add_argument('--frames', type=int, default=100)
    parser.add_argument('--max-res', type=int, default=640)
    parser.add_argument('--input-size', type=int, default=518, help='Shared by both models')
    parser.add_argument('--slice-row', type=int)
    parser.add_argument('--render-only', action='store_true', help='Re-render from saved npz, no GPU')
    args = parser.parse_args()
    if not args.render_only:
        if not (args.video and args.dav2_ckpt and args.vda_ckpt):
            parser.error('--video, --dav2-ckpt and --vda-ckpt are required unless --render-only')
        infer(args)
    render(args)


if __name__ == '__main__':
    main()
