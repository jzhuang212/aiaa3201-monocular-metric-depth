"""Part 2a: zero-shot metric depth (UniDepthV2) on NYU Depth V2, course protocol.

Protocol: prediction at 480x640, crop [45:471, 41:601], GT in [0.001, 10] m, prediction clipped
to the same range, per-image AbsRel / RMSE / delta1 averaged equally. No scale alignment.
--scale exists only for Part 3 (a global factor fitted on the TRAIN split, then frozen).
"""
import argparse
import csv
import json
from pathlib import Path
import time
import warnings

import cv2
import h5py
import numpy as np
import scipy.io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CROP = (slice(45, 471), slice(41, 601))
MIN_D, MAX_D = 1e-3, 10.0


def metrics(pred, gt):
    pred, gt = pred[CROP], gt[CROP]
    valid = (gt >= MIN_D) & (gt <= MAX_D)
    p, g = np.clip(pred[valid], MIN_D, MAX_D), gt[valid]
    return {'abs_rel': float(np.mean(np.abs(p - g) / g)),
            'rmse': float(np.sqrt(np.mean((p - g) ** 2))),
            'delta1': float(np.mean(np.maximum(p / g, g / p) < 1.25)),
            # Diagnostic for scale error (not a course metric): median pred/gt on valid pixels.
            'median_ratio': float(np.median(p / g))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--nyu-mat', type=Path, default=ROOT / 'data' / 'nyu' / 'nyu_depth_v2_labeled.mat')
    parser.add_argument('--splits', type=Path, default=ROOT / 'data' / 'nyu' / 'splits.mat')
    parser.add_argument('--split', choices=['test', 'train'], default='test')
    parser.add_argument('--model', default='lpiccinelli/unidepth-v2-vits14',
                        help='HF repo id or local dir with config.json + model.safetensors')
    parser.add_argument('--scale', type=float, default=1.0, help='Part 3 only; fit on train split')
    parser.add_argument('--limit', type=int, help='Debug: first N images only')
    parser.add_argument('--out', type=Path, default=ROOT / 'outputs' / 'nyu_unidepth')
    args = parser.parse_args()

    import torch
    from unidepth.models import UniDepthV2
    warnings.filterwarnings('ignore', message='.*resolution_level not set.*')
    model = UniDepthV2.from_pretrained(args.model).cuda().eval()  # default pixel bounds

    key = {'test': 'testNdxs', 'train': 'trainNdxs'}[args.split]
    indices = scipy.io.loadmat(args.splits)[key].ravel().astype(int) - 1  # MATLAB 1-based
    if args.limit:
        indices = indices[:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)

    rows, preds, times = [], [], []
    with h5py.File(args.nyu_mat, 'r') as f:
        images, depths = f['images'], f['depths']
        warm = torch.from_numpy(images[indices[0]].transpose(2, 1, 0).copy()).permute(2, 0, 1)
        model.infer(warm)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for n, i in enumerate(indices):
            rgb = images[i].transpose(2, 1, 0)          # 480x640x3 uint8, RGB
            gt = depths[i].T.astype(np.float32)         # 480x640, meters (filled)
            tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)
            torch.cuda.synchronize()
            started = time.perf_counter()
            out = model.infer(tensor)                   # RGB only: no intrinsics given
            torch.cuda.synchronize()
            times.append(time.perf_counter() - started)
            pred = out['depth'][0, 0].float().cpu().numpy()
            if pred.shape != gt.shape:
                pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
            pred = pred * args.scale
            rows.append({'index0': int(i), **metrics(pred, gt)})
            preds.append(pred.astype(np.float16))
            if n % 50 == 0:
                print(n, rows[-1], flush=True)
        peak = torch.cuda.max_memory_allocated() / 2 ** 20

        mean = {k: float(np.mean([r[k] for r in rows])) for k in ('abs_rel', 'rmse', 'delta1')}
        summary = {'split': args.split, 'images': len(rows), 'model': args.model, 'scale': args.scale,
                   **mean, 'median_of_median_ratio': float(np.median([r['median_ratio'] for r in rows])),
                   'ms_per_image': 1000 * float(np.mean(times)), 'peak_MiB': peak,
                   'precision': 'fp16 autocast (UniDepthV2.infer default)', 'input': '480x640 RGB, no intrinsics',
                   'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__}
        (args.out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        with (args.out / 'per_image.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        np.savez_compressed(args.out / 'pred_depth_fp16.npz', index0=indices, depth=np.stack(preds))
        print(json.dumps(summary, indent=2))

        # Qualitative: best / median / worst by evaluated AbsRel. Within each row,
        # GT/prediction share [0, GT-crop p99]; the range differs between rows.
        # Full-frame error visualization is not the cropped/masked metric domain.
        order = np.argsort([r['abs_rel'] for r in rows])
        picks = {'best': order[0], 'median': order[len(order) // 2], 'worst': order[-1]}
        fig, axes = plt.subplots(3, 4, figsize=(16, 9.5), constrained_layout=True)
        for row, (name, n) in enumerate(picks.items()):
            i = indices[n]
            rgb, gt, pred = images[i].transpose(2, 1, 0), depths[i].T, preds[n].astype(np.float32)
            err = np.abs(np.clip(pred, MIN_D, MAX_D) - gt) / np.maximum(gt, MIN_D)
            hi = float(np.percentile(gt[CROP], 99))
            panels = [(rgb, None), (gt, ('viridis', 0, hi)), (pred, ('viridis', 0, hi)), (err, ('magma', 0, .5))]
            for col, (image, style) in enumerate(panels):
                axis = axes[row, col]
                im = axis.imshow(image) if style is None else axis.imshow(image, cmap=style[0], vmin=style[1], vmax=style[2])
                if style is not None:
                    fig.colorbar(im, ax=axis, shrink=.8)
                axis.axis('off')
            r = rows[n]
            axes[row, 0].set_title(f'{name}: NYU #{i}')
            axes[row, 1].set_title('GT depth (m)')
            axes[row, 2].set_title(f'UniDepthV2-S (m)  AbsRel {r["abs_rel"]:.3f}')
            axes[row, 3].set_title(f'|pred-gt|/gt   median pred/gt {r["median_ratio"]:.2f}')
        fig.savefig(args.out / 'qualitative.png', dpi=130)
        plt.close(fig)

    # Scale diagnostic: if most images sit off 1.0 in the same direction, a global scale (Part 3 B) can help.
    fig, axis = plt.subplots(figsize=(7, 3.5), constrained_layout=True)
    axis.hist([r['median_ratio'] for r in rows], bins=40)
    axis.axvline(1.0, color='k', linestyle='--')
    axis.set_xlabel('per-image median(pred / GT)'), axis.set_ylabel('images')
    axis.set_title(f'UniDepthV2-S scale error on NYU {args.split} ({len(rows)} images)')
    fig.savefig(args.out / 'scale_ratio_hist.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()
