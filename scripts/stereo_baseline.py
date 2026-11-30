"""Readable CPU baseline. Ground truth is used only after prediction, for evaluation."""
import argparse
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

def find_scenes(data_root):
    # Course PDFs use trainQ; the server archive uses trainingQ. Exclude testQ.
    return sorted(p.parent for p in data_root.rglob('calib.txt')
                  if {'trainQ', 'trainingQ'}.intersection(p.parts))

def read_pfm(path):
    with open(path, 'rb') as stream:
        def line():
            value = stream.readline()
            while value.startswith(b'#') or not value.strip():
                if not value:
                    raise ValueError('Unexpected end of PFM')
                value = stream.readline()
            return value.strip()
        if line() != b'Pf':
            raise ValueError('Expected grayscale PFM')
        width, height = map(int, line().split())
        scale = float(line())
        values = np.fromfile(stream, dtype='<f4' if scale < 0 else '>f4')
    # Only the sign of scale matters (endianness). The course GT files store
    # scale=-1/255; multiplying by it would shrink disparities by 255x.
    return np.flipud(values.reshape(height, width)).copy()

def calibration(path):
    fields = dict(line.split('=', 1) for line in path.read_text().splitlines() if '=' in line)
    camera = np.array([[float(v) for v in row.split()]
                       for row in fields['cam0'].strip('[]').split(';')])
    return camera[0, 0], float(fields['baseline']), float(fields['doffs']), fields

def predict(left, right, num_disparities=128):
    # numDisparities must be divisible by 16. Inputs remain at trainQ resolution.
    if num_disparities <= 0 or num_disparities % 16:
        raise ValueError('num_disparities must be a positive multiple of 16')
    if left.shape != right.shape or left.shape[1] <= num_disparities:
        raise ValueError('Stereo image sizes must match and width must exceed disparity range')
    block = 5
    model = cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=num_disparities, blockSize=block,
        P1=8 * block ** 2, P2=32 * block ** 2,
        disp12MaxDiff=1, uniquenessRatio=10,
        speckleWindowSize=100, speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    # OpenCV stores disparity with four fractional bits, not directly in pixels.
    disparity = model.compute(left, right).astype(np.float32) / 16.0
    valid = np.isfinite(disparity) & (disparity > 0)
    return disparity, valid

def depth_meters(disparity, valid, focal_px, baseline_mm, doffs_px):
    valid = valid & np.isfinite(disparity) & ((disparity + doffs_px) > 0)
    depth = np.full(disparity.shape, np.nan, dtype=np.float32)
    depth[valid] = focal_px * baseline_mm / (disparity[valid] + doffs_px) / 1000.0
    return depth

def evaluate(disparity, valid, ground_truth):
    gt_valid = np.isfinite(ground_truth) & (ground_truth > 0)
    overlap = gt_valid & valid
    return {
        'mae_valid_predictions_px': float(np.abs(disparity[overlap] - ground_truth[overlap]).mean()) if overlap.any() else None,
        'valid_prediction_fraction_on_gt': float(overlap.sum() / gt_valid.sum()) if gt_valid.any() else None,
        'gt_valid_pixels': int(gt_valid.sum()),
        'evaluated_pixels': int(overlap.sum()),
    }

def visualize(left, right, disparity, valid, depth, gt, output):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    values = [left, right, np.where(valid, disparity, np.nan), depth, ~valid, gt]
    titles = ['Left image', 'Right image', 'Predicted disparity (px)',
              'Depth (meters)', 'Invalid prediction mask (white)', 'GT disparity (px)']
    finite_gt = gt[np.isfinite(gt) & (gt > 0)]
    upper = float(np.percentile(finite_gt, 99)) if finite_gt.size else 1
    for i, (axis, value, title) in enumerate(zip(axes.flat, values, titles)):
        options = {'vmin': 0, 'vmax': upper} if i in (2, 5) else {}
        im = axis.imshow(value, cmap='gray' if i in (0, 1, 4) else 'viridis', **options)
        axis.set_title(title)
        axis.axis('off')
        if i in (2, 3, 5):
            fig.colorbar(im, ax=axis, shrink=.75)
    fig.savefig(output, dpi=150)
    plt.close(fig)

def synthetic_check(output):
    # Independent known geometry: right image shifted left by exactly 24 pixels.
    rng = np.random.default_rng(42)
    left = rng.integers(0, 256, (160, 320), dtype=np.uint8)
    right = rng.integers(0, 256, left.shape, dtype=np.uint8)
    shift = 24
    right[:, :-shift] = left[:, shift:]
    disparity, valid = predict(left, right, 64)
    interior = np.zeros(left.shape, dtype=bool)
    interior[10:-10, 80:-35] = True
    mask = interior & valid
    depth = depth_meters(disparity, valid, 800, 120, 8)
    median_d = float(np.median(disparity[mask]))
    median_z = float(np.median(depth[mask]))
    coverage = float(mask.sum() / interior.sum())
    assert abs(median_d - 24) < .25, median_d
    assert abs(median_z - 3.0) < .04, median_z
    assert coverage > .9, coverage
    results = {'synthetic_only': True, 'expected_disparity_px': 24,
               'median_disparity_px': median_d, 'expected_depth_m': 3,
               'median_depth_m': median_z, 'interior_valid_fraction': coverage}
    output.mkdir(parents=True, exist_ok=True)
    (output / 'synthetic_check.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    visualize(left, right, disparity, valid, depth, np.full(left.shape, 24.), output / 'synthetic_check.png')
    print(json.dumps(results, indent=2))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs' / 'stereo')
    parser.add_argument('--scene', help='Optional exact scene directory name; omit for all trainQ scenes')
    parser.add_argument('--num-disparities', type=int, default=128,
                        help='Fixed across scenes; does not use GT or calib ndisp to choose the range')
    parser.add_argument('--synthetic-check', action='store_true')
    args = parser.parse_args()
    if args.synthetic_check:
        synthetic_check(args.output)
        return
    scenes = find_scenes(args.data_root)
    if args.scene:
        scenes = [p for p in scenes if p.name == args.scene]
    if not scenes:
        parser.error('No trainQ/trainingQ scenes found. Copy the course training data or run scripts/download_middlebury.py.')
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for scene in scenes:
        left = cv2.imread(str(scene / 'im0.png'), cv2.IMREAD_GRAYSCALE)
        right = cv2.imread(str(scene / 'im1.png'), cv2.IMREAD_GRAYSCALE)
        if left is None or right is None:
            raise FileNotFoundError(f'Missing stereo image: {scene}')
        focal, baseline, doffs, _ = calibration(scene / 'calib.txt')
        started = time.perf_counter()
        disparity, valid = predict(left, right, args.num_disparities)
        elapsed = time.perf_counter() - started
        depth = depth_meters(disparity, valid, focal, baseline, doffs)
        gt = read_pfm(scene / 'disp0GT.pfm')
        if gt.shape != disparity.shape:
            raise ValueError('GT and trainQ image shapes differ')
        row = {'scene': scene.name, **evaluate(disparity, valid, gt), 'match_seconds': elapsed}
        rows.append(row)
        np.savez_compressed(args.output / f'{scene.name}.npz', disparity_px=disparity,
                            valid=valid, depth_m=depth)
        visualize(left, right, disparity, valid, depth, gt, args.output / f'{scene.name}.png')
        print(json.dumps(row), flush=True)
    with (args.output / 'metrics.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    metadata = {'opencv': cv2.__version__, 'numpy': np.__version__,
                'num_disparities': args.num_disparities, 'block_size': 5,
                'invalid_rule': 'Nonfinite or disparity <= 0. MAE excludes invalid predictions; coverage reported separately.',
                'timing': 'CPU matching only; excludes I/O, depth conversion and plotting',
                'scenes': len(rows), 'all_15_scenes_present': len(rows) == 15,
                'per_scene_metrics': rows}
    (args.output / 'run.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()
