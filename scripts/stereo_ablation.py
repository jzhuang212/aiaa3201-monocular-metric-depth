"""Comprehensive Middlebury v3 trainQ (15 scenes) stereo ablation & LRC diagnostic.

Uses only stdlib + numpy + cv2 + PIL (no matplotlib dependency) so it runs cleanly
in the local CPU environment. Evaluates:
1. Matcher family & mode: StereoBM vs StereoSGBM (3-way, 5-dir SGBM, 8-dir full HH).
2. Block size sweep: {3, 5, 7, 9, 11}.
3. Disparity search range sweep: {64, 96, 128, 160, 192}.
4. Explicit Left-Right Consistency (LRC) threshold sweep: {0.5, 1.0, 2.0, 4.0, inf} px,
   quantifying both pixel disparity MAE, metric depth MAE (m), and valid coverage.
5. Visual comparison sheet on Adirondack (well-textured) vs PianoL (low-texture failure).
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]


def find_scenes(data_root):
    return sorted(
        p.parent for p in data_root.rglob('calib.txt')
        if {'trainQ', 'trainingQ'}.intersection(p.parts)
    )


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
    return np.flipud(values.reshape(height, width)).copy()


def calibration(path):
    fields = dict(line.split('=', 1) for line in path.read_text(encoding='utf-8').splitlines() if '=' in line)
    camera = np.array([[float(v) for v in row.split()] for row in fields['cam0'].strip('[]').split(';')])
    return float(camera[0, 0]), float(fields['baseline']), float(fields['doffs'])


def run_sgbm(left, right, num_disp=128, block=5, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY, disp12=-1):
    matcher = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disp,
        blockSize=block,
        P1=8 * block * block,
        P2=32 * block * block,
        disp12MaxDiff=disp12,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        mode=mode,
    )
    disp = matcher.compute(left, right).astype(np.float32) / 16.0
    valid = np.isfinite(disp) & (disp > 0)
    return disp, valid


def run_bm(left, right, num_disp=128, block=9):
    matcher = cv2.StereoBM_create(numDisparities=num_disp, blockSize=block)
    disp = matcher.compute(left, right).astype(np.float32) / 16.0
    valid = np.isfinite(disp) & (disp > 0)
    return disp, valid


def explicit_lrc_mask(left, right, disp_l, valid_l, num_disp=128, block=5, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY, thr_px=1.0):
    """Compute right-view disparity via horizontally flipped stereo pair and apply |dL - dR| <= thr_px."""
    left_f = np.ascontiguousarray(right[:, ::-1])
    right_f = np.ascontiguousarray(left[:, ::-1])
    disp_rf, valid_rf = run_sgbm(left_f, right_f, num_disp=num_disp, block=block, mode=mode, disp12=-1)
    disp_r = np.ascontiguousarray(disp_rf[:, ::-1])
    valid_r = np.ascontiguousarray(valid_rf[:, ::-1])

    h, w = disp_l.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    xr = np.round(xs - disp_l).astype(np.int32)
    inside = valid_l & (xr >= 0) & (xr < w)
    xr_clip = np.clip(xr, 0, w - 1)
    matched_r = disp_r[ys.astype(np.int32), xr_clip]
    r_ok = valid_r[ys.astype(np.int32), xr_clip]
    consistent = inside & r_ok & (np.abs(disp_l - matched_r) <= float(thr_px))
    return consistent


def eval_scene(disp, valid, gt_disp, focal, baseline, doffs):
    gt_valid = np.isfinite(gt_disp) & (gt_disp > 0)
    overlap = gt_valid & valid
    if not np.any(overlap):
        return {'mae_px': None, 'bad2_pct': None, 'depth_mae_m': None, 'coverage_pct': 0.0}
    err_px = np.abs(disp[overlap] - gt_disp[overlap])
    z_pred = focal * baseline / (disp[overlap] + doffs) / 1000.0
    z_gt = focal * baseline / (gt_disp[overlap] + doffs) / 1000.0
    # Clip extreme far stereo outliers at 10m for interpretable metric depth error
    z_err = np.abs(np.clip(z_pred, 0.0, 10.0) - np.clip(z_gt, 0.0, 10.0))
    return {
        'mae_px': float(err_px.mean()),
        'bad2_pct': 100.0 * float((err_px > 2.0).mean()),
        'depth_mae_m': float(z_err.mean()),
        'coverage_pct': 100.0 * float(overlap.sum() / gt_valid.sum()),
    }


def colorize_disp(disp, valid, vmax):
    norm = np.clip(disp / max(vmax, 1e-3), 0.0, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_VIRIDIS)
    rgb = bgr[..., ::-1].copy()
    rgb[~valid] = np.array([25, 25, 25], dtype=np.uint8)
    return rgb


def add_title_bar(rgb_u8, title):
    h, w = rgb_u8.shape[:2]
    bar = np.full((28, w, 3), 245, dtype=np.uint8)
    canvas = Image.fromarray(np.concatenate([bar, rgb_u8], axis=0))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), title, fill=(15, 15, 15))
    return np.asarray(canvas)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data')
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()

    scenes = find_scenes(args.data_root)
    if len(scenes) != 15:
        raise SystemExit(f'Expected 15 trainQ scenes under {args.data_root}, found {len(scenes)}')
    args.out_dir.mkdir(parents=True, exist_ok=True)

    loaded = []
    for sc in scenes:
        left = cv2.imread(str(sc / 'im0.png'), cv2.IMREAD_GRAYSCALE)
        right = cv2.imread(str(sc / 'im1.png'), cv2.IMREAD_GRAYSCALE)
        gt = read_pfm(sc / 'disp0GT.pfm')
        focal, baseline, doffs = calibration(sc / 'calib.txt')
        loaded.append({
            'name': sc.name,
            'left': left,
            'right': right,
            'gt': gt,
            'focal': focal,
            'baseline': baseline,
            'doffs': doffs,
        })

    def eval_config(tag, group, fn):
        per_sc = []
        times = []
        for item in loaded:
            t0 = time.perf_counter()
            disp, valid = fn(item['left'], item['right'])
            times.append(time.perf_counter() - t0)
            per_sc.append(eval_scene(disp, valid, item['gt'], item['focal'], item['baseline'], item['doffs']))
        return {
            'config': tag,
            'group': group,
            'mae_px': float(np.mean([r['mae_px'] for r in per_sc])),
            'bad2_pct': float(np.mean([r['bad2_pct'] for r in per_sc])),
            'depth_mae_m': float(np.mean([r['depth_mae_m'] for r in per_sc])),
            'coverage_pct': float(np.mean([r['coverage_pct'] for r in per_sc])),
            'ms_per_scene': 1000.0 * float(np.mean(times)),
        }

    ablation_rows = []

    # 1. Matcher & SGBM mode comparison (at block=5 for SGBM, block=9/15 for BM, num_disp=128)
    ablation_rows.append(eval_config('StereoBM (block=9, ndisp=128)', 'matcher', lambda l, r: run_bm(l, r, 128, 9)))
    ablation_rows.append(eval_config('StereoBM (block=15, ndisp=128)', 'matcher', lambda l, r: run_bm(l, r, 128, 15)))
    ablation_rows.append(eval_config('SGBM-3Way (block=5, ndisp=128, disp12=1) [Baseline]', 'matcher',
                                     lambda l, r: run_sgbm(l, r, 128, 5, cv2.STEREO_SGBM_MODE_SGBM_3WAY, disp12=1)))
    ablation_rows.append(eval_config('SGBM-5Dir (block=5, ndisp=128, disp12=1)', 'matcher',
                                     lambda l, r: run_sgbm(l, r, 128, 5, cv2.STEREO_SGBM_MODE_SGBM, disp12=1)))
    ablation_rows.append(eval_config('SGBM-HH8Dir (block=5, ndisp=128, disp12=1)', 'matcher',
                                     lambda l, r: run_sgbm(l, r, 128, 5, cv2.STEREO_SGBM_MODE_HH, disp12=1)))

    # 2. Block size sweep (SGBM-3Way, ndisp=128, disp12=1)
    for b in (3, 5, 7, 9, 11):
        ablation_rows.append(eval_config(f'SGBM-3Way block={b} (ndisp=128)', 'block_size',
                                         lambda l, r, blk=b: run_sgbm(l, r, 128, blk, cv2.STEREO_SGBM_MODE_SGBM_3WAY, disp12=1)))

    # 3. Disparity search range sweep (SGBM-3Way, block=5, disp12=1)
    for nd in (64, 96, 128, 160, 192):
        ablation_rows.append(eval_config(f'SGBM-3Way ndisp={nd} (block=5)', 'num_disparities',
                                         lambda l, r, n=nd: run_sgbm(l, r, n, 5, cv2.STEREO_SGBM_MODE_SGBM_3WAY, disp12=1)))

    # 4. Explicit Left-Right Consistency (LRC) threshold Pareto curve (on HH8Dir & 3Way, block=5, ndisp=128)
    ablation_rows.append(eval_config('SGBM-HH8Dir No-LRC (disp12=off)', 'lrc_pareto',
                                     lambda l, r: run_sgbm(l, r, 128, 5, cv2.STEREO_SGBM_MODE_HH, disp12=-1)))
    for thr in (4.0, 2.0, 1.0, 0.5):
        def _lrc_fn(l, r, t=thr):
            d_l, v_l = run_sgbm(l, r, 128, 5, cv2.STEREO_SGBM_MODE_HH, disp12=-1)
            v_lrc = explicit_lrc_mask(l, r, d_l, v_l, 128, 5, cv2.STEREO_SGBM_MODE_HH, thr_px=t)
            return d_l, v_lrc
        ablation_rows.append(eval_config(f'SGBM-HH8Dir Explicit-LRC <= {thr}px', 'lrc_pareto', _lrc_fn))

    with (args.out_dir / 'stereo_ablation.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(ablation_rows[0].keys()))
        w.writeheader()
        w.writerows(ablation_rows)

    # Per-scene comparison: Baseline (3Way, disp12=1) vs Best-Accuracy (HH8Dir + Explicit LRC <= 1.0px)
    per_scene_comp = []
    for item in loaded:
        d_b, v_b = run_sgbm(item['left'], item['right'], 128, 5, cv2.STEREO_SGBM_MODE_SGBM_3WAY, disp12=1)
        mb = eval_scene(d_b, v_b, item['gt'], item['focal'], item['baseline'], item['doffs'])

        d_h, v_h0 = run_sgbm(item['left'], item['right'], 128, 5, cv2.STEREO_SGBM_MODE_HH, disp12=-1)
        v_h = explicit_lrc_mask(item['left'], item['right'], d_h, v_h0, 128, 5, cv2.STEREO_SGBM_MODE_HH, thr_px=1.0)
        mh = eval_scene(d_h, v_h, item['gt'], item['focal'], item['baseline'], item['doffs'])

        per_scene_comp.append({
            'scene': item['name'],
            'base_mae_px': mb['mae_px'],
            'base_cov_pct': mb['coverage_pct'],
            'base_depth_mae_m': mb['depth_mae_m'],
            'hh_lrc1_mae_px': mh['mae_px'],
            'hh_lrc1_cov_pct': mh['coverage_pct'],
            'hh_lrc1_depth_mae_m': mh['depth_mae_m'],
        })
    with (args.out_dir / 'per_scene_comparison.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(per_scene_comp[0].keys()))
        w.writeheader()
        w.writerows(per_scene_comp)

    # Visual comparison panel on Adirondack (good texture) vs PianoL (specular/low-texture failure)
    by_name = {it['name']: it for it in loaded}
    vis_rows = []
    target_w = 520
    for sc_name in ('Adirondack', 'PianoL'):
        it = by_name[sc_name]
        gt = it['gt']
        gt_v = np.isfinite(gt) & (gt > 0)
        vmax = float(np.percentile(gt[gt_v], 99))

        d_bm, v_bm = run_bm(it['left'], it['right'], 128, 9)
        d_b, v_b = run_sgbm(it['left'], it['right'], 128, 5, cv2.STEREO_SGBM_MODE_SGBM_3WAY, disp12=1)
        d_h, v_h0 = run_sgbm(it['left'], it['right'], 128, 5, cv2.STEREO_SGBM_MODE_HH, disp12=-1)
        v_h = explicit_lrc_mask(it['left'], it['right'], d_h, v_h0, 128, 5, cv2.STEREO_SGBM_MODE_HH, thr_px=1.0)

        m_bm = eval_scene(d_bm, v_bm, gt, it['focal'], it['baseline'], it['doffs'])
        m_b = eval_scene(d_b, v_b, gt, it['focal'], it['baseline'], it['doffs'])
        m_h = eval_scene(d_h, v_h, gt, it['focal'], it['baseline'], it['doffs'])

        rgb_left = cv2.cvtColor(it['left'], cv2.COLOR_GRAY2RGB)
        panels = [
            (rgb_left, f"{sc_name}: Left Rectified Input"),
            (colorize_disp(gt, gt_v, vmax), f"GT Disparity (0-{vmax:.0f}px)"),
            (colorize_disp(d_bm, v_bm, vmax), f"StereoBM ({m_bm['mae_px']:.2f}px, cov {m_bm['coverage_pct']:.0f}%)"),
            (colorize_disp(d_b, v_b, vmax), f"SGBM-3Way ({m_b['mae_px']:.2f}px, cov {m_b['coverage_pct']:.0f}%)"),
            (colorize_disp(d_h, v_h, vmax), f"HH8+LRC1 ({m_h['mae_px']:.2f}px, cov {m_h['coverage_pct']:.0f}%)"),
        ]
        target_h = int(round(rgb_left.shape[0] * (target_w / rgb_left.shape[1])))
        resized = [
            add_title_bar(cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA), ttl)
            for img, ttl in panels
        ]
        vis_rows.append(np.concatenate(resized, axis=1))

    vis_sheet = np.concatenate(vis_rows, axis=0)
    Image.fromarray(vis_sheet).save(args.out_dir / 'stereo_ablation_qualitative.png')

    summary = {
        'opencv': cv2.__version__,
        'numpy': np.__version__,
        'scenes': len(loaded),
        'baseline_repro': next(r for r in ablation_rows if '[Baseline]' in r['config']),
        'ablation_rows': ablation_rows,
    }
    (args.out_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
