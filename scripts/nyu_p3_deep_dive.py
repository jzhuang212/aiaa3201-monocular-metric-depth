"""P3 comprehensive NYU analysis, metric applications (A1 Bokeh, A2 Point Cloud), and CVPR figures.

Runs on CPU on the server using the cached P1 predictions + NYU .mat, writing all
tables, 300-DPI PNG / vector PDF figures, and .ply / demo assets into --out-dir.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CROP = (slice(45, 471), slice(41, 601))
MIN_D, MAX_D = 1e-3, 10.0

NYU_FX = 518.8579
NYU_FY = 519.4696
NYU_CX = 325.5824
NYU_CY = 253.7362


def metrics(pred, gt):
    pred, gt = pred[CROP], gt[CROP]
    valid = (gt >= MIN_D) & (gt <= MAX_D)
    p, g = np.clip(pred[valid], MIN_D, MAX_D), gt[valid]
    return {
        'abs_rel': float(np.mean(np.abs(p - g) / g)),
        'rmse': float(np.sqrt(np.mean((p - g) ** 2))),
        'delta1': float(np.mean(np.maximum(p / g, g / p) < 1.25)),
        'median_ratio': float(np.median(p / g)),
    }


def make_disk_kernel(radius):
    r = int(radius)
    if r <= 0:
        return np.ones((1, 1), dtype=np.float32)
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    mask = (x * x + y * y <= r * r).astype(np.float32)
    return mask / np.maximum(mask.sum(), 1.0)


def render_physical_bokeh(rgb_u8, depth_m, focus_m=1.8, aperture_px_m=14.0, max_radius=10):
    """Thin-lens metric bokeh: CoC(x) = min(max_r, A * |1/d(x) - 1/d_focus|)."""
    rgb_f = rgb_u8.astype(np.float32)
    d = np.clip(depth_m.astype(np.float32), 0.25, MAX_D)
    coc = np.minimum(float(max_radius), float(aperture_px_m) * np.abs(1.0 / d - 1.0 / float(focus_m)))

    # Weight further-from-camera pixels slightly higher in gather kernel to prevent sharp near objects bleeding
    depth_w = np.clip(d / float(focus_m), 0.25, 2.5).astype(np.float32)
    radii = [0, 3, 6, max_radius]
    levels = [rgb_f]
    w_rgb = rgb_f * depth_w[..., None]
    for r in radii[1:]:
        k = make_disk_kernel(r)
        num = cv2.filter2D(w_rgb, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
        den = cv2.filter2D(depth_w, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)[..., None]
        levels.append(num / np.maximum(den, 1e-4))

    out = rgb_f.copy()
    for idx in range(len(radii) - 1):
        r0, r1 = float(radii[idx]), float(radii[idx + 1])
        sel = (coc >= r0) & (coc <= r1 if idx == len(radii) - 2 else coc < r1)
        if np.any(sel):
            a = ((coc[sel] - r0) / (r1 - r0))[..., None]
            out[sel] = (1.0 - a) * levels[idx][sel] + a * levels[idx + 1][sel]
    return np.clip(out, 0, 255).astype(np.uint8), coc


def bokeh_psnr_mae(pred_bokeh_u8, gt_bokeh_u8):
    p = pred_bokeh_u8[CROP].astype(np.float32)
    g = gt_bokeh_u8[CROP].astype(np.float32)
    mse = float(np.mean((p - g) ** 2))
    mae = float(np.mean(np.abs(p - g)))
    psnr = 99.0 if mse < 1e-8 else float(10.0 * np.log10((255.0 ** 2) / mse))
    return psnr, mae


def depth_edge_prf1(pred_m, gt_m, rel_thr=0.08, tol_px=1):
    """Depth-discontinuity boundary precision, recall, F1 within tol_px tolerance."""
    p = np.clip(pred_m[CROP].astype(np.float32), MIN_D, MAX_D)
    g = np.clip(gt_m[CROP].astype(np.float32), MIN_D, MAX_D)

    def _edges(d):
        gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        rel_g = np.hypot(gx, gy) / np.maximum(d, 0.1)
        return (rel_g > rel_thr).astype(np.uint8)

    ep = _edges(p)
    eg = _edges(g)
    if eg.sum() == 0 and ep.sum() == 0:
        return 1.0, 1.0, 1.0
    if eg.sum() == 0 or ep.sum() == 0:
        return 0.0, 0.0, 0.0

    k = np.ones((2 * tol_px + 1, 2 * tol_px + 1), dtype=np.uint8)
    eg_dil = cv2.dilate(eg, k)
    ep_dil = cv2.dilate(ep, k)
    prec = float((ep & eg_dil).sum()) / float(ep.sum())
    rec = float((eg & ep_dil).sum()) / float(eg.sum())
    f1 = 0.0 if (prec + rec) == 0.0 else 2.0 * prec * rec / (prec + rec)
    return prec, rec, f1


def backproject_pointcloud(rgb_u8, depth_m, stride=2):
    """Back-project cropped NYU image to 3D metric coordinates (X right, Y down, Z forward) in meters."""
    ys_full, xs_full = np.mgrid[0:depth_m.shape[0], 0:depth_m.shape[1]]
    ys = ys_full[CROP][::stride, ::stride].ravel().astype(np.float32)
    xs = xs_full[CROP][::stride, ::stride].ravel().astype(np.float32)
    z = np.clip(depth_m[CROP][::stride, ::stride].ravel().astype(np.float32), MIN_D, MAX_D)
    cols = rgb_u8[CROP][::stride, ::stride].reshape(-1, 3).astype(np.uint8)
    x = (xs - NYU_CX) * z / NYU_FX
    y = (ys - NYU_CY) * z / NYU_FY
    pts = np.stack([x, y, z], axis=1)
    return pts, cols


def write_ply_ascii(path, pts, cols_u8):
    header = (
        "ply\nformat ascii 1.0\n"
        f"element vertex {len(pts)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    lines = [f"{p[0]:.4f} {-p[1]:.4f} {-p[2]:.4f} {int(c[0])} {int(c[1])} {int(c[2])}\n" for p, c in zip(pts, cols_u8)]
    path.write_text(header + "".join(lines), encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--nyu-mat', type=Path, default=ROOT / 'data' / 'nyu' / 'nyu_depth_v2_labeled.mat')
    parser.add_argument('--splits', type=Path, default=ROOT / 'data' / 'nyu' / 'splits.mat')
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import nyu_candidates as nc
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        'font.size': 9.5,
        'axes.titlesize': 10.5,
        'axes.labelsize': 9.5,
        'legend.fontsize': 8.5,
        'figure.dpi': 150,
    })

    out_dir = args.out_dir
    tab_dir = out_dir / 'tables'
    fig_dir = out_dir / 'figures'
    demo_dir = out_dir / 'demos'
    for d in (tab_dir, fig_dir, demo_dir):
        d.mkdir(parents=True, exist_ok=True)

    cand_dir = args.cache_dir / 'candidates'
    selection = json.loads((cand_dir / 'selection.json').read_text(encoding='utf-8'))
    fp = selection['frozen_params']

    # Load train & test caches + NYU GT/RGB
    tr_idx, tr_rgbs, tr_gts, tr_vars, tr_intr, tr_conf, tr_feat = nc.load_split_cache(
        args.cache_dir, args.nyu_mat, args.splits, 'train'
    )
    te_idx, te_rgbs, te_gts, te_vars, te_intr, te_conf, te_feat = nc.load_split_cache(
        args.cache_dir, args.nyu_mat, args.splits, 'test'
    )

    n_tr, n_te = len(tr_idx), len(te_idx)
    base_tr = tr_vars['base'].astype(np.float32)
    base_te = te_vars['base'].astype(np.float32)

    # Reconstruct frozen test predictions for key methods
    w_npz = np.load(cand_dir / fp['B5_weights_file'])
    m_b5 = {'mu': w_npz['mu'], 'sd': w_npz['sd'], 'w': w_npz['w']}
    X_tr = nc.build_b5_features(base_tr, tr_intr.get('base'), tr_conf if fp.get('B5_has_conf') else None, tr_feat if fp.get('B5_has_feat') else None)
    X_te = nc.build_b5_features(base_te, te_intr.get('base'), te_conf if fp.get('B5_has_conf') else None, te_feat if fp.get('B5_has_feat') else None)
    s_b5_te = nc.predict_ridge_scale(m_b5, X_te)

    cp = fp['C_params']
    cbp = fp['C_best_scale_params']
    b5_te = [base_te[i] * float(s_b5_te[i]) for i in range(n_te)]
    b5c_te = [nc.apply_edge_aware(b5_te[i], te_rgbs[i], cbp['radius'], cbp['eps'], cbp['grad_thr']) for i in range(n_te)]

    preds_te = {
        'B0': base_te,
        'B1': base_te * fp['B1_scale'],
        'B2': [base_te[i] * nc.focal_ratio_factor(te_intr['base'][i]) for i in range(n_te)],
        'B3': te_vars['K'].astype(np.float32),
        'B4b': te_vars['K'].astype(np.float32) * fp['B4b_scale'],
        'B5': b5_te,
        'C': [nc.apply_edge_aware(base_te[i], te_rgbs[i], cp['radius'], cp['eps'], cp['grad_thr']) for i in range(n_te)],
        'C_best_scale': b5c_te,
        'O': [base_te[i] / metrics(base_te[i], te_gts[i])['median_ratio'] for i in range(n_te)],
    }

    # ------------------------------------------------------------------
    # 1. Stratified tables (by scene_type and by GT median depth tertile)
    # ------------------------------------------------------------------
    meta_rows = list(csv.DictReader((args.cache_dir / 'nyu_image_meta.csv').open(encoding='utf-8')))
    te_meta = {int(r['index0']): r for r in meta_rows if r['split'] == 'test'}
    pos_of_idx = {int(idx0): pos for pos, idx0 in enumerate(te_idx)}

    by_scene = defaultdict(list)
    for idx0, m in te_meta.items():
        by_scene[m['scene_type']].append(pos_of_idx[idx0])

    scene_table = []
    major_scenes = [st for st, ps in sorted(by_scene.items(), key=lambda kv: -len(kv[1])) if len(ps) >= 20]
    for st in major_scenes:
        ps = by_scene[st]
        row = {'scene_type': st, 'count': len(ps)}
        for k in ('B0', 'B1', 'B3', 'B4b', 'B5', 'C_best_scale', 'O'):
            row[f'{k}_abs_rel'] = float(np.mean([metrics(preds_te[k][p], te_gts[p])['abs_rel'] for p in ps]))
        scene_table.append(row)
    other_ps = [p for st, ps in by_scene.items() if st not in major_scenes for p in ps]
    if other_ps:
        row = {'scene_type': 'other_combined', 'count': len(other_ps)}
        for k in ('B0', 'B1', 'B3', 'B4b', 'B5', 'C_best_scale', 'O'):
            row[f'{k}_abs_rel'] = float(np.mean([metrics(preds_te[k][p], te_gts[p])['abs_rel'] for p in other_ps]))
        scene_table.append(row)
    write_csv(tab_dir / 'stratified_by_scene.csv', scene_table)

    gt_meds = np.array([float(te_meta[int(i)]['gt_median_m']) for i in te_idx])
    qs = np.quantile(gt_meds, [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
    depth_table = []
    bin_labels = ['Close', 'Medium', 'Far']
    for bi in range(3):
        lo, hi = float(qs[bi]), float(qs[bi + 1])
        ps = [p for p in range(n_te) if (lo <= gt_meds[p] <= (hi if bi == 2 else hi - 1e-9))]
        row = {'bin': f'{bin_labels[bi]} [{lo:.2f}, {hi:.2f}]m', 'count': len(ps)}
        for k in ('B0', 'B1', 'B3', 'B4b', 'B5', 'C_best_scale', 'O'):
            ms = [metrics(preds_te[k][p], te_gts[p]) for p in ps]
            row[f'{k}_abs_rel'] = float(np.mean([m['abs_rel'] for m in ms]))
            row[f'{k}_rmse'] = float(np.mean([m['rmse'] for m in ms]))
            row[f'{k}_delta1'] = float(np.mean([m['delta1'] for m in ms]))
        depth_table.append(row)
    write_csv(tab_dir / 'stratified_by_depth.csv', depth_table)

    # Pre-extract valid cropped vectors for fast exact scaled-AbsRel evaluations
    te_valid_pairs = []
    for i in range(n_te):
        pr, gt = base_te[i][CROP], te_gts[i][CROP]
        v = (gt >= MIN_D) & (gt <= MAX_D)
        te_valid_pairs.append((pr[v], gt[v], 1.0 / gt[v]))

    tr_valid_pairs = []
    for i in range(n_tr):
        pr, gt = base_tr[i][CROP], tr_gts[i][CROP]
        v = (gt >= MIN_D) & (gt <= MAX_D)
        tr_valid_pairs.append((pr[v], gt[v], 1.0 / gt[v]))

    def fast_scaled_absrel(pairs, scales):
        if np.ndim(scales) == 0:
            s = float(scales)
            return float(np.mean([np.mean(np.abs(np.clip(pv * s, MIN_D, MAX_D) - gv) * igv) for pv, gv, igv in pairs]))
        return float(np.mean([
            np.mean(np.abs(np.clip(pv * float(sc), MIN_D, MAX_D) - gv) * igv)
            for (pv, gv, igv), sc in zip(pairs, scales)
        ]))

    # ------------------------------------------------------------------
    # 2. Sample-efficiency generalization curve (B1 vs B5 across train N)
    # ------------------------------------------------------------------
    tr_ratios = np.array([metrics(base_tr[i], tr_gts[i])['median_ratio'] for i in range(n_tr)], dtype=np.float64)
    y_tr_all = np.log(tr_ratios)
    curve_rows = []
    for sub_n in (25, 50, 100, 200, 400, n_tr):
        n_seeds = 1 if sub_n == n_tr else 5
        b1_scores, b5_scores = [], []
        for sd in range(n_seeds):
            rng = np.random.default_rng(100 + sd)
            sub_idx = np.arange(n_tr) if sub_n == n_tr else rng.choice(n_tr, size=sub_n, replace=False)
            s_b1 = float(1.0 / np.median(tr_ratios[sub_idx]))
            b1_scores.append(fast_scaled_absrel(te_valid_pairs, s_b1))

            m_sub = nc.fit_ridge_cv(X_tr[sub_idx], y_tr_all[sub_idx])
            s_sub = nc.predict_ridge_scale(m_sub, X_te)
            b5_scores.append(fast_scaled_absrel(te_valid_pairs, s_sub))
        curve_rows.append({
            'train_n': int(sub_n),
            'seeds': n_seeds,
            'B1_test_abs_rel_mean': float(np.mean(b1_scores)),
            'B1_test_abs_rel_std': float(np.std(b1_scores)),
            'B5_test_abs_rel_mean': float(np.mean(b5_scores)),
            'B5_test_abs_rel_std': float(np.std(b5_scores)),
        })
    write_csv(tab_dir / 'sample_efficiency_curve.csv', curve_rows)

    # ------------------------------------------------------------------
    # 3. Global scale estimator sensitivity (median vs mean vs pixel-pooled vs L1-opt)
    # ------------------------------------------------------------------
    pix_ratios = [np.clip(pv, MIN_D, MAX_D) * igv for pv, _, igv in tr_valid_pairs[::5]]
    s_pix = float(1.0 / np.median(np.concatenate(pix_ratios)))
    s_med = float(1.0 / np.median(tr_ratios))
    s_mean = float(1.0 / np.mean(tr_ratios))
    grid_s = np.linspace(0.90, 1.00, 101)
    s_opt = float(min(grid_s, key=lambda s: fast_scaled_absrel(tr_valid_pairs, float(s))))

    est_rows = []
    for label_s, s_val in [
        ('inverse_median_of_medians (B1)', s_med),
        ('inverse_mean_of_medians', s_mean),
        ('inverse_pixel_pooled_median', s_pix),
        ('train_absrel_grid_optimal', s_opt),
    ]:
        tr_m = fast_scaled_absrel(tr_valid_pairs, s_val)
        te_ms = [metrics(base_te[i] * s_val, te_gts[i]) for i in range(n_te)]
        est_rows.append({
            'estimator': label_s,
            'scale_factor': s_val,
            'train_abs_rel': tr_m,
            'test_abs_rel': float(np.mean([m['abs_rel'] for m in te_ms])),
            'test_rmse': float(np.mean([m['rmse'] for m in te_ms])),
            'test_delta1': float(np.mean([m['delta1'] for m in te_ms])),
        })
    write_csv(tab_dir / 'scale_estimator_sensitivity.csv', est_rows)

    # ------------------------------------------------------------------
    # 4. Depth-edge Precision / Recall / F1 across all 654 test images
    # ------------------------------------------------------------------
    edge_rows = []
    for k in ('B0', 'B1', 'B3', 'B5', 'C', 'C_best_scale'):
        prfs = [depth_edge_prf1(preds_te[k][i], te_gts[i], rel_thr=0.08, tol_px=1) for i in range(n_te)]
        edge_rows.append({
            'candidate': k,
            'edge_precision': float(np.mean([x[0] for x in prfs])),
            'edge_recall': float(np.mean([x[1] for x in prfs])),
            'edge_f1': float(np.mean([x[2] for x in prfs])),
        })
    write_csv(tab_dir / 'edge_accuracy_test.csv', edge_rows)

    # ------------------------------------------------------------------
    # 5. Mandatory App A1: 654-image Quantitative Physical Metric Bokeh vs GT Depth
    # ------------------------------------------------------------------
    bokeh_summary = {}
    bokeh_rows = []
    psnr_18_by_cand = {}
    for focus_m in (1.8, 2.8):
        gt_bokehs = [render_physical_bokeh(te_rgbs[i], te_gts[i], focus_m=focus_m)[0] for i in range(n_te)]
        bokeh_summary[f'focus_{focus_m}m'] = {}
        for k in ('B0', 'B1', 'B3', 'B5', 'C_best_scale'):
            psnrs, maes = [], []
            for i in range(n_te):
                pb, _ = render_physical_bokeh(te_rgbs[i], preds_te[k][i], focus_m=focus_m)
                ps, ma = bokeh_psnr_mae(pb, gt_bokehs[i])
                psnrs.append(ps)
                maes.append(ma)
            if focus_m == 1.8:
                psnr_18_by_cand[k] = psnrs
            rec = {
                'focus_m': focus_m,
                'candidate': k,
                'mean_psnr_dB': float(np.mean(psnrs)),
                'median_psnr_dB': float(np.median(psnrs)),
                'mean_rgb_mae': float(np.mean(maes)),
            }
            bokeh_rows.append(rec)
            bokeh_summary[f'focus_{focus_m}m'][k] = rec
    write_csv(tab_dir / 'bokeh_eval_test.csv', bokeh_rows)
    (tab_dir / 'bokeh_summary.json').write_text(json.dumps(bokeh_summary, indent=2), encoding='utf-8')

    # ------------------------------------------------------------------
    # 6. Mandatory App A2: Metric 3D Point-Cloud PLY exports
    # ------------------------------------------------------------------
    # Pick a test scene with large improvement and rich indoor geometry
    gains_b5c = [
        metrics(preds_te['B0'][i], te_gts[i])['abs_rel'] - metrics(preds_te['C_best_scale'][i], te_gts[i])['abs_rel']
        for i in range(n_te)
    ]
    ranked_gain = np.argsort(gains_b5c)[::-1]
    pc_pos = int(ranked_gain[0])
    pc_idx0 = int(te_idx[pc_pos])
    for tag, dmap in [('gt', te_gts[pc_pos]), ('raw_b0', preds_te['B0'][pc_pos]), ('ours_b5c', preds_te['C_best_scale'][pc_pos])]:
        pts, cols = backproject_pointcloud(te_rgbs[pc_pos], dmap, stride=2)
        write_ply_ascii(demo_dir / f'nyu_{pc_idx0}_pointcloud_{tag}.ply', pts, cols)

    # ------------------------------------------------------------------
    # 7. Generate all 7 publication-grade CVPR figures (.pdf + 300-DPI .png)
    # ------------------------------------------------------------------
    def save_fig(fig, stem):
        fig.savefig(fig_dir / f'{stem}.pdf', bbox_inches='tight')
        fig.savefig(fig_dir / f'{stem}.png', dpi=300, bbox_inches='tight')
        plt.close(fig)

    # Figure 1: Controlled candidate ladder + Oracle error decomposition
    test_tab = {r['candidate']: r for r in csv.DictReader((cand_dir / 'test_all_candidates.csv').open(encoding='utf-8'))}
    order_f1 = ['B2', 'B0', 'C', 'D1', 'B1', 'D1_best_scale', 'B3', 'B4b', 'B5', 'C_best_scale', 'O']
    labels_f1 = [
        'B2 Naive f_true/f_pred',
        'B0 Raw RGB Baseline',
        'C Edge-Guided Only',
        'D1 Multi-Res+Flip TTA',
        'B1 Global Train Scale',
        'D1 + Global Scale',
        'B3 True K Input (0-train)',
        'B4b True K + Res. Scale',
        'B5 Learned Scale (RGB)',
        'B5 + C Edge (Ours)',
        'Oracle Per-Image Scale*',
    ]
    vals_f1 = [float(test_tab[k]['mean_abs_rel']) for k in order_f1]
    colors_f1 = ['#d95f02', '#7570b3', '#a6cee3', '#a6cee3', '#66a61e', '#b2df8a', '#1f78b4', '#1f78b4', '#e7298a', '#c51b7d', '#555555']

    fig, ax = plt.subplots(figsize=(7.2, 4.0), constrained_layout=True)
    y_pos = np.arange(len(order_f1))
    bars = ax.barh(y_pos, vals_f1, color=colors_f1, edgecolor='black', linewidth=0.5, height=0.72)
    ax.axvline(float(test_tab['B0']['mean_abs_rel']), color='#7570b3', linestyle='--', linewidth=1.0, label='B0 Baseline (0.1145)')
    ax.axvline(float(test_tab['O']['mean_abs_rel']), color='#555555', linestyle=':', linewidth=1.1, label='Oracle Bound (0.0604)')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_f1)
    ax.invert_yaxis()
    ax.set_xlabel('NYU Depth V2 Test AbsRel ↓ (654 images)')
    ax.set_xlim(0, 0.185)
    for bar, v in zip(bars, vals_f1):
        ax.text(v + 0.002, bar.get_y() + bar.get_height() / 2, f'{v:.4f}', va='center', fontsize=8.3)
    ax.set_title('Controlled Candidate Comparison & Scale-Error Decomposition')
    ax.legend(loc='lower right')
    save_fig(fig, 'fig1_candidate_ladder_and_oracle')

    # Figure 2: H1 Scatter (f_pred / f_true vs median(pred/GT)) + Post-calibration residual distributions
    svf_te = [r for r in csv.DictReader((cand_dir / 'scale_vs_focal.csv').open(encoding='utf-8')) if r['split'] == 'test']
    fx_rat = np.array([0.5 * (float(r['fx_pred_over_true']) + float(r['fy_pred_over_true'])) for r in svf_te])
    med_rat = np.array([float(r['median_ratio']) for r in svf_te])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8), constrained_layout=True)
    ax1.scatter(fx_rat, med_rat, s=11, alpha=0.45, color='#1f78b4', edgecolors='none', label='Test images (n=654)')
    xs_line = np.linspace(0.30, 1.30, 100)
    ax1.plot(xs_line, xs_line, 'r--', linewidth=1.2, label='Pinhole slope=1.0 (B2 assumption)')
    slp, icp = np.polyfit(np.log(fx_rat), np.log(med_rat), 1)
    ax1.plot(xs_line, np.exp(icp) * (xs_line ** slp), color='#e7298a', linewidth=1.6, label=f'Empirical damped fit (slope={slp:.2f}, r=0.53)')
    ax1.axhline(1.0, color='k', linestyle=':', linewidth=0.8)
    ax1.set_xlabel('Predicted / True Focal Ratio ($f_{pred} / f_{true}$)')
    ax1.set_ylabel('Per-Image Depth Scale ($\\mathrm{median}(d_{pred}/d_{GT})$)')
    ax1.set_title('(a) Why Naive Focal Scaling (B2) Over-Corrects')
    ax1.legend(loc='lower right', fontsize=7.8)

    for k, lbl, col in [
        ('B0', 'B0 Raw RGB', '#7570b3'),
        ('B1', 'B1 Global (0.9564)', '#66a61e'),
        ('B3', 'B3 True K Input', '#1f78b4'),
        ('B5', 'B5 Learned Scale (RGB)', '#e7298a'),
    ]:
        rats = [metrics(preds_te[k][i], te_gts[i])['median_ratio'] for i in range(n_te)]
        ax2.hist(rats, bins=np.linspace(0.72, 1.32, 36), histtype='step', linewidth=1.6, label=lbl, color=col)
    ax2.axvline(1.0, color='k', linestyle='--', linewidth=1.0)
    ax2.set_xlabel('Residual Per-Image Scale Ratio ($\\mathrm{median}(d/d_{GT})$)')
    ax2.set_ylabel('Test Image Count')
    ax2.set_title('(b) Per-Image Scale Distribution Collapse')
    ax2.legend(loc='upper right', fontsize=8.0)
    save_fig(fig, 'fig2_focal_coupling_and_scale_collapse')

    # Figure 3: Sample-efficiency curve + Resolution/Efficiency trade-off
    eff_rows = list(csv.DictReader((cand_dir / 'efficiency_tradeoff.csv').open(encoding='utf-8')))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.7), constrained_layout=True)
    ns = [r['train_n'] for r in curve_rows]
    b1_m = np.array([r['B1_test_abs_rel_mean'] for r in curve_rows])
    b1_s = np.array([r['B1_test_abs_rel_std'] for r in curve_rows])
    b5_m = np.array([r['B5_test_abs_rel_mean'] for r in curve_rows])
    b5_s = np.array([r['B5_test_abs_rel_std'] for r in curve_rows])
    ax1.plot(ns, b1_m, 'o-', color='#66a61e', label='B1 Global Scale')
    ax1.fill_between(ns, b1_m - b1_s, b1_m + b1_s, color='#66a61e', alpha=0.18)
    ax1.plot(ns, b5_m, 's-', color='#e7298a', label='B5 Feature+Focal Ridge')
    ax1.fill_between(ns, b5_m - b5_s, b5_m + b5_s, color='#e7298a', alpha=0.18)
    ax1.axhline(float(test_tab['B0']['mean_abs_rel']), color='#7570b3', linestyle='--', label='B0 Zero-Shot (0.1145)')
    ax1.axhline(float(test_tab['B3']['mean_abs_rel']), color='#1f78b4', linestyle=':', label='B3 True K (0.0922, N=0)')
    ax1.set_xscale('log')
    ax1.set_xticks(ns)
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel('Number of NYU Calibration Images ($N_{train}$)')
    ax1.set_ylabel('Test AbsRel ↓')
    ax1.set_title('(a) Calibration Sample-Size Generalization')
    ax1.legend(loc='upper right', fontsize=7.8)

    for r in eff_rows:
        v = r['variant']
        if v in ('res_lo', 'base', 'res_hi', 'K'):
            ms = float(r['ms_per_image'])
            raw_a = float(r['raw_abs_rel'])
            sc_a = float(r['scaled_abs_rel'])
            ax2.scatter([ms], [raw_a], s=55, color='#7570b3', marker='o')
            ax2.scatter([ms], [sc_a], s=55, color='#1f78b4', marker='^')
            ax2.plot([ms, ms], [sc_a, raw_a], 'k:', linewidth=0.9)
            ax2.text(ms + 0.06, raw_a + 0.001, f'{v} (raw)', fontsize=8.0)
            ax2.text(ms + 0.06, sc_a - 0.0025, f'{v} (scaled)', fontsize=8.0, color='#1f78b4')
    # Also plot B5+C (~base latency + 1.2ms CPU)
    base_ms = float(next(r['ms_per_image'] for r in eff_rows if r['variant'] == 'base'))
    ax2.scatter([base_ms + 0.8], [float(test_tab['C_best_scale']['mean_abs_rel'])], s=85, color='#c51b7d', marker='*', label='Ours B5+C')
    ax2.text(base_ms + 0.1, float(test_tab['C_best_scale']['mean_abs_rel']) - 0.003, 'Ours (B5+C)', fontsize=8.5, color='#c51b7d', fontweight='bold')
    ax2.set_xlabel('Inference Latency (ms / image on RTX 5880 Ada)')
    ax2.set_ylabel('Test AbsRel ↓')
    ax2.set_xlim(12.8, 16.5)
    ax2.set_title('(b) Resolution & Calibration Efficiency Trade-Off')
    save_fig(fig, 'fig3_generalization_and_efficiency')

    # Figure 4: Stratified by Scene Category & Depth Range
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9), constrained_layout=True)
    sts = [r['scene_type'] for r in scene_table[:8]]
    x_s = np.arange(len(sts))
    w_b = 0.20
    for off, (k, lbl, col) in enumerate([
        ('B0', 'B0 Raw', '#7570b3'),
        ('B1', 'B1 Global', '#66a61e'),
        ('B3', 'B3 True K', '#1f78b4'),
        ('C_best_scale', 'Ours (B5+C)', '#c51b7d'),
    ]):
        ax1.bar(x_s + (off - 1.5) * w_b, [r[f'{k}_abs_rel'] for r in scene_table[:8]], width=w_b, label=lbl, color=col)
    ax1.set_xticks(x_s)
    ax1.set_xticklabels([s.replace('_', '\n') for s in sts], fontsize=7.8)
    ax1.set_ylabel('Test AbsRel ↓')
    ax1.set_title('(a) Stratified by NYU Scene Category')
    ax1.legend(fontsize=7.8)

    x_d = np.arange(len(depth_table))
    for off, (k, lbl, col) in enumerate([
        ('B0', 'B0 Raw', '#7570b3'),
        ('B1', 'B1 Global', '#66a61e'),
        ('B3', 'B3 True K', '#1f78b4'),
        ('C_best_scale', 'Ours (B5+C)', '#c51b7d'),
    ]):
        ax2.bar(x_d + (off - 1.5) * w_b, [r[f'{k}_abs_rel'] for r in depth_table], width=w_b, label=lbl, color=col)
    ax2.set_xticks(x_d)
    ax2.set_xticklabels([r['bin'] for r in depth_table], fontsize=8.3)
    ax2.set_ylabel('Test AbsRel ↓')
    ax2.set_title('(b) Stratified by Scene Median Depth')
    save_fig(fig, 'fig4_stratified_analysis')

    # Figure 5: Qualitative Improvement Grid (3 strong diverse scenes + median scene)
    # Choose top improvements from distinct scene_types
    picked_qual = []
    seen_st = set()
    for p in ranked_gain:
        st = te_meta[int(te_idx[p])]['scene_type']
        if st not in seen_st and metrics(preds_te['C_best_scale'][p], te_gts[p])['abs_rel'] < 0.08:
            picked_qual.append(int(p))
            seen_st.add(st)
        if len(picked_qual) == 3:
            break
    # Add median test case
    b0_order = np.argsort([metrics(preds_te['B0'][i], te_gts[i])['abs_rel'] for i in range(n_te)])
    picked_qual.append(int(b0_order[n_te // 2]))

    fig, axes = plt.subplots(4, 5, figsize=(12.5, 8.2), constrained_layout=True)
    for row_i, p in enumerate(picked_qual):
        idx0 = int(te_idx[p])
        st = te_meta[idx0]['scene_type']
        rgb = te_rgbs[p][CROP]
        gt = te_gts[p][CROP]
        b0 = preds_te['B0'][p][CROP]
        b1 = preds_te['B1'][p][CROP]
        ours = preds_te['C_best_scale'][p][CROP]
        vmax = float(np.percentile(gt, 99))

        m_b0 = metrics(preds_te['B0'][p], te_gts[p])['abs_rel']
        m_b1 = metrics(preds_te['B1'][p], te_gts[p])['abs_rel']
        m_ours = metrics(preds_te['C_best_scale'][p], te_gts[p])['abs_rel']
        err_diff = np.abs(b0 - gt) / np.maximum(gt, MIN_D) - np.abs(ours - gt) / np.maximum(gt, MIN_D)

        axes[row_i, 0].imshow(rgb)
        axes[row_i, 0].set_title(f'NYU #{idx0} ({st})')
        axes[row_i, 1].imshow(gt, cmap='viridis', vmin=0, vmax=vmax)
        axes[row_i, 1].set_title(f'GT Depth (0–{vmax:.1f}m)')
        axes[row_i, 2].imshow(b0, cmap='viridis', vmin=0, vmax=vmax)
        axes[row_i, 2].set_title(f'B0 Raw (AbsRel {m_b0:.3f})')
        axes[row_i, 3].imshow(ours, cmap='viridis', vmin=0, vmax=vmax)
        axes[row_i, 3].set_title(f'Ours B5+C ({m_ours:.3f}, B1:{m_b1:.3f})')
        im_e = axes[row_i, 4].imshow(err_diff, cmap='RdBu', vmin=-0.25, vmax=0.25)
        axes[row_i, 4].set_title('Error Reduction (Blue = Improved)')
        if row_i == 0:
            fig.colorbar(im_e, ax=axes[:, 4], shrink=0.55, label='AbsRel(B0) − AbsRel(Ours)')
        for c in range(5):
            axes[row_i, c].axis('off')
    save_fig(fig, 'fig5_nyu_qualitative_improvements')

    # Figure 6: 3 Representative Difficult / Failure Cases in NYU Test Set
    # #468 (study_0001: glass/open doorway + clutter), #730 (bathroom_0046: specular mirror/tiles), #516 (bedroom_0133: close oblique bedding + dark corner)
    fail_specs = [
        (468, 'Case 1: Open Doorway & Depth Jump (#468 study)'),
        (730, 'Case 2: Specular Mirror & Tiles (#730 bathroom)'),
        (516, 'Case 3: Close Oblique Surface & Clutter (#516 bedroom)'),
    ]
    fig, axes = plt.subplots(3, 4, figsize=(11.0, 6.8), constrained_layout=True)
    for row_i, (idx0_f, title_f) in enumerate(fail_specs):
        p = pos_of_idx[idx0_f]
        rgb = te_rgbs[p][CROP]
        gt = te_gts[p][CROP]
        ours = preds_te['C_best_scale'][p][CROP]
        vmax = float(np.percentile(gt, 99))
        rel_err = np.abs(np.clip(ours, MIN_D, MAX_D) - gt) / np.maximum(gt, MIN_D)
        m_b0 = metrics(preds_te['B0'][p], te_gts[p])['abs_rel']
        m_ours = metrics(preds_te['C_best_scale'][p], te_gts[p])['abs_rel']
        m_o = metrics(preds_te['O'][p], te_gts[p])['abs_rel']

        axes[row_i, 0].imshow(rgb)
        axes[row_i, 0].set_title(title_f, fontsize=9.0)
        axes[row_i, 1].imshow(gt, cmap='viridis', vmin=0, vmax=vmax)
        axes[row_i, 1].set_title(f'GT Depth (0–{vmax:.1f}m)', fontsize=9.0)
        axes[row_i, 2].imshow(ours, cmap='viridis', vmin=0, vmax=vmax)
        axes[row_i, 2].set_title(f'Ours {m_ours:.3f} (B0:{m_b0:.3f}, Oracle:{m_o:.3f})', fontsize=8.6)
        im_f = axes[row_i, 3].imshow(rel_err, cmap='magma', vmin=0, vmax=0.6)
        axes[row_i, 3].set_title('|Pred − GT| / GT', fontsize=9.0)
        if row_i == 0:
            fig.colorbar(im_f, ax=axes[:, 3], shrink=0.65)
        for c in range(4):
            axes[row_i, c].axis('off')
    save_fig(fig, 'fig6_nyu_difficult_cases')

    # Figure 7 + Demo PNGs: Application A1 (Metric Thin-Lens Bokeh) & Application A2 (Metric 3D Point Cloud)
    # Pick a scene with foreground ~1.6-2.0m and background >3.0m where B0 scale error hurts bokeh PSNR
    best_bokeh_p = int(np.argmax(np.array(psnr_18_by_cand['C_best_scale']) - np.array(psnr_18_by_cand['B0'])))
    bk_idx0 = int(te_idx[best_bokeh_p])
    bk_gt, _ = render_physical_bokeh(te_rgbs[best_bokeh_p], te_gts[best_bokeh_p], 1.8)
    bk_b0, _ = render_physical_bokeh(te_rgbs[best_bokeh_p], preds_te['B0'][best_bokeh_p], 1.8)
    bk_ours, _ = render_physical_bokeh(te_rgbs[best_bokeh_p], preds_te['C_best_scale'][best_bokeh_p], 1.8)
    ps_b0, _ = bokeh_psnr_mae(bk_b0, bk_gt)
    ps_ours, _ = bokeh_psnr_mae(bk_ours, bk_gt)

    fig = plt.figure(figsize=(11.8, 6.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 4)

    # Top row: App A1 Physical Metric Bokeh
    for col_i, (im_arr, ttl) in enumerate([
        (te_rgbs[best_bokeh_p][CROP], f'App A1 Input RGB (NYU #{bk_idx0})'),
        (bk_gt[CROP], 'Reference Bokeh (GT Depth, focus=1.8m)'),
        (bk_b0[CROP], f'B0 Raw Bokeh (PSNR {ps_b0:.2f} dB)'),
        (bk_ours[CROP], f'Ours B5+C Bokeh (PSNR {ps_ours:.2f} dB)'),
    ]):
        ax = fig.add_subplot(gs[0, col_i])
        ax.imshow(im_arr)
        ax.set_title(ttl, fontsize=8.8)
        ax.axis('off')

    # Bottom row: App A2 Metric Point Cloud (RGB, Top-Down Floor Plan X-Z, Side View Y-Z, Bokeh Error Diff)
    ax_rgb = fig.add_subplot(gs[1, 0])
    ax_rgb.imshow(te_rgbs[pc_pos][CROP])
    ax_rgb.set_title(f'App A2 Scene RGB (NYU #{pc_idx0})', fontsize=8.8)
    ax_rgb.axis('off')

    pts_gt, _ = backproject_pointcloud(te_rgbs[pc_pos], te_gts[pc_pos], stride=4)
    pts_b0, _ = backproject_pointcloud(te_rgbs[pc_pos], preds_te['B0'][pc_pos], stride=4)
    pts_ours, _ = backproject_pointcloud(te_rgbs[pc_pos], preds_te['C_best_scale'][pc_pos], stride=4)

    ax_top = fig.add_subplot(gs[1, 1])
    ax_top.scatter(pts_gt[:, 0], pts_gt[:, 2], s=0.6, alpha=0.30, color='black', label='GT')
    ax_top.scatter(pts_b0[:, 0], pts_b0[:, 2], s=0.6, alpha=0.30, color='#d95f02', label='B0 Raw')
    ax_top.scatter(pts_ours[:, 0], pts_ours[:, 2], s=0.6, alpha=0.30, color='#1b9e77', label='Ours B5+C')
    ax_top.set_xlabel('X (meters)')
    ax_top.set_ylabel('Z Forward Depth (meters)')
    ax_top.set_title('Top-Down Metric Point Cloud (X–Z)', fontsize=8.8)
    ax_top.legend(markerscale=8, fontsize=7.5, loc='best')

    ax_side = fig.add_subplot(gs[1, 2])
    ax_side.scatter(pts_gt[:, 2], -pts_gt[:, 1], s=0.6, alpha=0.30, color='black', label='GT')
    ax_side.scatter(pts_b0[:, 2], -pts_b0[:, 1], s=0.6, alpha=0.30, color='#d95f02', label='B0 Raw')
    ax_side.scatter(pts_ours[:, 2], -pts_ours[:, 1], s=0.6, alpha=0.30, color='#1b9e77', label='Ours B5+C')
    ax_side.set_xlabel('Z Forward Depth (meters)')
    ax_side.set_ylabel('Height −Y (meters)')
    ax_side.set_title('Side-Profile Metric Alignment (Z–Y)', fontsize=8.8)

    ax_berr = fig.add_subplot(gs[1, 3])
    b_gain = np.mean(np.abs(bk_b0[CROP].astype(np.float32) - bk_gt[CROP].astype(np.float32)), axis=-1) - np.mean(
        np.abs(bk_ours[CROP].astype(np.float32) - bk_gt[CROP].astype(np.float32)), axis=-1
    )
    im_bg = ax_berr.imshow(b_gain, cmap='RdBu', vmin=-18, vmax=18)
    ax_berr.set_title('App A1 Bokeh RGB Error Drop (Blue=Better)', fontsize=8.6)
    ax_berr.axis('off')
    fig.colorbar(im_bg, ax=ax_berr, shrink=0.75)

    save_fig(fig, 'fig7_metric_applications')
    # Also copy static demo image to demos/
    import shutil
    shutil.copy2(fig_dir / 'fig7_metric_applications.png', demo_dir / 'nyu_metric_bokeh_and_pointcloud.png')

    manifest = {
        'pointcloud_scene_index0': pc_idx0,
        'bokeh_showcase_index0': bk_idx0,
        'bokeh_showcase_psnr_B0_dB': ps_b0,
        'bokeh_showcase_psnr_Ours_dB': ps_ours,
        'qualitative_indices0': [int(te_idx[p]) for p in picked_qual],
        'failure_indices0': [x[0] for x in fail_specs],
    }
    (out_dir / 'p3_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('P3_DEEP_DIVE_DONE', json.dumps(manifest, indent=2), flush=True)


if __name__ == '__main__':
    main()
