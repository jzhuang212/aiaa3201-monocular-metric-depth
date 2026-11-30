"""CPU two-stage candidate selection and evaluation on NYU Depth V2 cache.

Stage 1 (--stage select): evaluates all candidates on the TRAIN split (795) using
5-fold CV for any fitted parameters, applies the pre-registered selection rule, and
freezes the winner + parameters in <out>/selection.json.
Stage 2 (--stage test): requires <out>/selection.json, evaluates all candidates with
frozen train parameters on the TEST split (654), and writes paired statistics,
bootstrap 95% CIs, H1 focal-ratio CSV, efficiency trade-offs, and oracle error decomposition.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CROP = (slice(45, 471), slice(41, 601))
MIN_D, MAX_D = 1e-3, 10.0

# NYU Depth V2 RGB camera intrinsics (640x480), official NYU toolbox camera_params.
NYU_FX = 518.8579
NYU_FY = 519.4696
NYU_CX = 325.5824
NYU_CY = 253.7362

COMPUTE_TIER = {
    'B0': 0,
    'B1': 1,
    'B2': 1,
    'B4a': 1,
    'B5': 2,
    'C': 2,
    'B3': 2,
    'B4b': 2,
    'C_best_scale': 3,
    'D1K': 3,
    'D1': 4,
    'D2': 4,
    'D1_best_scale': 4,
}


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


def _box_sum(img, radius):
    """Exact 2D box sum over [y-r, y+r] x [x-r, x+r] via integral image."""
    h, w = img.shape
    sat = np.zeros((h + 1, w + 1), dtype=np.float64)
    sat[1:, 1:] = np.cumsum(np.cumsum(img.astype(np.float64), axis=0), axis=1)
    y0 = np.clip(np.arange(h) - radius, 0, h - 1)
    y1 = np.clip(np.arange(h) + radius + 1, 1, h)
    x0 = np.clip(np.arange(w) - radius, 0, w - 1)
    x1 = np.clip(np.arange(w) + radius + 1, 1, w)
    return sat[y1[:, None], x1[None, :]] - sat[y0[:, None], x1[None, :]] - sat[y1[:, None], x0[None, :]] + sat[y0[:, None], x0[None, :]]


def guided_filter(guide, src, radius, eps):
    """Grayscale guided image filter using exact integral-image box filtering."""
    I = guide.astype(np.float64)
    p = src.astype(np.float64)
    N = _box_sum(np.ones_like(I), radius)
    mean_I = _box_sum(I, radius) / N
    mean_p = _box_sum(p, radius) / N
    corr_I = _box_sum(I * I, radius) / N
    corr_Ip = _box_sum(I * p, radius) / N
    var_I = np.maximum(corr_I - mean_I * mean_I, 0.0)
    cov_Ip = corr_Ip - mean_I * mean_p
    a = cov_Ip / (var_I + float(eps))
    b = mean_p - a * mean_I
    mean_a = _box_sum(a, radius) / N
    mean_b = _box_sum(b, radius) / N
    return (mean_a * I + mean_b).astype(np.float32)


def rgb_to_gray01(rgb_u8):
    rgb = rgb_u8.astype(np.float32) / 255.0
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def apply_edge_aware(depth, rgb_u8, radius, eps, grad_thr):
    """Sharpen depth discontinuities near strong RGB edges in log-depth space."""
    guide = rgb_to_gray01(rgb_u8)
    gy, gx = np.gradient(guide)
    gmag = np.hypot(gx, gy)
    log_d = np.log(np.clip(depth.astype(np.float32), MIN_D, MAX_D))
    log_f = guided_filter(guide, log_d, int(radius), float(eps))
    d_f = np.exp(log_f).astype(np.float32)
    mask = gmag > float(grad_thr)
    out = depth.astype(np.float32).copy()
    out[mask] = d_f[mask]
    return out


def fit_global_scale(preds, gts):
    ratios = [metrics(p, g)['median_ratio'] for p, g in zip(preds, gts)]
    return float(1.0 / np.median(ratios))


def focal_ratio_factor(intrinsics_matrix):
    fx_pred = float(intrinsics_matrix[0, 0])
    fy_pred = float(intrinsics_matrix[1, 1])
    return 0.5 * (NYU_FX / fx_pred + NYU_FY / fy_pred)


def build_b5_features(base_depths, intrs=None, confs=None, pooled_feats=None):
    """Construct per-image feature matrix X (no GT used) for learned log-scale regression."""
    feats = []
    for i, d in enumerate(base_depths):
        c = np.clip(d[CROP].astype(np.float32), MIN_D, MAX_D)
        q10, q50, q90 = np.percentile(c, [10, 50, 90])
        parts = [np.array([np.log(q10), np.log(q50), np.log(q90), float(c.std() / (c.mean() + 1e-6))], dtype=np.float32)]
        if intrs is not None:
            K = intrs[i]
            parts.append(np.array([
                np.log(float(K[0, 0]) / NYU_FX),
                np.log(float(K[1, 1]) / NYU_FY),
                (float(K[0, 2]) - NYU_CX) / 640.0,
                (float(K[1, 2]) - NYU_CY) / 480.0,
            ], dtype=np.float32))
        if confs is not None:
            cf = confs[i][CROP].astype(np.float32)
            parts.append(np.array([float(cf.mean()), float(cf.std()), float(np.percentile(cf, 10))], dtype=np.float32))
        if pooled_feats is not None:
            parts.append(pooled_feats[i].astype(np.float32))
        feats.append(np.concatenate(parts, axis=0))
    return np.stack(feats, axis=0).astype(np.float64)


def fit_ridge_cv(X, y, alphas=None, k=5, seed=1):
    """Standardized ridge regression with unpenalized intercept and inner k-fold alpha tuning."""
    if alphas is None:
        alphas = np.logspace(0, 5, 11)
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-6
    Z = (X - mu) / sd

    n = len(y)
    folds = np.random.default_rng(seed).permutation(n) % min(k, n)

    def _solve(Zt, yt, alpha):
        A = np.column_stack([np.ones(len(yt)), Zt])
        P = float(alpha) * np.eye(A.shape[1])
        P[0, 0] = 0.0
        return np.linalg.solve(A.T @ A + P, A.T @ yt)

    best_alpha = float(alphas[0])
    best_err = float('inf')
    for a in alphas:
        errs = []
        for f in range(min(k, n)):
            va = folds == f
            tr = ~va
            if not np.any(tr) or not np.any(va):
                continue
            w_f = _solve(Z[tr], y[tr], a)
            pred_va = np.column_stack([np.ones(va.sum()), Z[va]]) @ w_f
            errs.append(float(np.mean(np.abs(y[va] - pred_va))))
        score = float(np.mean(errs)) if errs else float('inf')
        if score < best_err:
            best_err = score
            best_alpha = float(a)

    w = _solve(Z, y, best_alpha)
    return {'mu': mu, 'sd': sd, 'w': w, 'alpha': best_alpha}


def predict_ridge_scale(model_dict, X):
    X = np.asarray(X, dtype=np.float64)
    Z = (X - model_dict['mu']) / model_dict['sd']
    log_ratio_hat = np.column_stack([np.ones(len(X)), Z]) @ model_dict['w']
    log_ratio_hat = np.clip(log_ratio_hat, -0.5, 0.5)
    return np.exp(-log_ratio_hat).astype(np.float32)


def apply_tta_blend(base, tta_stack, tau):
    tta_med = np.median(tta_stack, axis=0).astype(np.float32)
    tta_mean = np.mean(tta_stack, axis=0).astype(np.float32)
    tta_std = np.std(tta_stack, axis=0).astype(np.float32)
    rel_unc = tta_std / np.maximum(tta_mean, MIN_D)
    out = base.astype(np.float32).copy()
    mask = rel_unc > float(tau)
    out[mask] = tta_med[mask]
    return out


def bootstrap_diff_ci(a, b, n_boot=1000, seed=0):
    """Bootstrap 95% CI for mean(a - b), where a, b are paired per-image arrays."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def select_best_candidate(summary_rows):
    """Pre-registered rule: lowest CV AbsRel beating B1 with p<0.05; 1% relative tie-break."""
    non_oracle = [r for r in summary_rows if not r['oracle']]
    b1 = next(r for r in non_oracle if r['candidate'] == 'B1')
    qualifying = [
        r for r in non_oracle
        if r['candidate'] != 'B1'
        and r['mean_abs_rel'] < b1['mean_abs_rel']
        and (r['wilcoxon_p_vs_B1'] is not None and r['wilcoxon_p_vs_B1'] < 0.05)
    ]
    if not qualifying:
        return b1['candidate'], 'no_candidate_significantly_beat_B1'

    best_abs = min(r['mean_abs_rel'] for r in qualifying)
    near_best = [r for r in qualifying if (r['mean_abs_rel'] - best_abs) / best_abs < 0.01]

    def tie_key(r):
        both_better = int((r['mean_rmse'] < b1['mean_rmse']) and (r['mean_delta1'] > b1['mean_delta1']))
        tier = COMPUTE_TIER.get(r['candidate'], 99)
        return (-both_better, tier, r['mean_abs_rel'])

    chosen = min(near_best, key=tie_key)
    reason = 'lowest_cv_absrel_sig_p05' if len(near_best) == 1 else 'within_1pct_tiebreak_rmse_delta1_compute'
    return chosen['candidate'], reason


def load_split_cache(cache_dir, nyu_mat, splits_mat, split_name):
    import h5py
    import scipy.io

    sp_dir = cache_dir / split_name
    key = {'train': 'trainNdxs', 'test': 'testNdxs'}[split_name]
    expected_idx = scipy.io.loadmat(splits_mat)[key].ravel().astype(int) - 1

    variants = {}
    for p in sorted(sp_dir.glob('depth_*.npz')):
        var = p.stem[len('depth_'):]
        with np.load(p) as z:
            if not np.array_equal(z['index0'], expected_idx):
                raise RuntimeError(f'Index mismatch in {p}')
            variants[var] = z['depth']

    if 'base' not in variants:
        raise RuntimeError(f'Missing depth_base.npz in {sp_dir}')

    intr = {}
    for var in ('base', 'K'):
        ip = sp_dir / f'intrinsics_{var}.npy'
        if ip.exists():
            intr[var] = np.load(ip)

    conf_base = None
    cp = sp_dir / 'confidence_base.npz'
    if cp.exists():
        with np.load(cp) as z:
            conf_base = z['confidence']

    feat_base = None
    fp = sp_dir / 'features_base.npy'
    if fp.exists():
        feat_base = np.load(fp)

    rgbs, gts = [], []
    with h5py.File(nyu_mat, 'r') as f:
        images, depths = f['images'], f['depths']
        for i in expected_idx:
            rgbs.append(images[int(i)].transpose(2, 1, 0))
            gts.append(depths[int(i)].T.astype(np.float32))

    return expected_idx, rgbs, gts, variants, intr, conf_base, feat_base


def eval_per_image(preds, gts):
    return [metrics(p, g) for p, g in zip(preds, gts)]


def summarize_metrics(rows):
    return {
        'mean_abs_rel': float(np.mean([r['abs_rel'] for r in rows])),
        'mean_rmse': float(np.mean([r['rmse'] for r in rows])),
        'mean_delta1': float(np.mean([r['delta1'] for r in rows])),
    }


def make_folds(n, k=5, seed=0):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    return perm % k


def run_select(args):
    from scipy.stats import wilcoxon

    out_dir = args.out or (args.cache_dir / 'candidates')
    out_dir.mkdir(parents=True, exist_ok=True)
    idx, rgbs, gts, vars_tr, intr_tr, conf_tr, feat_tr = load_split_cache(
        args.cache_dir, args.nyu_mat, args.splits, 'train'
    )
    n = len(idx)
    folds = make_folds(n, k=5, seed=0)
    base_tr = vars_tr['base'].astype(np.float32)

    oof_rows = {}
    fold_stds = {}
    frozen_params = {}

    def record_fixed(name, preds_all):
        rows = eval_per_image(preds_all, gts)
        oof_rows[name] = rows
        fold_stds[name] = float(np.std([np.mean([rows[i]['abs_rel'] for i in range(n) if folds[i] == f]) for f in range(5)]))

    # B0
    record_fixed('B0', base_tr)

    # B1 (5-fold CV)
    b1_oof = [None] * n
    for f in range(5):
        tr_i = [i for i in range(n) if folds[i] != f]
        va_i = [i for i in range(n) if folds[i] == f]
        s = fit_global_scale([base_tr[i] for i in tr_i], [gts[i] for i in tr_i])
        for i in va_i:
            b1_oof[i] = metrics(base_tr[i] * s, gts[i])
    oof_rows['B1'] = b1_oof
    fold_stds['B1'] = float(np.std([np.mean([b1_oof[i]['abs_rel'] for i in range(n) if folds[i] == f]) for f in range(5)]))
    frozen_params['B1_scale'] = fit_global_scale(base_tr, gts)

    # Per-variant global scales for Direction E efficiency table
    frozen_params['variant_scales'] = {
        var: fit_global_scale(arr.astype(np.float32), gts) for var, arr in vars_tr.items()
    }

    scale_cands = {'B1': base_tr * frozen_params['B1_scale']}

    # B2 & B4a (if predicted intrinsics cached)
    if 'base' in intr_tr:
        b2_all = [base_tr[i] * focal_ratio_factor(intr_tr['base'][i]) for i in range(n)]
        record_fixed('B2', b2_all)
        scale_cands['B2'] = b2_all

        b4a_oof = [None] * n
        for f in range(5):
            tr_i = [i for i in range(n) if folds[i] != f]
            va_i = [i for i in range(n) if folds[i] == f]
            s = fit_global_scale([b2_all[i] for i in tr_i], [gts[i] for i in tr_i])
            for i in va_i:
                b4a_oof[i] = metrics(b2_all[i] * s, gts[i])
        oof_rows['B4a'] = b4a_oof
        fold_stds['B4a'] = float(np.std([np.mean([b4a_oof[i]['abs_rel'] for i in range(n) if folds[i] == f]) for f in range(5)]))
        frozen_params['B4a_scale'] = fit_global_scale(b2_all, gts)
        scale_cands['B4a'] = [b2_all[i] * frozen_params['B4a_scale'] for i in range(n)]

    # B3 & B4b (if K variant cached)
    if 'K' in vars_tr:
        k_tr = vars_tr['K'].astype(np.float32)
        record_fixed('B3', k_tr)
        scale_cands['B3'] = k_tr

        b4b_oof = [None] * n
        for f in range(5):
            tr_i = [i for i in range(n) if folds[i] != f]
            va_i = [i for i in range(n) if folds[i] == f]
            s = fit_global_scale([k_tr[i] for i in tr_i], [gts[i] for i in tr_i])
            for i in va_i:
                b4b_oof[i] = metrics(k_tr[i] * s, gts[i])
        oof_rows['B4b'] = b4b_oof
        fold_stds['B4b'] = float(np.std([np.mean([b4b_oof[i]['abs_rel'] for i in range(n) if folds[i] == f]) for f in range(5)]))
        frozen_params['B4b_scale'] = fit_global_scale(k_tr, gts)
        scale_cands['B4b'] = k_tr * frozen_params['B4b_scale']

    # B5: learned per-image ridge scale from predicted intrinsics + confidence + pooled features
    if 'base' in intr_tr:
        X_tr = build_b5_features(base_tr, intr_tr.get('base'), conf_tr, feat_tr)
        y_tr = np.array([np.log(oof_rows['B0'][i]['median_ratio']) for i in range(n)], dtype=np.float64)
        b5_oof = [None] * n
        b5_preds_oof = [None] * n
        for f in range(5):
            tr_i = np.array([i for i in range(n) if folds[i] != f])
            va_i = np.array([i for i in range(n) if folds[i] == f])
            m_f = fit_ridge_cv(X_tr[tr_i], y_tr[tr_i])
            s_va = predict_ridge_scale(m_f, X_tr[va_i])
            for j, i in enumerate(va_i):
                p_i = base_tr[i] * float(s_va[j])
                b5_preds_oof[i] = p_i
                b5_oof[i] = metrics(p_i, gts[i])
        oof_rows['B5'] = b5_oof
        fold_stds['B5'] = float(np.std([np.mean([b5_oof[i]['abs_rel'] for i in range(n) if folds[i] == f]) for f in range(5)]))
        m_full = fit_ridge_cv(X_tr, y_tr)
        np.savez(out_dir / 'b5_ridge_weights.npz', mu=m_full['mu'], sd=m_full['sd'], w=m_full['w'], alpha=m_full['alpha'])
        frozen_params['B5_alpha'] = m_full['alpha']
        frozen_params['B5_weights_file'] = 'b5_ridge_weights.npz'
        frozen_params['B5_has_conf'] = conf_tr is not None
        frozen_params['B5_has_feat'] = feat_tr is not None
        # Keep strictly out-of-fold predictions in scale_cands so C_best_scale train CV has zero in-sample leakage
        scale_cands['B5'] = b5_preds_oof

    # Best pure scale candidate on train OOF to pair with C and D1
    best_scale_name = min(scale_cands.keys(), key=lambda c: summarize_metrics(oof_rows[c])['mean_abs_rel'])
    frozen_params['best_scale_for_C'] = best_scale_name

    # C (edge-aware on B0) and C_best_scale via nested 5-fold CV over (radius, eps, grad_thr)
    c_grid = [(r, e, t) for r in (2, 4, 8) for e in (1e-3, 1e-2, 1e-1) for t in (0.02, 0.05, 0.10)]

    def cv_edge_aware(base_list, param_key):
        grid_rows = {}
        for cfg in c_grid:
            grid_rows[cfg] = [metrics(apply_edge_aware(base_list[i], rgbs[i], *cfg), gts[i]) for i in range(n)]
        oof = [None] * n
        for f in range(5):
            tr_i = [i for i in range(n) if folds[i] != f]
            va_i = [i for i in range(n) if folds[i] == f]
            best_cfg = min(c_grid, key=lambda cfg: float(np.mean([grid_rows[cfg][i]['abs_rel'] for i in tr_i])))
            for i in va_i:
                oof[i] = grid_rows[best_cfg][i]
        full_best = min(c_grid, key=lambda cfg: float(np.mean([r['abs_rel'] for r in grid_rows[cfg]])))
        frozen_params[param_key] = {'radius': full_best[0], 'eps': full_best[1], 'grad_thr': full_best[2]}
        return oof, float(np.std([np.mean([oof[i]['abs_rel'] for i in range(n) if folds[i] == f]) for f in range(5)]))

    oof_rows['C'], fold_stds['C'] = cv_edge_aware(base_tr, 'C_params')
    oof_rows['C_best_scale'], fold_stds['C_best_scale'] = cv_edge_aware(scale_cands[best_scale_name], 'C_best_scale_params')

    # D1, D2, and D1_best_scale (TTA on available {base, flip, res_lo, res_hi})
    tta_keys = [k for k in ('base', 'flip', 'res_lo', 'res_hi') if k in vars_tr]
    if len(tta_keys) >= 2:
        tta_stacks = [np.stack([vars_tr[k][i].astype(np.float32) for k in tta_keys], axis=0) for i in range(n)]
        d1_all = [np.median(st, axis=0).astype(np.float32) for st in tta_stacks]
        record_fixed('D1', d1_all)

        taus = (0.02, 0.05, 0.10, 0.20)
        d2_grid = {tau: [metrics(apply_tta_blend(base_tr[i], tta_stacks[i], tau), gts[i]) for i in range(n)] for tau in taus}
        d2_oof = [None] * n
        for f in range(5):
            tr_i = [i for i in range(n) if folds[i] != f]
            va_i = [i for i in range(n) if folds[i] == f]
            best_tau = min(taus, key=lambda tau: float(np.mean([d2_grid[tau][i]['abs_rel'] for i in tr_i])))
            for i in va_i:
                d2_oof[i] = d2_grid[best_tau][i]
        oof_rows['D2'] = d2_oof
        fold_stds['D2'] = float(np.std([np.mean([d2_oof[i]['abs_rel'] for i in range(n) if folds[i] == f]) for f in range(5)]))
        frozen_params['D2_tau'] = float(min(taus, key=lambda tau: float(np.mean([r['abs_rel'] for r in d2_grid[tau]]))))

        # D1 + focal-ratio (if B2/B4a available) + fold-fitted residual global scale
        d1_pre = (
            [d1_all[i] * focal_ratio_factor(intr_tr['base'][i]) for i in range(n)]
            if ('base' in intr_tr and best_scale_name in ('B2', 'B4a'))
            else d1_all
        )
        d1s_oof = [None] * n
        for f in range(5):
            tr_i = [i for i in range(n) if folds[i] != f]
            va_i = [i for i in range(n) if folds[i] == f]
            s = fit_global_scale([d1_pre[i] for i in tr_i], [gts[i] for i in tr_i])
            for i in va_i:
                d1s_oof[i] = metrics(d1_pre[i] * s, gts[i])
        oof_rows['D1_best_scale'] = d1s_oof
        fold_stds['D1_best_scale'] = float(np.std([np.mean([d1s_oof[i]['abs_rel'] for i in range(n) if folds[i] == f]) for f in range(5)]))
        frozen_params['D1_use_focal_ratio'] = bool('base' in intr_tr and best_scale_name in ('B2', 'B4a'))
        frozen_params['D1_residual_scale'] = fit_global_scale(d1_pre, gts)

    # D1K
    if 'K' in vars_tr and 'Kflip' in vars_tr:
        d1k_all = [np.median(np.stack([vars_tr['K'][i].astype(np.float32), vars_tr['Kflip'][i].astype(np.float32)], axis=0), axis=0) for i in range(n)]
        record_fixed('D1K', d1k_all)

    # Oracle (upper bound only)
    o_all = [base_tr[i] / metrics(base_tr[i], gts[i])['median_ratio'] for i in range(n)]
    record_fixed('O', o_all)

    b1_abs = np.array([r['abs_rel'] for r in oof_rows['B1']])
    summary_rows = []
    for cand, rows in oof_rows.items():
        sm = summarize_metrics(rows)
        is_oracle = (cand == 'O')
        p_val = None
        if not is_oracle and cand != 'B1':
            c_abs = np.array([r['abs_rel'] for r in rows])
            if np.any(c_abs != b1_abs):
                p_val = float(wilcoxon(c_abs, b1_abs).pvalue)
            else:
                p_val = 1.0
        summary_rows.append({
            'candidate': cand,
            'oracle': is_oracle,
            **sm,
            'fold_abs_rel_std': fold_stds[cand],
            'wilcoxon_p_vs_B1': p_val,
            'compute_tier': COMPUTE_TIER.get(cand, 99),
        })

    selected_name, reason = select_best_candidate(summary_rows)
    sel_csv = out_dir / 'selection_train.csv'
    with sel_csv.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    selection = {
        'selected_candidate': selected_name,
        'selection_reason': reason,
        'tta_keys': tta_keys,
        'frozen_params': frozen_params,
        'train_summary': summary_rows,
    }
    (out_dir / 'selection.json').write_text(json.dumps(selection, indent=2), encoding='utf-8')
    print(f'Selected: {selected_name} ({reason}). Wrote {sel_csv} and selection.json', flush=True)


def run_test(args):
    out_dir = args.out or (args.cache_dir / 'candidates')
    sel_path = out_dir / 'selection.json'
    if not sel_path.exists():
        raise SystemExit(f'Refusing --stage test: {sel_path} not found. Run --stage select first.')
    selection = json.loads(sel_path.read_text(encoding='utf-8'))
    fp = selection['frozen_params']
    selected_name = selection['selected_candidate']

    idx, rgbs, gts, vars_te, intr_te, conf_te, feat_te = load_split_cache(
        args.cache_dir, args.nyu_mat, args.splits, 'test'
    )
    n = len(idx)
    base_te = vars_te['base'].astype(np.float32)

    preds = {'B0': base_te, 'B1': base_te * fp['B1_scale']}
    scale_cands = {'B1': preds['B1']}
    if 'base' in intr_te:
        preds['B2'] = [base_te[i] * focal_ratio_factor(intr_te['base'][i]) for i in range(n)]
        scale_cands['B2'] = preds['B2']
        if 'B4a_scale' in fp:
            preds['B4a'] = [preds['B2'][i] * fp['B4a_scale'] for i in range(n)]
            scale_cands['B4a'] = preds['B4a']
    if 'K' in vars_te:
        preds['B3'] = vars_te['K'].astype(np.float32)
        scale_cands['B3'] = preds['B3']
        if 'B4b_scale' in fp:
            preds['B4b'] = preds['B3'] * fp['B4b_scale']
            scale_cands['B4b'] = preds['B4b']

    if 'B5_weights_file' in fp and (out_dir / fp['B5_weights_file']).exists() and 'base' in intr_te:
        w_npz = np.load(out_dir / fp['B5_weights_file'])
        m_b5 = {'mu': w_npz['mu'], 'sd': w_npz['sd'], 'w': w_npz['w']}
        X_te = build_b5_features(
            base_te,
            intr_te.get('base'),
            conf_te if fp.get('B5_has_conf') else None,
            feat_te if fp.get('B5_has_feat') else None,
        )
        s_te = predict_ridge_scale(m_b5, X_te)
        preds['B5'] = [base_te[i] * float(s_te[i]) for i in range(n)]
        scale_cands['B5'] = preds['B5']

    cp = fp['C_params']
    preds['C'] = [apply_edge_aware(base_te[i], rgbs[i], cp['radius'], cp['eps'], cp['grad_thr']) for i in range(n)]
    cb_name = fp['best_scale_for_C']
    cbp = fp['C_best_scale_params']
    if cb_name in scale_cands:
        preds['C_best_scale'] = [
            apply_edge_aware(scale_cands[cb_name][i], rgbs[i], cbp['radius'], cbp['eps'], cbp['grad_thr'])
            for i in range(n)
        ]

    tta_keys = [k for k in selection.get('tta_keys', []) if k in vars_te]
    if len(tta_keys) >= 2:
        tta_stacks = [np.stack([vars_te[k][i].astype(np.float32) for k in tta_keys], axis=0) for i in range(n)]
        preds['D1'] = [np.median(st, axis=0).astype(np.float32) for st in tta_stacks]
        preds['D2'] = [apply_tta_blend(base_te[i], tta_stacks[i], fp['D2_tau']) for i in range(n)]
        if 'D1_residual_scale' in fp:
            d1_pre = (
                [preds['D1'][i] * focal_ratio_factor(intr_te['base'][i]) for i in range(n)]
                if (fp.get('D1_use_focal_ratio') and 'base' in intr_te)
                else preds['D1']
            )
            preds['D1_best_scale'] = [d1_pre[i] * fp['D1_residual_scale'] for i in range(n)]

    if 'K' in vars_te and 'Kflip' in vars_te:
        preds['D1K'] = [
            np.median(np.stack([vars_te['K'][i].astype(np.float32), vars_te['Kflip'][i].astype(np.float32)], axis=0), axis=0)
            for i in range(n)
        ]

    preds['O'] = [base_te[i] / metrics(base_te[i], gts[i])['median_ratio'] for i in range(n)]

    per_cand_rows = {}
    for cand, plist in preds.items():
        rows = [{'index0': int(idx[i]), **metrics(plist[i], gts[i])} for i in range(n)]
        per_cand_rows[cand] = rows
        with (out_dir / f'per_image_test_{cand}.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['index0', 'abs_rel', 'rmse', 'delta1', 'median_ratio'])
            writer.writeheader()
            writer.writerows(rows)

    b0_abs = np.array([r['abs_rel'] for r in per_cand_rows['B0']])
    b1_abs = np.array([r['abs_rel'] for r in per_cand_rows['B1']])

    table = []
    for cand, rows in per_cand_rows.items():
        sm = summarize_metrics(rows)
        c_abs = np.array([r['abs_rel'] for r in rows])
        ci0 = bootstrap_diff_ci(c_abs, b0_abs)
        ci1 = bootstrap_diff_ci(c_abs, b1_abs)
        table.append({
            'candidate': cand,
            'oracle': (cand == 'O'),
            'selected': (cand == selected_name),
            **sm,
            'vs_B0_improved': int(np.sum(c_abs < b0_abs)),
            'vs_B0_worsened': int(np.sum(c_abs > b0_abs)),
            'vs_B0_diff_ci95_lo': ci0[0],
            'vs_B0_diff_ci95_hi': ci0[1],
            'vs_B1_improved': int(np.sum(c_abs < b1_abs)),
            'vs_B1_worsened': int(np.sum(c_abs > b1_abs)),
            'vs_B1_diff_ci95_lo': ci1[0],
            'vs_B1_diff_ci95_hi': ci1[1],
        })

    with (out_dir / 'test_all_candidates.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        writer.writeheader()
        writer.writerows(table)

    # Error decomposition (oracle is upper bound only)
    b0_m = summarize_metrics(per_cand_rows['B0'])['mean_abs_rel']
    b1_m = summarize_metrics(per_cand_rows['B1'])['mean_abs_rel']
    sel_m = summarize_metrics(per_cand_rows[selected_name])['mean_abs_rel']
    o_m = summarize_metrics(per_cand_rows['O'])['mean_abs_rel']
    decomp = {
        'B0_abs_rel': b0_m,
        'B1_abs_rel': b1_m,
        'selected_candidate': selected_name,
        'selected_abs_rel': sel_m,
        'oracle_abs_rel': o_m,
        'scale_error_share_of_B0': (b0_m - o_m) / b0_m if b0_m > 0 else None,
        'oracle_gap_removed_by_selected': (b0_m - sel_m) / (b0_m - o_m) if (b0_m - o_m) > 0 else None,
        'note': 'Oracle uses per-image test GT scale and is an upper-bound diagnostic only.',
    }
    (out_dir / 'error_decomposition.json').write_text(json.dumps(decomp, indent=2), encoding='utf-8')

    # Direction E efficiency trade-off table across cached variants (raw and train-scaled)
    run_json_path = args.cache_dir / 'run.json'
    if run_json_path.exists():
        run_meta = json.loads(run_json_path.read_text(encoding='utf-8'))
        test_vmeta = run_meta.get('splits', {}).get('test', {}).get('variants', {})
        vscales = fp.get('variant_scales', {})
        eff_rows = []
        for var in ('res_lo', 'base', 'res_hi', 'K', 'flip', 'Kflip'):
            if var not in vars_te:
                continue
            v_arr = vars_te[var].astype(np.float32)
            sm_raw = summarize_metrics(eval_per_image(v_arr, gts))
            sc_val = float(vscales.get(var, 1.0))
            sm_sc = summarize_metrics(eval_per_image(v_arr * sc_val, gts))
            vm = test_vmeta.get(var, {})
            eff_rows.append({
                'variant': var,
                'ms_per_image': vm.get('ms_per_image'),
                'peak_MiB': vm.get('peak_MiB'),
                'raw_abs_rel': sm_raw['mean_abs_rel'],
                'raw_rmse': sm_raw['mean_rmse'],
                'raw_delta1': sm_raw['mean_delta1'],
                'train_scale': sc_val,
                'scaled_abs_rel': sm_sc['mean_abs_rel'],
                'scaled_rmse': sm_sc['mean_rmse'],
                'scaled_delta1': sm_sc['mean_delta1'],
            })
        if eff_rows:
            with (out_dir / 'efficiency_tradeoff.csv').open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(eff_rows[0].keys()))
                writer.writeheader()
                writer.writerows(eff_rows)

    # H1 scale vs focal ratio CSV across train and test
    svf_rows = []
    for sp in ('train', 'test'):
        ip = args.cache_dir / sp / 'intrinsics_base.npy'
        cp = args.cache_dir / sp / 'per_image_base.csv'
        if ip.exists() and cp.exists():
            intrs = np.load(ip)
            with cp.open('r', encoding='utf-8') as f:
                crows = list(csv.DictReader(f))
            for r, K_p in zip(crows, intrs):
                fx_p, fy_p = float(K_p[0, 0]), float(K_p[1, 1])
                svf_rows.append({
                    'split': sp,
                    'index0': int(r['index0']),
                    'fx_pred': fx_p,
                    'fy_pred': fy_p,
                    'fx_pred_over_true': fx_p / NYU_FX,
                    'fy_pred_over_true': fy_p / NYU_FY,
                    'median_ratio': float(r['median_ratio']),
                    'abs_rel_B0': float(r['abs_rel']),
                })
    if svf_rows:
        with (out_dir / 'scale_vs_focal.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(svf_rows[0].keys()))
            writer.writeheader()
            writer.writerows(svf_rows)

    print(f'Wrote test_all_candidates.csv, error_decomposition.json, scale_vs_focal.csv in {out_dir}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--nyu-mat', type=Path, default=ROOT / 'data' / 'nyu' / 'nyu_depth_v2_labeled.mat')
    parser.add_argument('--splits', type=Path, default=ROOT / 'data' / 'nyu' / 'splits.mat')
    parser.add_argument('--out', type=Path, help='Defaults to <cache-dir>/candidates')
    parser.add_argument('--stage', choices=['select', 'test'], required=True)
    args = parser.parse_args()

    if args.stage == 'select':
        run_select(args)
    else:
        run_test(args)


if __name__ == '__main__':
    main()
