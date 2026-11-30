"""One-shot NYU Depth V2 inference cache for Part 3 multi-candidate evaluation.

Does not modify or overwrite existing baseline scripts/outputs. Supports --probe-only
for API inspection on one image, then full caching of predictions, predicted
intrinsics, confidence maps, pooled encoder features, image metadata, and per-variant
timings/memory into an explicit --out dir.
"""
import argparse
import csv
import hashlib
import inspect
import json
import socket
import subprocess
import sys
import time
import warnings
from pathlib import Path

import cv2
import h5py
import numpy as np
import scipy.io

ROOT = Path(__file__).resolve().parents[1]
CROP = (slice(45, 471), slice(41, 601))
MIN_D, MAX_D = 1e-3, 10.0

# NYU Depth V2 RGB camera intrinsics (640x480), from official NYU toolbox camera_params.
NYU_FX = 518.8579
NYU_FY = 519.4696
NYU_CX = 325.5824
NYU_CY = 253.7362
NYU_K = np.array(
    [[NYU_FX, 0.0, NYU_CX],
     [0.0, NYU_FY, NYU_CY],
     [0.0, 0.0, 1.0]],
    dtype=np.float32,
)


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


def make_K_matrix(fx, fy, cx, cy):
    return np.array(
        [[fx, 0.0, cx],
         [0.0, fy, cy],
         [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def summarize_output_dict(out):
    info = {}
    if isinstance(out, dict):
        for k, v in out.items():
            if hasattr(v, 'shape') and hasattr(v, 'dtype'):
                info[k] = {'shape': list(v.shape), 'dtype': str(v.dtype)}
            else:
                info[k] = {'type': type(v).__name__}
    return info


def extract_intrinsics(out):
    if not isinstance(out, dict):
        return None
    for key in ('intrinsics', 'K', 'camera', 'camera_intrinsics'):
        if key in out and hasattr(out[key], 'detach'):
            arr = out[key].detach().float().cpu().numpy()
            arr = np.squeeze(arr)
            if arr.shape == (3, 3):
                return arr.astype(np.float32)
    return None


def extract_confidence(out):
    if not isinstance(out, dict):
        return None
    for key in ('confidence', 'conf'):
        if key in out and hasattr(out[key], 'detach'):
            arr = out[key].detach().float().cpu().numpy()
            arr = np.squeeze(arr)
            if arr.ndim == 2:
                return arr
    return None


def extract_pooled_features(out):
    if not isinstance(out, dict) or 'depth_features' not in out:
        return None
    feat = out['depth_features']
    if not hasattr(feat, 'detach') or feat.ndim != 4:
        return None
    f = feat[0].detach().float()
    mu = f.mean(dim=(1, 2)).cpu().numpy()
    sd = f.std(dim=(1, 2)).cpu().numpy()
    return np.concatenate([mu, sd], axis=0).astype(np.float16)


def build_camera_arg(mode, K_np, torch):
    K_t = torch.from_numpy(K_np).cuda().unsqueeze(0)  # [1, 3, 3]
    if mode == 'pinhole':
        from unidepth.utils.camera import Pinhole
        return Pinhole(K=K_t)
    if mode == 'tensor':
        return K_t
    raise ValueError(f'Unknown camera mode: {mode}')


def detect_camera_mode(model, tensor, torch, out_base=None):
    if out_base is None:
        out_base = model.infer(tensor)
    d_base = out_base['depth'].detach().float()
    attempts = []
    for mode in ('pinhole', 'tensor'):
        try:
            cam = build_camera_arg(mode, NYU_K, torch)
            out = model.infer(tensor, cam)
            d_cam = out['depth'].detach().float()
            max_diff = float(torch.max(torch.abs(d_cam - d_base)).item())
            mean_ratio = float((d_cam.mean() / d_base.mean()).item())
            attempts.append({
                'mode': mode,
                'ok': True,
                'outputs': summarize_output_dict(out),
                'intrinsics': extract_intrinsics(out).tolist() if extract_intrinsics(out) is not None else None,
                'depth_max_abs_diff_vs_base': max_diff,
                'depth_mean_ratio_vs_base': mean_ratio,
                'camera_changes_depth': bool(max_diff > 1e-5),
            })
            return mode, attempts
        except Exception as exc:
            attempts.append({'mode': mode, 'ok': False, 'error': f'{type(exc).__name__}: {exc}'})
    return None, attempts


def load_model(model_arg):
    import torch
    try:
        from unidepth.models import UniDepthV2
    except ImportError:
        repo = ROOT / 'third_party' / 'UniDepth'
        if repo.is_dir() and str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        from unidepth.models import UniDepthV2
    warnings.filterwarnings('ignore', message='.*resolution_level not set.*')
    model = UniDepthV2.from_pretrained(model_arg).cuda().eval()
    return model, torch


def compute_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def git_head_or_none(repo_dir):
    if not (repo_dir / '.git').exists():
        return None
    try:
        return subprocess.check_output(
            ['git', '-C', str(repo_dir), 'rev-parse', 'HEAD'],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return None


def parse_res_value(s):
    s = s.strip()
    try:
        return int(s)
    except ValueError:
        return float(s)


def _decode_h5_str_array(f, key, count):
    if key not in f:
        return [''] * count
    ds = np.asarray(f[key]).ravel()
    out = []
    for k in range(min(count, len(ds))):
        try:
            chars = np.asarray(f[ds[k]]).ravel()
            out.append(''.join(chr(int(c)) for c in chars if int(c) != 0))
        except Exception:
            out.append('')
    if len(out) < count:
        out.extend([''] * (count - len(out)))
    return out


def export_nyu_metadata(h5_file, split_indices, out_csv):
    """Export lightweight scene/GT depth summary CSV (~80 KB) for stratified analysis."""
    total = int(h5_file['depths'].shape[0])
    scene_types = _decode_h5_str_array(h5_file, 'sceneTypes', total)
    scenes = _decode_h5_str_array(h5_file, 'scenes', total)
    depths = h5_file['depths']
    rows = []
    for sp, indices in split_indices.items():
        for idx in indices:
            i = int(idx)
            gt = depths[i].T.astype(np.float32)[CROP]
            valid = (gt >= MIN_D) & (gt <= MAX_D)
            gv = gt[valid]
            p10, p50, p90 = np.percentile(gv, [10, 50, 90]) if len(gv) else (0.0, 0.0, 0.0)
            rows.append({
                'index0': i,
                'split': sp,
                'scene_type': scene_types[i],
                'scene': scenes[i],
                'gt_p10_m': float(p10),
                'gt_median_m': float(p50),
                'gt_p90_m': float(p90),
                'gt_valid_frac': float(valid.mean()),
            })
    with out_csv.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_probe(args):
    args.out.mkdir(parents=True, exist_ok=True)
    model, torch = load_model(args.model)

    attrs = {}
    for name in ('resolution_level', 'pixels_bounds', 'shape_constraints', 'interpolation_mode'):
        if hasattr(model, name):
            val = getattr(model, name)
            attrs[name] = {'present': True, 'type': type(val).__name__, 'repr': repr(val)}
        else:
            attrs[name] = {'present': False}

    sig = str(inspect.signature(model.infer))
    try:
        src_lines = inspect.getsource(type(model).infer).splitlines()[:90]
        (args.out / 'api_probe_infer_src.txt').write_text('\n'.join(src_lines) + '\n', encoding='utf-8')
    except Exception as exc:
        (args.out / 'api_probe_infer_src.txt').write_text(f'Failed to get source: {exc}\n', encoding='utf-8')

    indices = scipy.io.loadmat(args.splits)['testNdxs'].ravel().astype(int) - 1
    idx0 = int(indices[0])
    with h5py.File(args.nyu_mat, 'r') as f:
        rgb = f['images'][idx0].transpose(2, 1, 0)
    tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)

    out_base = model.infer(tensor)
    pred_K = extract_intrinsics(out_base)
    cam_mode, cam_attempts = detect_camera_mode(model, tensor, torch, out_base=out_base)

    probe = {
        'torch': torch.__version__,
        'cuda_available': torch.cuda.is_available(),
        'gpu': torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        'model': args.model,
        'sample_test_index0': idx0,
        'infer_signature': sig,
        'model_attributes': attrs,
        'infer_rgb_outputs': summarize_output_dict(out_base),
        'predicted_intrinsics': pred_K.tolist() if pred_K is not None else None,
        'nyu_true_K': NYU_K.tolist(),
        'camera_mode_working': cam_mode,
        'camera_attempts': cam_attempts,
    }
    (args.out / 'api_probe.json').write_text(json.dumps(probe, indent=2), encoding='utf-8')
    print(json.dumps(probe, indent=2))


def run_cache(args):
    if args.out.exists() and any(args.out.iterdir()) and not args.resume:
        raise SystemExit(f'Refusing to overwrite non-empty output dir {args.out}; pass --resume to continue.')
    args.out.mkdir(parents=True, exist_ok=True)

    variants = [v.strip() for v in args.variants.split(',') if v.strip()]
    lo_str, hi_str = args.res_levels.split(',')
    res_map = {'res_lo': parse_res_value(lo_str), 'res_hi': parse_res_value(hi_str)}

    model, torch = load_model(args.model)
    orig_had_res_level = hasattr(model, 'resolution_level')
    orig_res_level = getattr(model, 'resolution_level', None)
    sc = getattr(model, 'shape_constraints', None)
    # UniDepthV2 checks hasattr(self, "resolution_level") dynamically inside infer()
    # when shape_constraints["pixels_min"/"pixels_max"] are present; by default the
    # attribute is unset, so restoring default bounds requires delattr().
    supports_res_level = orig_had_res_level or (
        isinstance(sc, dict) and 'pixels_min' in sc and 'pixels_max' in sc
    )

    splits_mat = scipy.io.loadmat(args.splits)
    split_names = ['train', 'test'] if args.split == 'both' else [args.split]
    split_indices = {}
    for sp in split_names:
        key = {'train': 'trainNdxs', 'test': 'testNdxs'}[sp]
        idx = splits_mat[key].ravel().astype(int) - 1
        if args.limit:
            idx = idx[:args.limit]
        split_indices[sp] = idx

    with h5py.File(args.nyu_mat, 'r') as f:
        warm_rgb = f['images'][int(split_indices[split_names[0]][0])].transpose(2, 1, 0)
        try:
            export_nyu_metadata(f, split_indices, args.out / 'nyu_image_meta.csv')
        except Exception as exc:
            warnings.warn(f'Metadata export skipped: {exc}')

    warm_tensor = torch.from_numpy(np.ascontiguousarray(warm_rgb)).permute(2, 0, 1)
    cam_mode, cam_attempts = detect_camera_mode(model, warm_tensor, torch)

    model_path = Path(args.model)
    safetensors_path = model_path / 'model.safetensors' if model_path.is_dir() else None
    run_meta = {
        'command': sys.argv,
        'hostname': socket.gethostname(),
        'torch': torch.__version__,
        'gpu': torch.cuda.get_device_name(),
        'model': args.model,
        'model_safetensors_sha256': compute_sha256(safetensors_path) if safetensors_path and safetensors_path.is_file() else None,
        'unidepth_git_commit': git_head_or_none(ROOT / 'third_party' / 'UniDepth'),
        'camera_mode_working': cam_mode,
        'camera_attempts': cam_attempts,
        'orig_had_resolution_level': orig_had_res_level,
        'supports_resolution_level': supports_res_level,
        'res_levels': res_map,
        'variants_requested': variants,
        'splits': {},
    }

    with h5py.File(args.nyu_mat, 'r') as f:
        images, depths = f['images'], f['depths']
        for sp in split_names:
            indices = split_indices[sp]
            sp_dir = args.out / sp
            sp_dir.mkdir(parents=True, exist_ok=True)
            run_meta['splits'][sp] = {'images': int(len(indices)), 'variants': {}}

            for var in variants:
                if var in ('K', 'Kflip') and cam_mode is None:
                    warnings.warn(f'Skipping variant {var}: model.infer(rgb, camera) unsupported.')
                    run_meta['splits'][sp]['variants'][var] = {'skipped': 'camera_unsupported'}
                    continue
                if var in ('res_lo', 'res_hi') and not supports_res_level:
                    warnings.warn(f'Skipping variant {var}: model does not support resolution_level.')
                    run_meta['splits'][sp]['variants'][var] = {'skipped': 'no_resolution_level'}
                    continue

                depth_npz = sp_dir / f'depth_{var}.npz'
                csv_path = sp_dir / f'per_image_{var}.csv'
                if args.resume and depth_npz.exists() and csv_path.exists():
                    with np.load(depth_npz) as z:
                        if len(z['index0']) == len(indices) and np.array_equal(z['index0'], indices):
                            print(f'[resume] {sp}/{var} already complete, skipping.', flush=True)
                            continue

                is_flip = var in ('flip', 'Kflip')
                use_K = var in ('K', 'Kflip')
                K_flip = make_K_matrix(NYU_FX, NYU_FY, 640.0 - 1.0 - NYU_CX, NYU_CY)

                try:
                    if var in res_map:
                        model.resolution_level = res_map[var]

                    # Warmup 1 image
                    w_rgb = images[int(indices[0])].transpose(2, 1, 0)
                    if is_flip:
                        w_rgb = np.ascontiguousarray(w_rgb[:, ::-1, :])
                    w_t = torch.from_numpy(np.ascontiguousarray(w_rgb)).permute(2, 0, 1)
                    if use_K:
                        cam_w = build_camera_arg(cam_mode, K_flip if is_flip else NYU_K, torch)
                        model.infer(w_t, cam_w)
                    else:
                        model.infer(w_t)
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()

                    rows, preds, confs, intrs, feats, times = [], [], [], [], [], []
                    save_extra = var in ('base', 'K')
                    for n, idx in enumerate(indices):
                        rgb = images[int(idx)].transpose(2, 1, 0)
                        gt = depths[int(idx)].T.astype(np.float32)
                        rgb_in = np.ascontiguousarray(rgb[:, ::-1, :]) if is_flip else np.ascontiguousarray(rgb)
                        tensor = torch.from_numpy(rgb_in).permute(2, 0, 1)

                        if use_K:
                            cam = build_camera_arg(cam_mode, K_flip if is_flip else NYU_K, torch)

                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        out = model.infer(tensor, cam) if use_K else model.infer(tensor)
                        torch.cuda.synchronize()
                        times.append(time.perf_counter() - t0)

                        pred = out['depth'][0, 0].float().cpu().numpy()
                        if pred.shape != gt.shape:
                            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
                        if is_flip:
                            pred = np.ascontiguousarray(pred[:, ::-1])

                        rows.append({'index0': int(idx), 'split': sp, **metrics(pred, gt)})
                        preds.append(pred.astype(np.float16))

                        if save_extra:
                            intr = extract_intrinsics(out)
                            if intr is not None:
                                intrs.append(intr)
                            conf = extract_confidence(out)
                            if conf is not None:
                                if conf.shape != gt.shape:
                                    conf = cv2.resize(conf, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
                                confs.append(conf.astype(np.float16))
                            if var == 'base':
                                pf = extract_pooled_features(out)
                                if pf is not None:
                                    feats.append(pf)

                        if n % 50 == 0:
                            print(f'[{sp}/{var}] {n}/{len(indices)} {rows[-1]}', flush=True)

                    peak_mib = float(torch.cuda.max_memory_allocated() / 2 ** 20)
                finally:
                    if orig_had_res_level:
                        model.resolution_level = orig_res_level
                    elif hasattr(model, 'resolution_level'):
                        delattr(model, 'resolution_level')

                np.savez_compressed(depth_npz, index0=indices, depth=np.stack(preds))
                with csv_path.open('w', newline='', encoding='utf-8') as stream:
                    writer = csv.DictWriter(stream, fieldnames=['index0', 'split', 'abs_rel', 'rmse', 'delta1', 'median_ratio'])
                    writer.writeheader()
                    writer.writerows(rows)
                if save_extra and len(intrs) == len(indices):
                    np.save(sp_dir / f'intrinsics_{var}.npy', np.stack(intrs))
                if save_extra and len(confs) == len(indices):
                    np.savez_compressed(sp_dir / f'confidence_{var}.npz', index0=indices, confidence=np.stack(confs))
                if var == 'base' and len(feats) == len(indices):
                    np.save(sp_dir / 'features_base.npy', np.stack(feats))

                summary_v = {
                    'images': len(rows),
                    'abs_rel': float(np.mean([r['abs_rel'] for r in rows])),
                    'rmse': float(np.mean([r['rmse'] for r in rows])),
                    'delta1': float(np.mean([r['delta1'] for r in rows])),
                    'median_of_median_ratio': float(np.median([r['median_ratio'] for r in rows])),
                    'ms_per_image': 1000.0 * float(np.mean(times)),
                    'peak_MiB': peak_mib,
                }
                run_meta['splits'][sp]['variants'][var] = summary_v
                print(f'DONE [{sp}/{var}]: {json.dumps(summary_v)}', flush=True)

    if 'test' in run_meta['splits'] and 'base' in run_meta['splits']['test']['variants']:
        base_v = run_meta['splits']['test']['variants']['base']
        if 'abs_rel' in base_v:
            run_meta['sanity_base_test_abs_rel'] = base_v['abs_rel']
            run_meta['sanity_expected_abs_rel'] = 0.11454077

    (args.out / 'run.json').write_text(json.dumps(run_meta, indent=2), encoding='utf-8')
    print(f'Wrote {args.out / "run.json"}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--nyu-mat', type=Path, default=ROOT / 'data' / 'nyu' / 'nyu_depth_v2_labeled.mat')
    parser.add_argument('--splits', type=Path, default=ROOT / 'data' / 'nyu' / 'splits.mat')
    parser.add_argument('--model', default='lpiccinelli/unidepth-v2-vits14',
                        help='HF repo id or local snapshot directory')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--split', choices=['train', 'test', 'both'], default='both')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--variants', default='base,flip,K,Kflip,res_lo,res_hi')
    parser.add_argument('--res-levels', default='0,9', help='lo,hi values for model.resolution_level in [0, 10)')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--probe-only', action='store_true')
    args = parser.parse_args()

    if args.probe_only:
        run_probe(args)
    else:
        run_cache(args)


if __name__ == '__main__':
    main()
