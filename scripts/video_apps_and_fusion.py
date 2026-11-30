"""Video Direction A (flow-guided temporal fusion) + Mandatory Application A3 (video bokeh).

Reads saved NPZs from --in-dir (read-only) and writes all new videos, figures, and
quantitative diagnostics exclusively to --out-dir. Uses only stdlib + numpy + cv2.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


def compute_flows(frames, max_fb_px=1.0):
    """Return per-pair (t=1..T-1) backward maps, fb_err, valid_mask, and gray grad magnitude."""
    grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    h, w = grays[0].shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    calc = lambda a, b: cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)

    flow_data = []
    for t in range(1, len(grays)):
        back = calc(grays[t], grays[t - 1])
        fwd = calc(grays[t - 1], grays[t])
        mx = xs + back[..., 0]
        my = ys + back[..., 1]
        fwd_remap = cv2.remap(fwd, mx, my, cv2.INTER_LINEAR)
        fb_err = np.linalg.norm(back + fwd_remap, axis=-1)
        inside = (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)
        valid = inside & (fb_err < max_fb_px)

        g_float = grays[t].astype(np.float32) / 255.0
        gx = cv2.Sobel(g_float, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g_float, cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.hypot(gx, gy)

        flow_data.append({
            'mx': mx,
            'my': my,
            'fb_err': fb_err,
            'valid': valid,
            'gmag': gmag,
        })
    return flow_data


def flow_guided_fusion(dav2_depth, flow_data, alpha=0.65, sigma_fb=0.5, sigma_edge=0.25):
    """Direction A: fuse warped previous depth with current DAV2 prediction using flow/edge confidence."""
    fused = np.empty_like(dav2_depth, dtype=np.float32)
    fused[0] = dav2_depth[0].astype(np.float32)
    for t, fd in enumerate(flow_data, start=1):
        warped_prev = cv2.remap(fused[t - 1], fd['mx'], fd['my'], cv2.INTER_LINEAR)
        w_fb = np.exp(-(fd['fb_err'] ** 2) / (2.0 * sigma_fb ** 2))
        w_edge = np.exp(-fd['gmag'] / sigma_edge)
        # Also reject large depth jumps across moving occluding boundaries
        rel_jump = np.abs(dav2_depth[t] - warped_prev) / (np.std(dav2_depth[t]) + 1e-6)
        w_jump = np.exp(-np.maximum(rel_jump - 0.5, 0.0) * 2.0)
        weight = (alpha * w_fb * w_edge * w_jump * fd['valid'].astype(np.float32)).astype(np.float32)
        fused[t] = (1.0 - weight) * dav2_depth[t].astype(np.float32) + weight * warped_prev
    return fused


def colorize_inferno(depth_stack, lo, hi):
    """Colorize [T, H, W] float array to [T, H, W, 3] RGB uint8 with fixed clip-wide bounds."""
    norm_u8 = np.clip((depth_stack - lo) / (hi - lo + 1e-9), 0.0, 1.0)
    norm_u8 = (norm_u8 * 255.0).astype(np.uint8)
    out = np.empty((*depth_stack.shape, 3), dtype=np.uint8)
    for t in range(len(depth_stack)):
        bgr = cv2.applyColorMap(norm_u8[t], cv2.COLORMAP_INFERNO)
        out[t] = bgr[..., ::-1]
    return out


def make_disk_kernel(radius):
    r = int(radius)
    if r <= 0:
        return np.ones((1, 1), dtype=np.float32)
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    mask = (x * x + y * y <= r * r).astype(np.float32)
    return mask / np.maximum(mask.sum(), 1.0)


def render_layered_bokeh_frame(rgb_u8, norm_inv_depth, focus_val=0.72, dof_band=0.06, max_radius=9):
    """Depth-aware background defocus blur using layered disk kernels to avoid foreground bleeding.

    norm_inv_depth is in [0, 1] where larger = nearer. Pixels near focus_val stay sharp;
    distant background pixels receive progressively larger disk blur weighted by backgroundness.
    """
    rgb_f = rgb_u8.astype(np.float32)
    defocus = np.clip((focus_val - dof_band - norm_inv_depth) / max(focus_val - dof_band, 1e-4), 0.0, 1.0)
    coc = defocus * float(max_radius)

    # Pre-blur background-weighted RGB at discrete disk radii {0, 3, 6, max_radius} and interpolate smoothly
    radii = [0, 3, 6, max_radius]
    bg_weight = np.clip(0.2 + defocus, 0.2, 1.2).astype(np.float32)
    weighted_rgb = rgb_f * bg_weight[..., None]

    blurred_levels = [rgb_f]
    for r in radii[1:]:
        k = make_disk_kernel(r)
        num = cv2.filter2D(weighted_rgb, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
        den = cv2.filter2D(bg_weight, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)[..., None]
        blurred_levels.append(num / np.maximum(den, 1e-4))

    out = rgb_f.copy()
    for idx in range(len(radii) - 1):
        r0, r1 = float(radii[idx]), float(radii[idx + 1])
        in_seg = (coc >= r0) & (coc <= r1 if idx == len(radii) - 2 else coc < r1)
        if np.any(in_seg):
            alpha = ((coc[in_seg] - r0) / (r1 - r0))[..., None]
            out[in_seg] = (1.0 - alpha) * blurred_levels[idx][in_seg] + alpha * blurred_levels[idx + 1][in_seg]
    return np.clip(out, 0, 255).astype(np.uint8), defocus


def add_banner(img_rgb, text):
    out = img_rgb.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (18, 18, 18), -1)
    cv2.putText(out, text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 1, cv2.LINE_AA)
    return out


def save_mp4(path, frames_rgb, fps):
    try:
        import imageio.v2 as imageio
        with imageio.get_writer(path, fps=fps, codec='libx264', quality=8, macro_block_size=1) as writer:
            for f in frames_rgb:
                writer.append_data(f)
        if path.exists() and path.stat().st_size > 1024:
            return 'libx264'
    except Exception:
        pass
    h, w = frames_rgb[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), float(fps), (w, h))
    if writer.isOpened():
        for f in frames_rgb:
            writer.write(f[..., ::-1])
        writer.release()
        if path.exists() and path.stat().st_size > 1024:
            return 'mp4v'
    raise RuntimeError(f'Failed to write video {path}')


def eval_depth_temporal_and_spatial(norm_depth, flow_data):
    raw_change = np.abs(np.diff(norm_depth, axis=0)).mean()
    warped_diffs = []
    for t, fd in enumerate(flow_data, start=1):
        w_prev = cv2.remap(norm_depth[t - 1].astype(np.float32), fd['mx'], fd['my'], cv2.INTER_LINEAR)
        warped_diffs.append(float(np.abs(norm_depth[t] - w_prev)[fd['valid']].mean()))

    # Spatial gradient sharpness mean across frames (checks against over-smoothing)
    grad_means = []
    for t in range(len(norm_depth)):
        gx = cv2.Sobel(norm_depth[t].astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(norm_depth[t].astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        grad_means.append(float(np.hypot(gx, gy).mean()))

    return {
        'mean_abs_frame_change': float(raw_change),
        'mean_flow_warped_error': float(np.mean(warped_diffs)),
        'p95_flow_warped_error': float(np.percentile(warped_diffs, 95)),
        'mean_spatial_grad': float(np.mean(grad_means)),
    }


def eval_bokeh_flicker(bokeh_frames, flow_data, bg_mask_stack):
    """Flow-warped RGB L1 flicker (in [0, 255] intensity units) on blurred background pixels."""
    errs = []
    for t, fd in enumerate(flow_data, start=1):
        cur = bokeh_frames[t].astype(np.float32)
        prev_w = cv2.remap(bokeh_frames[t - 1].astype(np.float32), fd['mx'], fd['my'], cv2.INTER_LINEAR)
        mask = fd['valid'] & (bg_mask_stack[t] > 0.25)
        if np.any(mask):
            errs.append(float(np.abs(cur - prev_w)[mask].mean()))
    return float(np.mean(errs))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--in-dir', type=Path, default=Path('video'))
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    frames = np.load(args.in_dir / 'frames_rgb.npz')['frames']
    dav2 = np.load(args.in_dir / 'dav2_relative_depth.npz')['depth'].astype(np.float32)
    vda = np.load(args.in_dir / 'vda_relative_depth.npz')['depth'].astype(np.float32)
    fps = float(json.loads((args.in_dir / 'run.json').read_text(encoding='utf-8'))['fps'])

    t0 = time.perf_counter()
    flow_data = compute_flows(frames, max_fb_px=1.0)
    dav2_fused = flow_guided_fusion(dav2, flow_data, alpha=0.65, sigma_fb=0.5, sigma_edge=0.25)
    fusion_ms_per_frame = 1000.0 * (time.perf_counter() - t0) / len(frames)

    # Course rule (§6.2): freeze normalization over the whole clip, and use the unchanged
    # method's normalization for its improvement!
    dav2_lo, dav2_hi = [float(v) for v in np.percentile(dav2, [2, 98])]
    vda_lo, vda_hi = [float(v) for v in np.percentile(vda, [2, 98])]

    norm_depths = {
        'dav2': np.clip((dav2 - dav2_lo) / (dav2_hi - dav2_lo), 0.0, 1.0),
        'dav2_flow_fused': np.clip((dav2_fused - dav2_lo) / (dav2_hi - dav2_lo), 0.0, 1.0),
        'vda': np.clip((vda - vda_lo) / (vda_hi - vda_lo), 0.0, 1.0),
    }

    col_depths = {
        'dav2': colorize_inferno(dav2, dav2_lo, dav2_hi),
        'dav2_flow_fused': colorize_inferno(dav2_fused, dav2_lo, dav2_hi),
        'vda': colorize_inferno(vda, vda_lo, vda_hi),
    }

    # 1. Render 2x2 relative depth comparison video (RGB | DAV2 | DAV2+Flow | VDA)
    depth_quad_frames = []
    for t in range(len(frames)):
        top = np.concatenate([
            add_banner(frames[t], f'RGB (frame {t:02d}/69)'),
            add_banner(col_depths['dav2'][t], 'Frame-wise DAV2-S (relative, fixed norm)'),
        ], axis=1)
        bot = np.concatenate([
            add_banner(col_depths['dav2_flow_fused'][t], 'DAV2-S + Flow Fusion (Dir. A, DAV2 norm)'),
            add_banner(col_depths['vda'][t], 'Video Depth Anything-S (relative, fixed norm)'),
        ], axis=1)
        depth_quad_frames.append(np.concatenate([top, bot], axis=0))
    codec_depth = save_mp4(args.out_dir / 'video_flow_fusion_depth.mp4', depth_quad_frames, fps)

    # 2. Spatiotemporal x-t slice image (row = H // 2 = 180)
    mid_row = frames.shape[1] // 2
    xt_panels = []
    for title, arr in [
        ('RGB x-t (row 180)', frames[:, mid_row, :, :]),
        ('DAV2-S x-t', col_depths['dav2'][:, mid_row, :, :]),
        ('DAV2+Flow x-t', col_depths['dav2_flow_fused'][:, mid_row, :, :]),
        ('VDA-S x-t', col_depths['vda'][:, mid_row, :, :]),
    ]:
        # Upscale time axis x3 for crisp readability
        sl = cv2.resize(arr, (arr.shape[1], arr.shape[0] * 3), interpolation=cv2.INTER_NEAREST)
        xt_panels.append(add_banner(sl, title))
    xt_sheet = np.concatenate([
        np.concatenate(xt_panels[:2], axis=1),
        np.concatenate(xt_panels[2:], axis=1),
    ], axis=0)
    cv2.imwrite(str(args.out_dir / 'xt_slice_4way.png'), xt_sheet[..., ::-1])

    # 3. Mandatory Application A3: Depth-Aware Video Background Bokeh
    bokeh_stacks = {}
    defocus_stacks = {}
    for k, nd in norm_depths.items():
        b_list, d_list = [], []
        for t in range(len(frames)):
            bf, df = render_layered_bokeh_frame(frames[t], nd[t], focus_val=0.72, dof_band=0.06, max_radius=9)
            b_list.append(bf)
            d_list.append(df)
        bokeh_stacks[k] = np.stack(b_list, axis=0)
        defocus_stacks[k] = np.stack(d_list, axis=0)

    bokeh_quad_frames = []
    for t in range(len(frames)):
        top = np.concatenate([
            add_banner(frames[t], f'Original RGB (frame {t:02d}/69)'),
            add_banner(bokeh_stacks['dav2'][t], 'App A3: Bokeh w/ Frame-wise DAV2-S'),
        ], axis=1)
        bot = np.concatenate([
            add_banner(bokeh_stacks['dav2_flow_fused'][t], 'App A3: Bokeh w/ Flow-Fused DAV2-S'),
            add_banner(bokeh_stacks['vda'][t], 'App A3: Bokeh w/ Video Depth Anything-S'),
        ], axis=1)
        bokeh_quad_frames.append(np.concatenate([top, bot], axis=0))
    codec_bokeh = save_mp4(args.out_dir / 'video_bokeh_demo.mp4', bokeh_quad_frames, fps)

    # Keyframe strip for report figure (frames 10, 32, 55: RGB, DAV2 Bokeh, VDA Bokeh, |DAV2-VDA| Bokeh diff x4)
    kf_rows = []
    for t in (10, 32, 55):
        diff_vis = np.clip(np.abs(bokeh_stacks['dav2'][t].astype(np.float32) - bokeh_stacks['vda'][t].astype(np.float32)) * 4.0, 0, 255).astype(np.uint8)
        row_img = np.concatenate([
            add_banner(frames[t], f'Frame {t}: Original RGB'),
            add_banner(bokeh_stacks['dav2'][t], f'Frame {t}: DAV2-S Bokeh'),
            add_banner(bokeh_stacks['dav2_flow_fused'][t], f'Frame {t}: DAV2+Flow Bokeh'),
            add_banner(bokeh_stacks['vda'][t], f'Frame {t}: VDA-S Bokeh'),
            add_banner(diff_vis, f'Frame {t}: |DAV2 - VDA| Bokeh x4'),
        ], axis=1)
        kf_rows.append(row_img)
    cv2.imwrite(str(args.out_dir / 'video_bokeh_keyframes.png'), np.concatenate(kf_rows, axis=0)[..., ::-1])

    # Shared background mask (from VDA defocus > 0.25) for fair RGB bokeh flicker comparison
    shared_bg = defocus_stacks['vda']
    summary = {
        'frames': int(len(frames)),
        'fps': fps,
        'valid_flow_fraction': float(np.mean([fd['valid'].mean() for fd in flow_data])),
        'flow_fusion_cpu_ms_per_frame': fusion_ms_per_frame,
        'normalization_rule': 'dav2_flow_fused reuses exact dav2 clip-wide p2/p98 bounds per course §6.2',
        'dav2_bounds_p2_p98': [dav2_lo, dav2_hi],
        'vda_bounds_p2_p98': [vda_lo, vda_hi],
        'video_codecs': {'depth': codec_depth, 'bokeh': codec_bokeh},
        'depth_diagnostics': {k: eval_depth_temporal_and_spatial(nd, flow_data) for k, nd in norm_depths.items()},
        'bokeh_bg_flow_warped_rgb_l1': {
            'original_rgb_floor': eval_bokeh_flicker(frames, flow_data, shared_bg),
            'dav2_bokeh': eval_bokeh_flicker(bokeh_stacks['dav2'], flow_data, shared_bg),
            'dav2_flow_fused_bokeh': eval_bokeh_flicker(bokeh_stacks['dav2_flow_fused'], flow_data, shared_bg),
            'vda_bokeh': eval_bokeh_flicker(bokeh_stacks['vda'], flow_data, shared_bg),
        },
    }
    (args.out_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
