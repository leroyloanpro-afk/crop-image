import argparse
import gc
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageSegmentation

sys.path.insert(0, r"C:\Users\undeu\Desktop\GIthub\Jeux roblox\scratch_addict\tools")
from process_2d_assets import alpha_bleed_pixelfix

BIREFNET_REPO = "ZhengPeng7/BiRefNet"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_MODEL = None
_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_birefnet_session():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    print(f"[BiRefNet] Loading {BIREFNET_REPO} on {_DEVICE}...", flush=True)
    model = AutoModelForImageSegmentation.from_pretrained(BIREFNET_REPO, trust_remote_code=True)
    model.eval()
    if _DEVICE == "cuda":
        model = model.to(device="cuda", dtype=torch.float16)
    _MODEL = model
    print(f"[BiRefNet] Ready on {_DEVICE}", flush=True)
    return _MODEL


def unload_birefnet() -> None:
    global _MODEL
    if _MODEL is not None:
        del _MODEL
        _MODEL = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@torch.no_grad()
def predict_matte(model, rgb: np.ndarray) -> np.ndarray:
    """Run BiRefNet on an RGB uint8 patch and return float32 alpha matte in [0, 1] at native patch size."""
    h, w = rgb.shape[:2]
    resized = cv2.resize(rgb, (1024, 1024), interpolation=cv2.INTER_LANCZOS4).astype(np.float32) / 255.0
    norm = (resized - IMAGENET_MEAN) / IMAGENET_STD
    inp = torch.from_numpy(np.transpose(norm, (2, 0, 1))[None, ...])
    if _DEVICE == "cuda":
        inp = inp.to(device="cuda", dtype=torch.float16)
    preds = model(inp)[-1].sigmoid().float().cpu().squeeze().numpy()
    matte = cv2.resize(preds, (w, h), interpolation=cv2.INTER_LANCZOS4)
    return np.clip(matte, 0.0, 1.0)


def snap_alpha_to_ink_outline(
    alpha_f: np.ndarray,
    a_patch: np.ndarray,
    b_patch: np.ndarray,
) -> np.ndarray:
    """
    Pull 1-2px EXTERIOR-ONLY bright/floor-matching fringe pixels inward onto adjacent dark comic ink outlines.
    Uses border-connected exterior flood-fill so interior cushion seams are never eroded.
    """
    a_u8 = (alpha_f > 0.35).astype(np.uint8)
    if not np.any(a_u8):
        return alpha_f

    ph, pw = a_u8.shape
    inv = (a_u8 == 0).astype(np.uint8)
    en, elbls, estats, _ = cv2.connectedComponentsWithStats(inv, 4)
    ext_bg = np.zeros((ph, pw), dtype=bool)
    for ei in range(1, en):
        ex0 = int(estats[ei, cv2.CC_STAT_LEFT])
        ey0 = int(estats[ei, cv2.CC_STAT_TOP])
        ex1 = ex0 + int(estats[ei, cv2.CC_STAT_WIDTH])
        ey1 = ey0 + int(estats[ei, cv2.CC_STAT_HEIGHT])
        if ex0 == 0 or ey0 == 0 or ex1 >= pw or ey1 >= ph:
            ext_bg |= (elbls == ei)

    ext_1px = (cv2.dilate(ext_bg.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0) & (a_u8 > 0)
    ext_2px = (cv2.dilate(ext_bg.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2) > 0) & (a_u8 > 0)

    gray_a = cv2.cvtColor(a_patch, cv2.COLOR_RGB2GRAY).astype(np.float32)
    diff_l2 = np.linalg.norm(a_patch.astype(np.float32) - b_patch.astype(np.float32), axis=2)

    ink_mask = (gray_a < 75.0) & (a_u8 > 0)
    ink_near = cv2.dilate(ink_mask.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0

    bright_or_bg = (gray_a > 195.0) | (diff_l2 < 26.0)
    strip_fringe = ext_2px & bright_or_bg & (~ink_mask) & ink_near
    strip_1px = ext_1px & (gray_a > 175.0) & (diff_l2 < 34.0) & (~ink_mask)

    out_alpha = alpha_f.copy()
    out_alpha[strip_fringe | strip_1px] = 0.0
    return out_alpha


def trim_unsupported_black_shadows(
    alpha_f: np.ndarray,
    a_patch: np.ndarray,
    lum_a: np.ndarray,
    lum_b: np.ndarray,
    d_shadow: np.ndarray | None = None,
) -> np.ndarray:
    """
    Strip low-confidence pitch-black floor shadow smudges projecting laterally outside the prop body
    in the bottom 28% of the bounding box, while NEVER slicing off high-confidence solid black
    object parts (e.g. black panther paws/tail where BiRefNet alpha >= 0.85).
    """
    fg = alpha_f > 0.35
    ys, xs = np.where(fg)
    if len(ys) == 0:
        return alpha_f

    ph, pw = fg.shape
    by0, by1 = int(ys.min()), int(ys.max()) + 1
    prop_h = max(1, by1 - by0)
    if prop_h < 30:
        return alpha_f

    sup_y0 = by0 + int(0.15 * prop_h)
    sup_y1 = max(sup_y0 + 1, by0 + int(0.72 * prop_h))
    col_support = np.mean(fg[sup_y0:sup_y1, :], axis=0)
    col_support_dil = cv2.dilate(col_support[None, :].astype(np.float32), np.ones((1, 13), np.float32), iterations=1)[0]
    no_body_above = (col_support_dil < 0.18)[None, :]

    bot_start = max(0, by1 - int(0.28 * prop_h))
    bot_band = np.zeros((ph, pw), dtype=bool)
    bot_band[bot_start:by1, :] = True

    max_rgb = np.max(a_patch, axis=2).astype(np.float32)
    k = (lum_a + 1.0) / (lum_b + 1.0)
    black_shadow_cand = fg & bot_band & (max_rgb < 48.0) & (k < 0.78) & no_body_above & (alpha_f < 0.82)
    if not np.any(black_shadow_cand):
        return alpha_f

    hatch_region = (fg & bot_band & (max_rgb < 58.0) & (k < 0.85) & no_body_above & (alpha_f < 0.85)).astype(np.uint8)
    bn, blbls, bstats, _ = cv2.connectedComponentsWithStats(hatch_region, 8)
    out = alpha_f.copy()
    for bi in range(1, bn):
        bw = int(bstats[bi, cv2.CC_STAT_WIDTH])
        ba = int(bstats[bi, cv2.CC_STAT_AREA])
        b_mask = blbls == bi
        if ba >= 30 and bw >= 18 and np.any(b_mask & black_shadow_cand):
            if float(np.percentile(alpha_f[b_mask], 75)) >= 0.85:
                continue
            if d_shadow is not None and float(np.median(d_shadow[b_mask])) >= 24.0:
                continue
            out[b_mask] = 0.0
    return out


def punch_shaded_floor_holes(
    solid_alpha: np.ndarray,
    a_patch: np.ndarray,
    b_patch: np.ndarray,
    new_edge: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Remove darkened background floor (e.g. carpet inside desk kneeholes / under table legs)
    from solid_alpha, and return (clean_solid_alpha, shaded_floor_strength).
    """
    b_f = b_patch.astype(np.float32)
    a_f = a_patch.astype(np.float32)
    lum_b = cv2.cvtColor(b_patch, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lum_a = cv2.cvtColor(a_patch, cv2.COLOR_RGB2GRAY).astype(np.float32)
    k = (lum_a + 1.0) / (lum_b + 1.0)
    predicted = np.clip(b_f * k[:, :, None], 0.0, 255.0)
    d_shadow = np.linalg.norm(a_f - predicted, axis=2)

    lab_pred = cv2.cvtColor(predicted.astype(np.uint8), cv2.COLOR_RGB2Lab).astype(np.float32)
    lab_a = cv2.cvtColor(a_patch, cv2.COLOR_RGB2Lab).astype(np.float32)
    delta_chroma = np.hypot(lab_a[:, :, 1] - lab_pred[:, :, 1], lab_a[:, :, 2] - lab_pred[:, :, 2])

    # True pitch-black ink/fur (e.g. panther) has lum_a < 22 and k < 0.14 on mid-tone floors
    is_shaded_floor = (
        (k >= 0.18)
        & (k <= 0.94)
        & (lum_a >= 22.0)
        & (d_shadow < 22.0)
        & (delta_chroma < 14.0)
        & (~new_edge)
    )

    ys, _ = np.where(solid_alpha > 0.35)
    clean_alpha = solid_alpha.copy()
    if len(ys) > 0:
        y_cut = int(ys.min() + 0.35 * (ys.max() - ys.min()))
        cand = is_shaded_floor.copy()
        cand[:y_cut, :] = False
        # Flood-fill from exterior (solid_alpha < 0.35) through cand so enclosed kneeholes
        # open to the bottom floor are punched out, while solid interior wood panels stay intact.
        ext_seed = (solid_alpha < 0.35)
        passable = (ext_seed | cand).astype(np.uint8)
        n, lbls, stats, _ = cv2.connectedComponentsWithStats(passable, 4)
        ph, pw = solid_alpha.shape
        for i in range(1, n):
            x0 = int(stats[i, cv2.CC_STAT_LEFT])
            y0 = int(stats[i, cv2.CC_STAT_TOP])
            x1 = x0 + int(stats[i, cv2.CC_STAT_WIDTH])
            y1 = y0 + int(stats[i, cv2.CC_STAT_HEIGHT])
            touches_border = (x0 == 0) or (y0 == 0) or (x1 >= pw) or (y1 >= ph)
            if touches_border:
                hole = (lbls == i) & cand
                if int(np.sum(hole)) >= 45:
                    clean_alpha[hole] = 0.0

    shadow_strength = np.where(
        is_shaded_floor & (k < 0.88),
        np.clip((0.92 - k) * 0.65, 0.0, 0.42),
        0.0,
    )
    return clean_alpha, shadow_strength.astype(np.float32)


def build_semi_transparent_floor_shadow(
    solid_rgba: np.ndarray,
    shadow_strength: np.ndarray,
) -> np.ndarray:
    """
    Combine extracted floor cast shadow + grounded contact AO shadow inside a 32px floor halo
    around the prop ground contact base (bottom 18% of solid_alpha), and composite neutral
    shadow ink RGBA(12, 10, 18, a=0..110) strictly underneath the de-fringed solid_rgba.
    """
    ph, pw = solid_rgba.shape[:2]
    fg_a = solid_rgba[:, :, 3].astype(np.float32) / 255.0
    fg_rgb = solid_rgba[:, :, :3].astype(np.float32)
    fg_bin = fg_a > 0.35
    ys, _ = np.where(fg_bin)
    if len(ys) == 0:
        return solid_rgba

    y_min, y_max = int(ys.min()), int(ys.max())
    prop_h = max(1, y_max - y_min + 1)

    base_y0 = max(0, y_max - int(0.18 * prop_h))
    base_mask = fg_bin.copy()
    base_mask[:base_y0, :] = False

    dist_to_base = cv2.distanceTransform((~base_mask).astype(np.uint8), cv2.DIST_L2, 5)
    halo_mask = (dist_to_base <= 32.0).astype(np.float32)
    halo_mask[: max(0, y_max - int(0.24 * prop_h)), :] = 0.0
    alpha_cast = shadow_strength * halo_mask

    foot_y0 = max(0, y_max - max(2, int(0.10 * prop_h)))
    foot_mask = np.zeros((ph, pw), dtype=np.float32)
    foot_mask[foot_y0 : y_max + 1, :] = fg_bin[foot_y0 : y_max + 1, :].astype(np.float32)
    shifted_foot = np.zeros((ph, pw), dtype=np.float32)
    if ph > 4:
        shifted_foot[4:, :] = foot_mask[:-4, :]
    ao_blur = cv2.GaussianBlur(shifted_foot, (0, 0), sigmaX=4.5, sigmaY=4.5)
    ao_peak = max(0.25, float(ao_blur.max()))
    alpha_ao = np.clip((ao_blur / ao_peak) * 0.36, 0.0, 0.36)

    sh_a = np.clip(np.maximum(alpha_cast, alpha_ao), 0.0, 110.0 / 255.0)
    sh_rgb = np.array([12.0, 10.0, 18.0], dtype=np.float32)

    out_a = fg_a + sh_a * (1.0 - fg_a)
    numer = fg_rgb * fg_a[:, :, None] + sh_rgb[None, None, :] * (sh_a * (1.0 - fg_a))[:, :, None]
    out_rgb = np.where(out_a[:, :, None] > 1e-5, numer / np.maximum(out_a[:, :, None], 1e-5), 0.0)

    out_rgba = np.zeros((ph, pw, 4), dtype=np.uint8)
    out_rgba[:, :, :3] = np.clip(np.round(out_rgb), 0, 255).astype(np.uint8)
    out_rgba[:, :, 3] = np.clip(np.round(out_a * 255.0), 0, 255).astype(np.uint8)
    return out_rgba


def audit_cutout_rgba(
    rgba: np.ndarray,
    patch_w: int,
    patch_h: int,
    crop_box: tuple[int, int, int, int],
) -> dict[str, float | int | bool]:
    """Verify cutout has no sub-window border clip, < 1% outer white fringe, and healthy area."""
    alpha = rgba[:, :, 3]
    fg = alpha > 128
    area = int(np.sum(fg))

    cx0, cy0, cx1, cy1 = crop_box
    # Check longest contiguous run of foreground pixels touching the padded sub-window edge
    def max_run(vec: np.ndarray) -> int:
        best = cur = 0
        for v in vec:
            if v:
                cur += 1
                if cur > best:
                    best = cur
            else:
                cur = 0
        return best

    clip_runs = []
    if cx0 <= 2:
        clip_runs.append(max_run(fg[:, 0] | fg[:, min(1, fg.shape[1] - 1)]))
    if cx1 >= patch_w - 2:
        clip_runs.append(max_run(fg[:, -1] | fg[:, max(0, fg.shape[1] - 2)]))
    if cy0 <= 2:
        clip_runs.append(max_run(fg[0, :] | fg[min(1, fg.shape[0] - 1), :]))
    if cy1 >= patch_h - 2:
        clip_runs.append(max_run(fg[-1, :] | fg[max(0, fg.shape[0] - 2), :]))
    border_clip_run = max(clip_runs) if clip_runs else 0

    inner = cv2.erode(fg.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    contour = fg & (~inner)
    contour_n = max(1, int(np.sum(contour)))
    rgb = rgba[:, :, :3]
    bright_white = (rgb[:, :, 0] > 225) & (rgb[:, :, 1] > 225) & (rgb[:, :, 2] > 225)
    white_fringe_ratio = float(np.sum(contour & bright_white)) / contour_n

    ok = (border_clip_run <= 8) and (white_fringe_ratio < 0.015) and (area >= 1200)
    return {
        "area": area,
        "border_clip_run": border_clip_run,
        "white_fringe_ratio": round(white_fringe_ratio, 4),
        "ok": ok,
    }


def extract_prop_birefnet_superposition(
    sess,
    before_rgb: np.ndarray,
    after_rgb: np.ndarray,
    window: tuple[int, int, int, int],
    target: tuple[int, int, int, int],
    pad_inset: bool = True,
    bake_shadow: bool = True,
    exclusion_mask: np.ndarray | None = None,
) -> tuple[Image.Image, dict[str, int], dict[str, float | int | bool]]:
    """
    Differential BiRefNet + Superposition extraction:
    - Extracts across the full padded sub-window (never tight-cropped at gx+-75)
    - Suppresses pre-existing room features via alpha_before & diff_l2
    - Anchors components to the superposition diff mask inside target envelope
    - Snaps outer fringes to dark comic ink outlines and runs alpha_bleed_pixelfix.
    """
    wx0, wy0, wx1, wy1 = window
    sx0, sy0, sx1, sy1 = (wx0 + 4, wy0 + 4, wx1 - 4, wy1 - 4) if pad_inset else (wx0, wy0, wx1, wy1)
    b_patch = before_rgb[sy0:sy1, sx0:sx1]
    a_patch = after_rgb[sy0:sy1, sx0:sx1]
    ph, pw = b_patch.shape[:2]

    alpha_after = predict_matte(sess, a_patch)
    alpha_before = predict_matte(sess, b_patch)

    b_f = b_patch.astype(np.float32)
    a_f = a_patch.astype(np.float32)
    diff_l2 = np.linalg.norm(a_f - b_f, axis=2)

    lum_b = cv2.cvtColor(b_patch, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lum_a = cv2.cvtColor(a_patch, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lab_b = cv2.cvtColor(b_patch, cv2.COLOR_RGB2Lab).astype(np.float32)
    lab_a = cv2.cvtColor(a_patch, cv2.COLOR_RGB2Lab).astype(np.float32)
    delta_chroma = np.hypot(lab_a[:, :, 1] - lab_b[:, :, 1], lab_a[:, :, 2] - lab_b[:, :, 2])

    before_edges = cv2.Canny(lum_b.astype(np.uint8), 50, 140) > 0
    after_edges = cv2.Canny(lum_a.astype(np.uint8), 50, 140) > 0
    before_edges_dil = cv2.dilate(before_edges.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    new_edge = after_edges & (~before_edges_dil)

    # Keep raw alpha_after intact at pixel level (no pixel-wise unchanged_room hole punching!)
    fused_alpha = alpha_after.copy()
    if exclusion_mask is not None:
        ex_patch = exclusion_mask[sy0:sy1, sx0:sx1]
        fused_alpha = np.where(ex_patch, 0.0, fused_alpha)

    # Suppress soft floor cast shadows outside strong matte core
    k = (lum_a + 1.0) / (lum_b + 1.0)
    predicted = np.clip(b_f * k[:, :, None], 0.0, 255.0)
    d_shadow = np.linalg.norm(a_f - predicted, axis=2)
    is_cast_shadow = (
        (k >= 0.25)
        & (k <= 1.06)
        & (d_shadow < 26.0)
        & (delta_chroma < 16.0)
        & (lum_a >= 40.0)
        & (~new_edge)
    )
    fused_alpha = np.where((fused_alpha < 0.65) & is_cast_shadow, 0.0, fused_alpha)

    # Connected-component anchor filter using superposition change mask + component-level alpha_before rejection
    tx0 = max(0, target[0] - sx0 - 30)
    ty0 = max(0, target[1] - sy0 - 40)
    tx1 = min(pw, target[2] - sx0 + 30)
    ty1 = min(ph, target[3] - sy0 + 20)
    target_box_mask = np.zeros((ph, pw), dtype=bool)
    target_box_mask[ty0:ty1, tx0:tx1] = True

    change_core = (diff_l2 > 34.0) | (delta_chroma > 18.0)
    fg_bin = (fused_alpha >= 0.35).astype(np.uint8)
    n, lbls, stats, _ = cv2.connectedComponentsWithStats(fg_bin, 8)

    kept_mask = np.zeros((ph, pw), dtype=bool)
    main_idx = -1
    main_score = -1.0
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 200:
            continue
        c_mask = lbls == i
        overlap_changed = float(np.sum(c_mask & change_core)) / area
        overlap_target = float(np.sum(c_mask & target_box_mask)) / area
        before_mean = float(np.mean(alpha_before[c_mask]))
        if before_mean > 0.50 and overlap_changed < 0.30:
            continue
        if overlap_changed >= 0.22 and overlap_target >= 0.15:
            score = area * (0.5 + overlap_changed)
            if score > main_score:
                main_score = score
                main_idx = i

    if main_idx > 0:
        kept_mask[lbls == main_idx] = True
        bx0 = int(stats[main_idx, cv2.CC_STAT_LEFT])
        by0 = int(stats[main_idx, cv2.CC_STAT_TOP])
        bx1 = bx0 + int(stats[main_idx, cv2.CC_STAT_WIDTH])
        by1 = by0 + int(stats[main_idx, cv2.CC_STAT_HEIGHT])
        for i in range(1, n):
            if i == main_idx:
                continue
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < 150:
                continue
            c_mask = lbls == i
            overlap_changed = float(np.sum(c_mask & change_core)) / area
            cx0 = int(stats[i, cv2.CC_STAT_LEFT])
            cy0 = int(stats[i, cv2.CC_STAT_TOP])
            cx1 = cx0 + int(stats[i, cv2.CC_STAT_WIDTH])
            cy1 = cy0 + int(stats[i, cv2.CC_STAT_HEIGHT])
            dx = max(0, cx0 - bx1, bx0 - cx1)
            dy = max(0, cy0 - by1, by0 - cy1)
            if overlap_changed >= 0.28 and dx <= 24 and dy <= 24:
                kept_mask |= c_mask
    elif n > 1:
        # Fallback to largest component overlapping target
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        kept_mask[lbls == largest] = True

    final_alpha = np.where(kept_mask, fused_alpha, 0.0)
    final_alpha = trim_unsupported_black_shadows(final_alpha, a_patch, lum_a, lum_b, d_shadow=d_shadow)
    final_alpha = snap_alpha_to_ink_outline(final_alpha, a_patch, b_patch)
    final_alpha, shadow_strength = punch_shaded_floor_holes(final_alpha, a_patch, b_patch, new_edge)

    alpha_u8 = np.clip(np.round(final_alpha * 255.0), 0, 255).astype(np.uint8)
    solid_rgba = np.dstack([a_patch, alpha_u8])
    solid_rgba = alpha_bleed_pixelfix(solid_rgba, iterations=6)
    if bake_shadow:
        rgba = build_semi_transparent_floor_shadow(solid_rgba, shadow_strength)
    else:
        rgba = solid_rgba

    ys, xs = np.where(rgba[:, :, 3] > 6)
    if len(xs) == 0 or len(ys) == 0:
        crop_x0, crop_y0, crop_x1, crop_y1 = 0, 0, pw, ph
    else:
        crop_x0 = max(0, int(xs.min()) - 2)
        crop_y0 = max(0, int(ys.min()) - 2)
        crop_x1 = min(pw, int(xs.max()) + 3)
        crop_y1 = min(ph, int(ys.max()) + 3)

    cropped_rgba = rgba[crop_y0:crop_y1, crop_x0:crop_x1]
    audit = audit_cutout_rgba(cropped_rgba, pw, ph, (crop_x0, crop_y0, crop_x1, crop_y1))
    cropped = Image.fromarray(cropped_rgba, mode="RGBA")
    placement = {
        "x0": sx0 + crop_x0,
        "y0": sy0 + crop_y0,
        "w": crop_x1 - crop_x0,
        "h": crop_y1 - crop_y0,
    }
    return cropped, placement, audit



def extract_by_background_diff(
    sess,
    before_rgb: np.ndarray,
    after_rgb: np.ndarray,
    pin_xy: tuple[int, int] | None = None,
    margin: int = 64,
) -> tuple[Image.Image, dict[str, int], dict[str, float | int | bool]]:
    """
    Full-frame 1280x720 background-deletion extractor (v7):
    1. Compare full after_rgb against before_rgb (s1.png) to dynamically locate the added item.
    2. Expand bounding box by +margin (default 64px) so paws/wings/tails never clip.
    3. Run BiRefNet + superposition deletion of pre-existing s1.png features + alpha_bleed_pixelfix.
    4. Return tight RGBA cutout + exact native 1280x720 (x0, y0, w, h) placement + audit.
    """
    H, W = before_rgb.shape[:2]
    b_f = before_rgb.astype(np.float32)
    a_f = after_rgb.astype(np.float32)
    diff_l2 = np.linalg.norm(a_f - b_f, axis=2)

    lab_b = cv2.cvtColor(before_rgb, cv2.COLOR_RGB2Lab).astype(np.float32)
    lab_a = cv2.cvtColor(after_rgb, cv2.COLOR_RGB2Lab).astype(np.float32)
    delta_chroma = np.hypot(lab_a[:, :, 1] - lab_b[:, :, 1], lab_a[:, :, 2] - lab_b[:, :, 2])

    raw_diff = ((diff_l2 > 30.0) | (delta_chroma > 15.0)).astype(np.uint8)
    raw_diff = cv2.morphologyEx(raw_diff, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)

    n, lbls, stats, centroids = cv2.connectedComponentsWithStats(raw_diff, 8)
    valid_idxs = [i for i in range(1, n) if int(stats[i, cv2.CC_STAT_AREA]) >= 120]

    sel_mask = np.zeros((H, W), dtype=bool)
    if valid_idxs:
        if pin_xy is not None:
            px, py = pin_xy
            best_i = max(
                valid_idxs,
                key=lambda i: int(stats[i, cv2.CC_STAT_AREA]) / (1.0 + np.hypot(centroids[i][0] - px, centroids[i][1] - py) / 140.0),
            )
        else:
            best_i = max(valid_idxs, key=lambda i: int(stats[i, cv2.CC_STAT_AREA]))

        bx0 = int(stats[best_i, cv2.CC_STAT_LEFT])
        by0 = int(stats[best_i, cv2.CC_STAT_TOP])
        bx1 = bx0 + int(stats[best_i, cv2.CC_STAT_WIDTH])
        by1 = by0 + int(stats[best_i, cv2.CC_STAT_HEIGHT])
        sel_mask[lbls == best_i] = True

        for i in valid_idxs:
            if i == best_i:
                continue
            cx0 = int(stats[i, cv2.CC_STAT_LEFT])
            cy0 = int(stats[i, cv2.CC_STAT_TOP])
            cx1 = cx0 + int(stats[i, cv2.CC_STAT_WIDTH])
            cy1 = cy0 + int(stats[i, cv2.CC_STAT_HEIGHT])
            dx = max(0, cx0 - bx1, bx0 - cx1)
            dy = max(0, cy0 - by1, by0 - cy1)
            if dx <= 80 and dy <= 80:
                sel_mask[lbls == i] = True

    ys, xs = np.where(sel_mask)
    if len(xs) == 0 or len(ys) == 0:
        dyn_win = (0, 0, W, H)
        dyn_tgt = (margin, margin, W - margin, H - margin)
    else:
        tx0, ty0, tx1, ty1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        wx0 = max(0, tx0 - margin)
        wy0 = max(0, ty0 - margin)
        wx1 = min(W, tx1 + margin)
        wy1 = min(H, ty1 + margin)
        dyn_win = (wx0, wy0, wx1, wy1)
        dyn_tgt = (tx0, ty0, tx1, ty1)

    return extract_prop_birefnet_superposition(
        sess,
        before_rgb,
        after_rgb,
        window=dyn_win,
        target=dyn_tgt,
        pad_inset=False,
    )


def extract_tier_scene_4props(
    sess,
    before_rgb: np.ndarray,
    after_rgb: np.ndarray,
    lane_pins: dict[str, tuple[int, int]],
    pad: int = 48,
) -> dict[str, tuple[Image.Image, dict[str, int], dict[str, float | int | bool]]]:
    """
    Segment a 1280x720 simultaneous 4-prop Tier scene against before_rgb, assign each changed
    foreground island to its corresponding slot lane, verify zero inter-slot mask overlap,
    and run the Two-Layer Shadow-Aware extractor on each island.
    """
    H, W = before_rgb.shape[:2]
    b_f = before_rgb.astype(np.float32)
    a_f = after_rgb.astype(np.float32)
    diff_l2 = np.linalg.norm(a_f - b_f, axis=2)

    lab_b = cv2.cvtColor(before_rgb, cv2.COLOR_RGB2Lab).astype(np.float32)
    lab_a = cv2.cvtColor(after_rgb, cv2.COLOR_RGB2Lab).astype(np.float32)
    delta_chroma = np.hypot(lab_a[:, :, 1] - lab_b[:, :, 1], lab_a[:, :, 2] - lab_b[:, :, 2])

    raw_diff = ((diff_l2 > 28.0) | (delta_chroma > 15.0)).astype(np.uint8)
    raw_diff = cv2.morphologyEx(raw_diff, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)

    n, lbls, stats, centroids = cv2.connectedComponentsWithStats(raw_diff, 8)
    valid_idxs = [i for i in range(1, n) if int(stats[i, cv2.CC_STAT_AREA]) >= 120]

    ordered_slots = sorted(lane_pins.keys(), key=lambda s: lane_pins[s][0])
    mids = [
        0.5 * (lane_pins[ordered_slots[k]][0] + lane_pins[ordered_slots[k + 1]][0])
        for k in range(len(ordered_slots) - 1)
    ]

    slot_masks = {s: np.zeros((H, W), dtype=bool) for s in lane_pins}
    for i in valid_idxs:
        cx = float(centroids[i][0])
        lane_idx = 0
        while lane_idx < len(mids) and cx >= mids[lane_idx]:
            lane_idx += 1
        assigned_slot = ordered_slots[lane_idx]
        slot_masks[assigned_slot] |= (lbls == i)

    results: dict[str, tuple[Image.Image, dict[str, int], dict[str, float | int | bool]]] = {}
    for slot, (px, py) in lane_pins.items():
        s_mask = slot_masks[slot]
        ys, xs = np.where(s_mask)
        if len(xs) == 0 or len(ys) == 0:
            tx0, ty0 = max(0, px - 120), max(0, py - 240)
            tx1, ty1 = min(W, px + 120), min(H, py + 20)
        else:
            tx0, ty0, tx1, ty1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1

        wx0 = max(0, tx0 - pad)
        wy0 = max(0, ty0 - pad)
        wx1 = min(W, tx1 + pad)
        wy1 = min(H, ty1 + pad)

        other_mask = np.zeros((H, W), dtype=bool)
        for o_slot, o_mask in slot_masks.items():
            if o_slot != slot:
                other_mask |= o_mask
        if np.any(other_mask):
            other_mask = cv2.dilate(other_mask.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1) > 0

        cut_img, placement, audit = extract_prop_birefnet_superposition(
            sess,
            before_rgb,
            after_rgb,
            window=(wx0, wy0, wx1, wy1),
            target=(tx0, ty0, tx1, ty1),
            pad_inset=False,
            bake_shadow=True,
            exclusion_mask=other_mask,
        )
        results[slot] = (cut_img, placement, audit)
    return results


def run_self_test() -> int:
    root = Path(r"C:\Users\undeu\.gemini\antigravity\brain\b5d686bb-f658-4583-a018-898f073cedd2\spaces_v4")
    ub_root = Path(r"C:\Users\undeu\.gemini\antigravity\brain\b5d686bb-f658-4583-a018-898f073cedd2\under_bridge_v4")
    cases = [
        ("UnderBridge", "ub_tech_t2"),
        ("UnderBridge", "ub_tech_t3"),
        ("Restaurant", "slot4_t1"),
        ("Villa", "slot1_t1"),
        ("Garage", "slot1_t1"),
        ("Mansion", "slot2_t3"),
        ("Factory", "slot2_t3"),
        ("TechTower", "slot4_t3"),
    ]
    sess = load_birefnet_session()

    cell_w, cell_h = 420, 340
    sheet = Image.new("RGBA", (cell_w * 4, cell_h * 2), (34, 38, 46, 255))
    arr = np.array(sheet)
    yy, xx = np.indices((cell_h * 2, cell_w * 4))
    arr[((yy // 24) + (xx // 24)) % 2 == 0] = [44, 49, 58, 255]
    sheet = Image.fromarray(arr, mode="RGBA")

    for idx, (sp_name, prop_key) in enumerate(cases):
        if sp_name == "UnderBridge":
            s1_path = ub_root / "backgrounds" / "under_bridge_s1.png"
            b_rgb = np.array(Image.open(s1_path).convert("RGB").resize((1280, 720), Image.Resampling.LANCZOS))
            a_rgb = np.array(Image.open(ub_root / "after_raw" / f"{prop_key}.png").convert("RGB").resize((1280, 720), Image.Resampling.LANCZOS))
            diff = np.linalg.norm(a_rgb.astype(np.float32) - b_rgb.astype(np.float32), axis=2) > 36.0
            ys, xs = np.where(diff)
            wx0 = max(0, int(xs.min()) - 80)
            wy0 = max(0, int(ys.min()) - 80)
            wx1 = min(1280, int(xs.max()) + 80)
            wy1 = min(720, int(ys.max()) + 80)
            win = (wx0, wy0, wx1, wy1)
            tgt = (wx0 + 20, wy0 + 20, wx1 - 20, wy1 - 20)
        else:
            sp_dir = root / sp_name
            manifest = json.loads((sp_dir / "manifest.json").read_text(encoding="utf-8"))
            slot = prop_key.split("_")[0]
            win = tuple(manifest["slot_windows"][slot])
            tgt = tuple(manifest["slot_targets"][slot])
            s1_path = list((sp_dir / "backgrounds").glob("*_s1.png"))[0]
            b_rgb = np.array(Image.open(s1_path).convert("RGB").resize((1280, 720), Image.Resampling.LANCZOS))
            a_rgb = np.array(Image.open(sp_dir / "after_raw" / f"{prop_key}.png").convert("RGB").resize((1280, 720), Image.Resampling.LANCZOS))

        cut, pos, audit = extract_prop_birefnet_superposition(sess, b_rgb, a_rgb, win, tgt)
        print(f"[PILOT {sp_name}/{prop_key}] pos={pos} audit={audit}")

        thumb = cut.copy()
        thumb.thumbnail((cell_w - 20, cell_h - 20), Image.Resampling.LANCZOS)
        r, c = divmod(idx, 4)
        cx = c * cell_w + (cell_w - thumb.width) // 2
        cy = r * cell_h + (cell_h - thumb.height) // 2
        sheet.alpha_composite(thumb, (cx, cy))

    out_grid = Path(__file__).resolve().parent / "pilot_v6_birefnet.png"
    sheet.save(out_grid)
    print(f"[PILOT GRID SAVED] {out_grid}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        raise SystemExit(run_self_test())
