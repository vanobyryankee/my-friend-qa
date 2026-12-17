#!/usr/bin/env python3
"""Visual QA helper for game UI and full-screen screenshots.

Generates:
  1. <stem>_grid.png  - alignment grid, pixel rulers, viewport centerlines,
                        and bounding boxes + internal symmetry crosshairs + margin metrics.
  2. <stem>_crop_<name>.png - nearest-neighbor zoomed crops for inspecting text clipping,
                        borders, micro-fonts, jagged edges, corners, and icons
                        (use --zones for 100%-coverage overlapping 5 zones + auto red-corner zoom).
  3. <stem>_diff.png  - readable alpha-blended pixel-diff overlay against --diff <before.png>.
  4. JSON summary on stdout with visual sanity telemetry:
     - blank/black check ignoring OS titlebar chrome (`interior_black_pct`, `is_blank_or_black`)
     - glare metrics (`white_glare_pct`, `flat_bright_glare_pct` for washed-out UI tiles)
     - missing-texture magenta % (`magenta_error_pct`), global edge sharpness, corner red alerts
     - per-box symmetry + WCAG contrast estimate + texture/icon richness (`--box`)
     - perceptual SSIM + per-zone change breakdown (`--diff`)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

_MISSING_DEPS: list[str] = []
try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]
    _MISSING_DEPS.append("numpy")

try:
    from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps
except ImportError:
    Image = ImageChops = ImageDraw = ImageEnhance = ImageFilter = ImageFont = ImageOps = None  # type: ignore[assignment]
    _MISSING_DEPS.append("pillow")

try:
    from skimage.metrics import structural_similarity as _sk_ssim
except Exception:
    _sk_ssim = None


def _parse_box(spec: str, idx: int) -> tuple[int, int, int, int, str]:
    label = f"box{idx}"
    coords_part = spec
    if ":" in spec:
        coords_part, label = spec.split(":", 1)
    parts = [int(float(v.strip())) for v in coords_part.split(",")]
    if len(parts) != 4:
        raise ValueError(f"Invalid box '{spec}'; expected x,y,w,h[:label]")
    return parts[0], parts[1], parts[2], parts[3], label.strip() or f"box{idx}"


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    p1: tuple[int, int],
    p2: tuple[int, int],
    color: tuple[int, int, int, int],
    dash: int = 10,
    gap: int = 6,
    width: int = 1,
) -> None:
    x1, y1 = p1
    x2, y2 = p2
    dx = x2 - x1
    dy = y2 - y1
    dist = math.hypot(dx, dy)
    if dist <= 0:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    step = dash + gap
    while pos < dist:
        end = min(dist, pos + dash)
        sx, sy = int(round(x1 + ux * pos)), int(round(y1 + uy * pos))
        ex, ey = int(round(x1 + ux * end)), int(round(y1 + uy * end))
        draw.line([(sx, sy), (ex, ey)], fill=color, width=width)
        pos += step


def _laplacian_var(gray: np.ndarray) -> float:
    """Compute 4-neighbor discrete Laplacian variance on a 2D float32/uint8 array."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    g = gray.astype(np.float32)
    lap = (
        g[:-2, 1:-1]
        + g[2:, 1:-1]
        + g[1:-1, :-2]
        + g[1:-1, 2:]
        - 4.0 * g[1:-1, 1:-1]
    )
    return float(lap.var())


def _box_mean_std_5x5(gray: np.ndarray) -> np.ndarray:
    """Fast 5x5 local standard deviation via Pillow BoxBlur."""
    pil_g = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8), mode="L")
    mean1 = np.asarray(pil_g.filter(ImageFilter.BoxBlur(2)), dtype=np.float32)
    sq = np.clip(gray.astype(np.float32) ** 2 / 255.0, 0, 255)
    mean2 = np.asarray(
        Image.fromarray(sq.astype(np.uint8), mode="L").filter(ImageFilter.BoxBlur(2)),
        dtype=np.float32,
    ) * 255.0
    return np.sqrt(np.maximum(0.0, mean2 - mean1 * mean1))


def _relative_luminance(rgb: np.ndarray) -> np.ndarray:
    norm = rgb.astype(np.float32) / 255.0
    lin = np.where(norm <= 0.03928, norm / 12.92, ((norm + 0.055) / 1.055) ** 2.4)
    return 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]


def _ssim_gray(g1: np.ndarray, g2: np.ndarray) -> float:
    if g1.shape[0] < 7 or g1.shape[1] < 7:
        mse = float(np.mean((g1.astype(np.float32) - g2.astype(np.float32)) ** 2))
        return round(max(0.0, 1.0 - mse / (255.0 * 255.0)), 4)
    if _sk_ssim is not None:
        return round(float(_sk_ssim(g1, g2, data_range=255)), 4)
    # Pure-NumPy global SSIM fallback
    x = g1.astype(np.float64)
    y = g2.astype(np.float64)
    mx, my = x.mean(), y.mean()
    vx, vy = x.var(), y.var()
    cov = np.mean((x - mx) * (y - my))
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    num = (2 * mx * my + c1) * (2 * cov + c2)
    den = (mx * mx + my * my + c1) * (vx + vy + c2)
    return round(float(num / den) if den > 0 else 1.0, 4)


def _detect_corner_red_alerts(rgb: np.ndarray) -> dict[str, int]:
    """Detect saturated red clusters (e.g., PZ bottom-right ERROR badge) in extreme corners."""
    h, w, _ = rgb.shape
    cw = min(96, max(16, w // 5))
    ch = min(54, max(16, h // 5))
    arr = rgb.astype(np.int16)
    # Skip top OS window titlebar if present (bright neutral strip across y=0..28)
    top_y = 0
    if h >= 240:
        bar = arr[:28, :]
        bright_neutral = (
            (bar[:, :, 0] >= 225)
            & (bar[:, :, 1] >= 225)
            & (bar[:, :, 2] >= 225)
            & ((bar.max(axis=2) - bar.min(axis=2)) <= 15)
        )
        if float(bright_neutral.mean()) >= 0.65:
            top_y = 32
    corners = {
        "top_left": arr[top_y:min(h, top_y + ch), :cw],
        "top_right": arr[top_y:min(h, top_y + ch), w - cw:],
        "bottom_left": arr[h - ch:, :cw],
        "bottom_right": arr[h - ch:, w - cw:],
    }
    alerts: dict[str, int] = {}
    for name, patch in corners.items():
        red_cnt = int(
            (
                (patch[:, :, 0] >= 140)
                & ((patch[:, :, 0] - patch[:, :, 1]) >= 70)
                & ((patch[:, :, 0] - patch[:, :, 2]) >= 70)
            ).sum()
        )
        if red_cnt >= 12:
            alerts[name] = red_cnt
    return alerts


def _compute_sanity(img: Image.Image) -> tuple[dict, dict[str, int]]:
    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    h, w, _ = rgb.shape
    total = w * h
    if total == 0:
        return {
            "width": 0,
            "height": 0,
            "is_tall_page": False,
            "theme_polarity": "dark",
            "mean_luma": 0.0,
            "luma_std": 0.0,
            "interior_mean_luma": 0.0,
            "interior_median_luma": 0.0,
            "interior_luma_std": 0.0,
            "is_blank_or_black": True,
            "interior_black_pct": 100.0,
            "white_glare_pct": 0.0,
            "flat_bright_glare_pct": 0.0,
            "magenta_error_pct": 0.0,
            "sharpness_laplacian": 0.0,
            "corner_red_alerts": {},
        }, {}

    luma = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    mean_luma = float(luma.mean())
    std_luma = float(luma.std())

    # Skip top 48px OS window titlebar when checking game canvas blankness & glare
    top_skip = 48 if h >= 240 else 0
    int_rgb = rgb[top_skip:, :]
    int_luma = luma[top_skip:, :]
    int_mean = float(int_luma.mean())
    int_med = float(np.median(int_luma))
    int_std = float(int_luma.std())
    int_black_pct = float((int_luma < 8.0).mean() * 100.0)
    theme_polarity = "dark" if int_med < 85.0 else ("light" if int_med > 170.0 else "mixed")

    is_blank = bool(
        (mean_luma < 3.0 and std_luma < 2.0)
        or int_black_pct >= 95.0
        or int_std < 2.0
    )

    white_mask = (int_rgb[:, :, 0] >= 245) & (int_rgb[:, :, 1] >= 245) & (int_rgb[:, :, 2] >= 245)
    white_glare_pct = float(white_mask.mean() * 100.0)

    # Flat bright UI glare: neutral bright pixels (>= 205) with low 5x5 local variance
    local_std = _box_mean_std_5x5(int_luma)
    max_c = int_rgb.max(axis=2).astype(np.int16)
    min_c = int_rgb.min(axis=2).astype(np.int16)
    neutral = (max_c - min_c) <= 20
    bright205 = (int_rgb[:, :, 0] >= 205) & (int_rgb[:, :, 1] >= 205) & (int_rgb[:, :, 2] >= 205)
    flat_bright_pct = float((bright205 & neutral & (local_std < 18.0)).mean() * 100.0)

    magenta_mask = (rgb[:, :, 0] >= 230) & (rgb[:, :, 1] <= 35) & (rgb[:, :, 2] >= 230)
    magenta_pct = float(magenta_mask.mean() * 100.0)

    sharpness = _laplacian_var(int_luma)
    corner_alerts = _detect_corner_red_alerts(rgb)

    sanity = {
        "width": w,
        "height": h,
        "is_tall_page": bool(h > w * 1.3),
        "theme_polarity": theme_polarity,
        "mean_luma": round(mean_luma, 2),
        "luma_std": round(std_luma, 2),
        "interior_mean_luma": round(int_mean, 2),
        "interior_median_luma": round(int_med, 2),
        "interior_luma_std": round(int_std, 2),
        "interior_black_pct": round(int_black_pct, 2),
        "is_blank_or_black": is_blank,
        "white_glare_pct": round(white_glare_pct, 3),
        "flat_bright_glare_pct": round(flat_bright_pct, 3),
        "magenta_error_pct": round(magenta_pct, 4),
        "sharpness_laplacian": round(sharpness, 1),
        "corner_red_alerts": corner_alerts,
    }
    return sanity, corner_alerts


def _compute_box_visuals(rgb: np.ndarray, bx: int, by: int, bw: int, bh: int) -> dict:
    h, w, _ = rgb.shape
    x1 = max(0, bx)
    y1 = max(0, by)
    x2 = min(w, bx + max(1, bw))
    y2 = min(h, by + max(1, bh))
    if x2 <= x1 or y2 <= y1:
        return {}

    sub = rgb[y1:y2, x1:x2]
    gray = 0.2126 * sub[:, :, 0] + 0.7152 * sub[:, :, 1] + 0.0722 * sub[:, :, 2]
    rel = _relative_luminance(sub)
    bg_rel = float(np.median(rel))
    p005 = float(np.percentile(rel, 0.5))
    p995 = float(np.percentile(rel, 99.5))
    fg_rel = p995 if abs(p995 - bg_rel) >= abs(bg_rel - p005) else p005
    hi, lo = max(bg_rel, fg_rel), min(bg_rel, fg_rel)
    wcag_cr = round((hi + 0.05) / (lo + 0.05), 2)

    sh, sw, _ = sub.shape
    cx1, cy1 = int(sw * 0.2), int(sh * 0.2)
    cx2, cy2 = max(cx1 + 3, int(sw * 0.8)), max(cy1 + 3, int(sh * 0.8))
    center_gray = gray[min(cy1, sh - 1):min(cy2, sh), min(cx1, sw - 1):min(cx2, sw)]
    center_lap = _laplacian_var(center_gray) if center_gray.size >= 9 else 0.0

    local_std = _box_mean_std_5x5(gray)
    neutral = (sub.max(axis=2).astype(np.int16) - sub.min(axis=2).astype(np.int16)) <= 20
    bright205 = (sub[:, :, 0] >= 205) & (sub[:, :, 1] >= 205) & (sub[:, :, 2] >= 205)
    flat_bright_pct = float((bright205 & neutral & (local_std < 18.0)).mean() * 100.0)
    magenta_pct = float(((sub[:, :, 0] >= 230) & (sub[:, :, 1] <= 35) & (sub[:, :, 2] >= 230)).mean() * 100.0)

    return {
        "mean_luma": round(float(gray.mean()), 2),
        "luma_std": round(float(gray.std()), 2),
        "wcag_contrast_est": wcag_cr,
        "wcag_aa_text": bool(wcag_cr >= 4.5),
        "wcag_aa_ui": bool(wcag_cr >= 3.0),
        "texture_laplacian": round(_laplacian_var(gray), 1),
        "center_texture_laplacian": round(center_lap, 1),
        "flat_bright_glare_pct": round(flat_bright_pct, 3),
        "magenta_error_pct": round(magenta_pct, 4),
    }


def _render_grid(
    img: Image.Image,
    out_path: Path | None,
    grid_step: int,
    boxes: list[tuple[int, int, int, int, str]],
) -> list[dict]:
    rgb_arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    w, h = img.size

    draw = None
    overlay = None
    base = None
    font = ImageFont.load_default()
    if out_path is not None:
        base = img.convert("RGBA")
        overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        if grid_step > 0:
            for gx in range(grid_step, w, grid_step):
                major = (gx % (grid_step * 2)) == 0
                col = (255, 255, 255, 58 if major else 28)
                draw.line([(gx, 0), (gx, h)], fill=col, width=1)
                if major:
                    draw.rectangle([gx + 1, 2, gx + 34, 14], fill=(0, 0, 0, 150))
                    draw.text((gx + 3, 2), str(gx), fill=(255, 255, 255, 220), font=font)
            for gy in range(grid_step, h, grid_step):
                major = (gy % (grid_step * 2)) == 0
                col = (255, 255, 255, 58 if major else 28)
                draw.line([(0, gy), (w, gy)], fill=col, width=1)
                if major:
                    draw.rectangle([2, gy + 1, 36, gy + 13], fill=(0, 0, 0, 150))
                    draw.text((4, gy + 1), str(gy), fill=(255, 255, 255, 220), font=font)

        cx_vp = w // 2
        cy_vp = h // 2
        _draw_dashed_line(draw, (cx_vp, 0), (cx_vp, h), (0, 225, 255, 175), dash=12, gap=6, width=1)
        _draw_dashed_line(draw, (0, cy_vp), (w, cy_vp), (0, 225, 255, 175), dash=12, gap=6, width=1)

    palette = [
        (255, 184, 28, 235),
        (88, 255, 128, 235),
        (255, 92, 92, 235),
        (170, 130, 255, 235),
    ]
    box_metrics: list[dict] = []
    for idx, (bx, by, bw, bh, label) in enumerate(boxes):
        col = palette[idx % len(palette)]
        rx2 = bx + bw - 1
        by2 = by + bh - 1
        vis = _compute_box_visuals(rgb_arr, bx, by, bw, bh)

        left_m = bx
        right_m = max(0, w - (bx + bw))
        top_m = by
        bottom_m = max(0, h - (by + bh))
        horiz_asym = abs(left_m - right_m)
        vert_asym = abs(top_m - bottom_m)
        cx_box = round(bx + bw / 2.0, 1)
        cy_box = round(by + bh / 2.0, 1)
        dx_center = round(cx_box - (w / 2.0), 1)
        dy_center = round(cy_box - (h / 2.0), 1)

        if draw is not None:
            draw.rectangle([bx, by, rx2, by2], outline=col, width=2)
            bcx = bx + bw // 2
            bcy = by + bh // 2
            _draw_dashed_line(draw, (bcx, by), (bcx, by2), col, dash=6, gap=4, width=1)
            _draw_dashed_line(draw, (bx, bcy), (rx2, bcy), col, dash=6, gap=4, width=1)
            cr_txt = f" CR={vis['wcag_contrast_est']}" if "wcag_contrast_est" in vis else ""
            tag = f"{label} ({bw}x{bh}) cx={cx_box} asymX={horiz_asym}{cr_txt}"
            tw = min(w - 4, max(120, len(tag) * 6 + 10))
            lx = max(2, min(bx, w - tw - 2))
            ly = (by - 16) if by >= 18 else min(h - 16, by + bh + 2)
            draw.rectangle([lx, ly, lx + tw, ly + 14], fill=(15, 18, 24, 215))
            draw.text((lx + 4, ly + 1), tag, fill=col, font=font)

        entry = {
            "label": label,
            "x": bx,
            "y": by,
            "w": bw,
            "h": bh,
            "min_dim_px": min(bw, bh),
            "x2": bx + bw,
            "y2": by + bh,
            "cx": cx_box,
            "cy": cy_box,
            "left_margin": left_m,
            "right_margin": right_m,
            "top_margin": top_m,
            "bottom_margin": bottom_m,
            "horiz_asymmetry_px": horiz_asym,
            "vert_asymmetry_px": vert_asym,
            "dx_center_px": dx_center,
            "dy_center_px": dy_center,
        }
        entry.update(vis)
        box_metrics.append(entry)

    if out_path is not None and base is not None and overlay is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        combined = Image.alpha_composite(base, overlay).convert("RGB")
        combined.save(out_path)
    return box_metrics


def _render_crops(
    img: Image.Image,
    out_dir: Path,
    stem: str,
    crops: list[tuple[int, int, int, int, str, int | None]],
    default_scale: int,
) -> list[str]:
    w, h = img.size
    out_files: list[str] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for cx, cy, cw, ch, name, override_scale in crops:
        x1 = max(0, cx)
        y1 = max(0, cy)
        x2 = min(w, cx + max(1, cw))
        y2 = min(h, cy + max(1, ch))
        if x2 <= x1 or y2 <= y1:
            continue
        sub = img.crop((x1, y1, x2, y2))
        sc = override_scale if override_scale is not None else default_scale
        if sc > 1:
            sub = sub.resize((sub.width * sc, sub.height * sc), Image.Resampling.NEAREST)
        safe_name = "".join(ch_ if ch_.isalnum() or ch_ in ("-", "_") else "_" for ch_ in name)
        cpath = out_dir / f"{stem}_crop_{safe_name}.png"
        sub.save(cpath)
        out_files.append(str(cpath))
    return out_files


def _default_zones(w: int, h: int) -> list[tuple[int, int, int, int, str]]:
    """Overlapping zones covering 100% of every pixel (adaptive bands for tall mobile/web pages)."""
    if h > w * 1.3:
        max_bands = 10
        overlap_ratio = 0.82
        band_h = min(h, max(450, int(w * 0.85)))
        step = max(200, int(band_h * overlap_ratio))
        if band_h + (max_bands - 1) * step < h:
            band_h = min(h, int(math.ceil(h / (1.0 + (max_bands - 1) * overlap_ratio))) + 2)
            step = max(200, int(band_h * overlap_ratio))
        bands: list[tuple[int, int, int, int, str]] = []
        y = 0
        idx = 1
        while y < h and idx <= max_bands:
            cur_h = min(band_h, h - y)
            bands.append((0, y, w, cur_h, f"band_{idx}"))
            if y + cur_h >= h:
                break
            y += step
            idx += 1
        if bands and (bands[-1][1] + bands[-1][3]) < h:
            bands.append((0, max(0, h - band_h), w, min(band_h, h), f"band_{idx}"))
        return bands

    lw = int(w * 0.54)
    rx = int(w * 0.46)
    th = int(h * 0.54)
    by = int(h * 0.46)
    return [
        (0, 0, lw, th, "top_left"),
        (rx, 0, w - rx, th, "top_right"),
        (0, by, lw, h - by, "bottom_left"),
        (rx, by, w - rx, h - by, "bottom_right"),
        (int(w * 0.20), int(h * 0.16), int(w * 0.60), int(h * 0.68), "center"),
    ]


def _corner_alert_crops(
    w: int,
    h: int,
    corner_alerts: dict[str, int],
) -> list[tuple[int, int, int, int, str, int]]:
    cw = min(140, max(40, w // 4))
    ch = min(90, max(32, h // 4))
    coords = {
        "top_left": (0, 0, cw, ch),
        "top_right": (w - cw, 0, cw, ch),
        "bottom_left": (0, h - ch, cw, ch),
        "bottom_right": (w - cw, h - ch, cw, ch),
    }
    out: list[tuple[int, int, int, int, str, int]] = []
    for name in corner_alerts:
        if name in coords:
            x, y, rw, rh = coords[name]
            out.append((x, y, rw, rh, f"corner_{name}", 3))
    return out


def _render_diff(
    cur_img: Image.Image,
    before_path: Path,
    out_dir: Path | None,
    stem: str,
    threshold: int = 12,
) -> dict:
    if not before_path.is_file():
        return {"ok": False, "before": str(before_path), "error": "Before image not found"}

    cur_rgb = cur_img.convert("RGB")
    w, h = cur_rgb.size
    with Image.open(before_path) as before_img:
        before_size = list(before_img.size)
        before_rgb = before_img.convert("RGB")
        size_mismatch = before_rgb.size != cur_rgb.size
        if size_mismatch:
            before_rgb = before_rgb.resize((w, h), Image.Resampling.BILINEAR)

    cur_arr = np.asarray(cur_rgb, dtype=np.int16)
    bef_arr = np.asarray(before_rgb, dtype=np.int16)
    max_diff_arr = np.abs(cur_arr - bef_arr).max(axis=2)
    changed_mask = max_diff_arr > threshold
    changed_pixels = int(changed_mask.sum())

    ys, xs = np.where(changed_mask)
    bbox = (
        [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
        if xs.size > 0
        else None
    )

    cur_gray = np.asarray(ImageOps.grayscale(cur_rgb), dtype=np.uint8)
    bef_gray = np.asarray(ImageOps.grayscale(before_rgb), dtype=np.uint8)
    global_ssim = _ssim_gray(cur_gray, bef_gray)

    zone_diffs: dict[str, dict] = {}
    for zx, zy, zw, zh, zname in _default_zones(w, h):
        zm = changed_mask[zy:zy + zh, zx:zx + zw]
        z_pct = round(float(zm.mean() * 100.0), 3) if zm.size else 0.0
        z_ssim = _ssim_gray(cur_gray[zy:zy + zh, zx:zx + zw], bef_gray[zy:zy + zh, zx:zx + zw])
        zone_diffs[zname] = {"changed_pct": z_pct, "ssim": z_ssim}

    diff_path_str: str | None = None
    if out_dir is not None:
        # Readable alpha-blended highlight: keeps dimmed original text/edges legible under magenta tint
        dimmed_arr = np.asarray(
            ImageEnhance.Brightness(ImageOps.grayscale(cur_rgb).convert("RGB")).enhance(0.55),
            dtype=np.float32,
        )
        magenta_tint = np.array([255.0, 20.0, 220.0], dtype=np.float32)
        blended = dimmed_arr.copy()
        blended[changed_mask] = 0.55 * dimmed_arr[changed_mask] + 0.45 * magenta_tint
        diff_img = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")
        if bbox is not None:
            draw = ImageDraw.Draw(diff_img)
            bx, by, bw, bh = bbox
            draw.rectangle([bx, by, bx + bw - 1, by + bh - 1], outline=(0, 255, 255), width=2)
        out_dir.mkdir(parents=True, exist_ok=True)
        diff_path = out_dir / f"{stem}_diff.png"
        diff_img.save(diff_path)
        diff_path_str = str(diff_path)

    return {
        "ok": True,
        "before": str(before_path),
        "before_size": before_size,
        "size_mismatch": size_mismatch,
        "diff_image": diff_path_str,
        "threshold": threshold,
        "changed_pixels": changed_pixels,
        "changed_pct": round(changed_pixels * 100.0 / max(1, w * h), 3),
        "bbox": bbox,
        "ssim": global_ssim,
        "zone_diffs": zone_diffs,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Overlay alignment grid and zoomed crops on a screenshot.")
    ap.add_argument("input", nargs="?", help="Path to input PNG/JPG screenshot")
    ap.add_argument("--self-check", action="store_true", help="Verify analyzer dependencies without running on an image")
    ap.add_argument("--out-dir", default=None, help="Directory for outputs (defaults next to input)")
    ap.add_argument("--grid", type=int, default=50, help="Grid line step in pixels (0 to disable grid lines)")
    ap.add_argument("--box", action="append", default=[], help="Bounding box x,y,w,h[:label] for symmetry & WCAG check")
    ap.add_argument("--crop", action="append", default=[], help="Zoom region x,y,w,h[:name]")
    ap.add_argument("--zones", action="store_true", help="Auto-generate full-coverage zoomed crops (5 zones or tall bands + corner alerts)")
    ap.add_argument("--diff", default=None, help="Path to a 'before' screenshot to produce <stem>_diff.png + SSIM")
    ap.add_argument("--scale", type=int, default=2, help="Zoom factor for crops (default: 2)")
    ap.add_argument("--json-only", action="store_true", help="Emit JSON telemetry without writing PNG files (for read-only runs)")
    args = ap.parse_args()

    if _MISSING_DEPS:
        print(json.dumps({
            "ok": False,
            "status": "degraded_missing_deps",
            "missing": _MISSING_DEPS,
            "hint": "Install pillow and numpy into skill .venv or run in vision-only degraded mode.",
        }, ensure_ascii=False, indent=2))
        return 0

    if args.self_check:
        print(json.dumps({
            "ok": True,
            "status": "ready",
            "ssim_backend": "skimage" if _sk_ssim is not None else "numpy",
        }, ensure_ascii=False, indent=2))
        return 0

    if not args.input:
        print(json.dumps({"ok": False, "error": "Input screenshot path required unless --self-check is set"}, ensure_ascii=False))
        return 2

    src = Path(args.input)
    if not src.is_file():
        print(json.dumps({"ok": False, "error": f"Input not found: {src}"}, ensure_ascii=False))
        return 2

    out_dir = None if args.json_only else (Path(args.out_dir) if args.out_dir else src.parent)
    boxes = [_parse_box(b, i + 1) for i, b in enumerate(args.box)]
    crops: list[tuple[int, int, int, int, str, int | None]] = [
        (*_parse_box(c, i + 1), None) for i, c in enumerate(args.crop)
    ]

    diff_info = None
    grid_path_str: str | None = None
    crop_paths: list[str] = []
    zones_planned: list[str] = []

    with Image.open(src) as img:
        sanity, corner_alerts = _compute_sanity(img)
        if args.zones:
            zones_planned = [z[4] for z in _default_zones(img.width, img.height)]
        grid_path = (out_dir / f"{src.stem}_grid.png") if out_dir is not None else None
        box_metrics = _render_grid(img, grid_path, max(0, args.grid), boxes)
        if grid_path is not None:
            grid_path_str = str(grid_path)

        if not args.json_only and out_dir is not None:
            if args.zones:
                zone_crops = [(*z, None) for z in _default_zones(img.width, img.height)]
                alert_crops = _corner_alert_crops(img.width, img.height, corner_alerts)
                crops = zone_crops + alert_crops + crops
            crop_paths = _render_crops(img, out_dir, src.stem, crops, max(1, args.scale))

        if args.diff:
            diff_info = _render_diff(img, Path(args.diff), out_dir, src.stem)

    result = {
        "ok": True,
        "input": str(src),
        "grid_image": grid_path_str,
        "crop_images": crop_paths,
        "zones_planned": zones_planned,
        "sanity": sanity,
        "boxes": box_metrics,
    }
    if diff_info is not None:
        result["diff"] = diff_info
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
