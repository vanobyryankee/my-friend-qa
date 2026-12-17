#!/usr/bin/env python3
"""Motion, flicker, freeze, frame-health & audio QA analyzer for videos and frame folders.

Produces:
  1. <stem>_filmstrip.png - compact annotated contact sheet highlighting anchor frames
                           plus peak events (SPIKE, FLICKER, FREEZE, BLACK, MAGENTA).
  2. JSON summary on stdout with objective motion & audio telemetry:
     - meta (duration, source_fps, sampled_fps, frames_analyzed, dimensions)
     - smoothness (mad_median_active, frozen_pairs_pct, max_freeze_ms, mid_motion_freeze_ms, effective_unique_fps, jump_spikes)
     - flicker (flicker_events: luma_flash | pixel_flicker)
     - frame_health (black_frames_count, magenta_frames_count)
     - roi (optional --box motion & flicker metrics)
     - audio (has_audio_stream, mean_volume_db, max_volume_db, is_silent, clipping_detected)
     - alerts (empty [] on a smooth clean clip)
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

_MISSING_DEPS: list[str] = []
try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]
    _MISSING_DEPS.append("numpy")

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    Image = ImageDraw = ImageFont = None  # type: ignore[assignment]
    _MISSING_DEPS.append("pillow")

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
MAX_FRAMES = 120


def _find_binaries() -> tuple[str | None, str | None]:
    return shutil.which("ffmpeg"), shutil.which("ffprobe")


def _parse_box(spec: str) -> tuple[int, int, int, int, str]:
    label = "roi"
    coords = spec
    if ":" in spec:
        coords, label = spec.split(":", 1)
    parts = [int(float(v.strip())) for v in coords.split(",")]
    if len(parts) != 4 or parts[2] <= 0 or parts[3] <= 0:
        raise ValueError(f"Invalid --box '{spec}'; expected x,y,w,h[:label] with w>0,h>0")
    return parts[0], parts[1], parts[2], parts[3], label.strip() or "roi"


def _probe_video(ffprobe_bin: str, src: Path) -> dict:
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(src),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return {}
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {}
    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    vstream = next((s for s in streams if s.get("codec_type") == "video"), {})
    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    duration = 0.0
    for cand in (vstream.get("duration"), fmt.get("duration")):
        try:
            if cand is not None:
                duration = max(duration, float(cand))
        except (TypeError, ValueError):
            pass
    source_fps = 0.0
    rfr = str(vstream.get("r_frame_rate") or vstream.get("avg_frame_rate") or "")
    if "/" in rfr:
        try:
            num, den = rfr.split("/", 1)
            if float(den) > 0:
                source_fps = round(float(num) / float(den), 3)
        except ValueError:
            pass
    return {
        "duration_sec": round(duration, 3),
        "source_fps": source_fps,
        "has_audio_stream": astream is not None,
    }


def _analyze_audio(ffmpeg_bin: str, src: Path, has_audio_stream: bool) -> dict:
    if not has_audio_stream:
        return {
            "has_audio_stream": False,
            "mean_volume_db": None,
            "max_volume_db": None,
            "is_silent": True,
            "clipping_detected": False,
        }
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-i",
        str(src),
        "-af",
        "volumedetect",
        "-vn",
        "-sn",
        "-dn",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    stderr = proc.stderr or ""
    mean_m = re.search(r"mean_volume:\s*(-?[0-9.]+)\s*dB", stderr)
    max_m = re.search(r"max_volume:\s*(-?[0-9.]+)\s*dB", stderr)
    mean_db = float(mean_m.group(1)) if mean_m else None
    max_db = float(max_m.group(1)) if max_m else None
    is_silent = max_db is None or max_db <= -55.0
    clipping = max_db is not None and max_db >= -0.3
    return {
        "has_audio_stream": True,
        "mean_volume_db": mean_db,
        "max_volume_db": max_db,
        "is_silent": is_silent,
        "clipping_detected": clipping,
    }


def _extract_frames(ffmpeg_bin: str, src: Path, sample_fps: float, duration_sec: float, tmp_dir: Path) -> tuple[list[Path], float]:
    eff_fps = min(max(1.0, sample_fps), 15.0)
    if duration_sec > 0 and duration_sec * eff_fps > MAX_FRAMES:
        eff_fps = max(0.5, (MAX_FRAMES - 1) / duration_sec)
    pattern = str(tmp_dir / "f_%05d.png")
    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-i",
        str(src),
        "-vf",
        f"fps={eff_fps:.4f}",
        "-frames:v",
        str(MAX_FRAMES),
        pattern,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg frame extraction failed: {proc.stderr.strip()}")
    paths = sorted(tmp_dir.glob("f_*.png"))
    return paths, round(eff_fps, 3)


def _load_frame_dir(src_dir: Path) -> list[Path]:
    files = sorted(
        (p for p in src_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
        key=lambda p: p.name.lower(),
    )
    if len(files) > MAX_FRAMES:
        step = len(files) / MAX_FRAMES
        files = [files[int(i * step)] for i in range(MAX_FRAMES)]
    return files


def _analyze_sequence(
    frame_paths: list[Path],
    sampled_fps: float,
    roi_box: tuple[int, int, int, int, str] | None,
) -> tuple[dict, list[tuple[int, str]]]:
    n = len(frame_paths)
    dt_ms = 1000.0 / max(0.1, sampled_fps)
    grays: list[np.ndarray] = []
    roi_grays: list[np.ndarray] = []
    luma_means: list[float] = []
    black_times: list[float] = []
    magenta_times: list[float] = []
    black_indices: list[int] = []
    magenta_indices: list[int] = []
    width = height = 0

    for idx, fpath in enumerate(frame_paths):
        with Image.open(fpath) as im:
            rgb_im = im.convert("RGB")
            if idx == 0:
                width, height = rgb_im.size
            arr = np.asarray(rgb_im, dtype=np.float32)
            # Downscale large captures internally for fast consistent MAD/flicker analysis
            small_gray = np.asarray(rgb_im.convert("L").resize((min(640, width), min(360, height)), Image.Resampling.BILINEAR), dtype=np.float32)
            grays.append(small_gray)
            luma_means.append(float(small_gray.mean()))

            top_trim = min(40, max(0, arr.shape[0] // 12))
            interior = arr[top_trim:, :, :] if arr.shape[0] > top_trim + 10 else arr
            int_luma = 0.2126 * interior[:, :, 0] + 0.7152 * interior[:, :, 1] + 0.0722 * interior[:, :, 2]
            black_pct = float((int_luma < 8.0).mean() * 100.0)
            if black_pct >= 98.0 and float(int_luma.mean()) < 4.0:
                black_times.append(round(idx / sampled_fps, 3))
                black_indices.append(idx)

            magenta_mask = (arr[:, :, 0] > 195) & (arr[:, :, 1] < 60) & (arr[:, :, 2] > 195)
            if float(magenta_mask.mean() * 100.0) > 0.05:
                magenta_times.append(round(idx / sampled_fps, 3))
                magenta_indices.append(idx)

            if roi_box is not None:
                rx, ry, rw, rh, _ = roi_box
                x1 = max(0, min(width - 1, rx))
                y1 = max(0, min(height - 1, ry))
                x2 = max(x1 + 1, min(width, rx + rw))
                y2 = max(y1 + 1, min(height, ry + rh))
                rgray = np.asarray(rgb_im.crop((x1, y1, x2, y2)).convert("L"), dtype=np.float32)
                roi_grays.append(rgray)

    mads = [float(np.mean(np.abs(grays[i] - grays[i - 1]))) for i in range(1, n)]
    freeze_eps = 0.35
    active_mads = [m for m in mads if m >= freeze_eps]
    median_active_mad = round(float(np.median(active_mads)), 3) if active_mads else 0.0
    frozen_pairs_pct = round(100.0 * sum(1 for m in mads if m < freeze_eps) / max(1, len(mads)), 2)

    # Longest frozen streak overall and strictly between active movement periods (mid-motion freeze)
    max_freeze_steps = 0
    max_freeze_end = -1
    cur_steps = 0
    for i, m in enumerate(mads):
        if m < freeze_eps:
            cur_steps += 1
            if cur_steps > max_freeze_steps:
                max_freeze_steps = cur_steps
                max_freeze_end = i + 1
        else:
            cur_steps = 0
    max_freeze_ms = round(max_freeze_steps * dt_ms, 1)
    max_freeze_at_sec = round((max_freeze_end - max_freeze_steps / 2.0) / sampled_fps, 3) if max_freeze_steps > 0 else None

    active_indices = [i for i, m in enumerate(mads) if m >= freeze_eps]
    mid_freeze_steps = 0
    mid_freeze_mid_idx: int | None = None
    if len(active_indices) >= 2:
        first_act, last_act = active_indices[0], active_indices[-1]
        cur = 0
        for i in range(first_act + 1, last_act):
            if mads[i] < freeze_eps:
                cur += 1
                if cur > mid_freeze_steps:
                    mid_freeze_steps = cur
                    mid_freeze_mid_idx = max(1, (i + 1) - cur // 2)
            else:
                cur = 0
    mid_motion_freeze_ms = round(mid_freeze_steps * dt_ms, 1)

    effective_unique_fps = 0.0
    if len(mads) > 0:
        effective_unique_fps = round(len(active_mads) * sampled_fps / len(mads), 2)

    # Flicker events (A -> B -> A or 2-frame A -> B -> B -> A rebound over short window)
    flicker_events: list[dict] = []
    flicker_indices: set[int] = set()
    i = 1
    while i < n - 1:
        dl_in = abs(luma_means[i] - luma_means[i - 1])
        pix_in = mads[i - 1]
        matched_span = 0
        matched_type = ""
        matched_delta = 0.0
        for span in (1, 2):
            ret_idx = i + span
            if ret_idx >= n:
                break
            dl_ret = abs(luma_means[ret_idx] - luma_means[i - 1])
            if dl_in >= 18.0 and dl_ret <= 8.0:
                matched_span = span
                matched_type = "luma_flash"
                matched_delta = dl_in
                break
            pix_ret = float(np.mean(np.abs(grays[ret_idx] - grays[i - 1])))
            if pix_in >= 12.0 and pix_ret <= 4.0:
                matched_span = span
                matched_type = "pixel_flicker"
                matched_delta = pix_in
                break
        if matched_span:
            flicker_events.append({"time_sec": round(i / sampled_fps, 3), "type": matched_type, "delta": round(matched_delta, 2)})
            for fi in range(i, i + matched_span + 1):
                flicker_indices.add(fi)
            i += matched_span + 1
            continue
        i += 1

    # Jump spikes (sudden step jump not immediately reverting in flicker window)
    jump_spikes: list[dict] = []
    spike_indices: set[int] = set()
    spike_floor = max(10.0, median_active_mad * 4.0)
    for i, m in enumerate(mads):
        frame_idx = i + 1
        if frame_idx in flicker_indices or (frame_idx - 1) in flicker_indices:
            continue
        prev_m = mads[i - 1] if i > 0 else mads[min(1, len(mads) - 1)]
        next_m = mads[i + 1] if i + 1 < len(mads) else prev_m
        local_ref = max(prev_m, next_m, 0.5)
        if m > spike_floor and m > 3.2 * local_ref:
            jump_spikes.append({
                "time_sec": round(frame_idx / sampled_fps, 3),
                "mad": round(m, 2),
                "ratio": round(m / local_ref, 2),
            })
            spike_indices.add(frame_idx)

    roi_summary = None
    if roi_box is not None and len(roi_grays) == n:
        rmads = [float(np.mean(np.abs(roi_grays[i] - roi_grays[i - 1]))) for i in range(1, n)]
        rfrozen = round(100.0 * sum(1 for m in rmads if m < freeze_eps) / max(1, len(rmads)), 2)
        rflickers = []
        for i in range(1, n - 1):
            rin = rmads[i - 1]
            rret = float(np.mean(np.abs(roi_grays[i + 1] - roi_grays[i - 1])))
            if rin >= 12.0 and rret <= 4.0:
                rflickers.append(round(i / sampled_fps, 3))
        roi_summary = {
            "label": roi_box[4],
            "box": list(roi_box[:4]),
            "mad_max": round(max(rmads), 2) if rmads else 0.0,
            "frozen_pairs_pct": rfrozen,
            "flicker_times": rflickers[:8],
        }

    alerts: list[str] = []
    if mid_motion_freeze_ms >= 350.0:
        alerts.append("mid_motion_freeze")
    if flicker_events:
        alerts.append("flicker_detected")
    if jump_spikes:
        alerts.append("jump_spike_detected")
    if black_indices:
        alerts.append("black_frame_detected")
    if magenta_indices:
        alerts.append("magenta_frame_detected")

    key_events: list[tuple[int, str]] = []
    for idx in sorted(flicker_indices)[:2]:
        key_events.append((idx, "FLICKER"))
    for idx in sorted(spike_indices)[:2]:
        key_events.append((idx, "SPIKE"))
    if mid_freeze_mid_idx is not None and mid_motion_freeze_ms >= 350.0:
        key_events.append((mid_freeze_mid_idx, "FREEZE"))
    for idx in black_indices[:1]:
        key_events.append((idx, "BLACK"))
    for idx in magenta_indices[:1]:
        key_events.append((idx, "MAGENTA"))

    summary = {
        "width": width,
        "height": height,
        "smoothness": {
            "mad_median_active": median_active_mad,
            "mad_max": round(max(mads), 2) if mads else 0.0,
            "frozen_pairs_pct": frozen_pairs_pct,
            "max_freeze_ms": max_freeze_ms,
            "max_freeze_at_sec": max_freeze_at_sec,
            "mid_motion_freeze_ms": mid_motion_freeze_ms,
            "effective_unique_fps": effective_unique_fps,
            "jump_spikes": sorted(jump_spikes, key=lambda x: x["mad"], reverse=True)[:8],
        },
        "flicker": {
            "count": len(flicker_events),
            "flicker_events": flicker_events[:8],
        },
        "frame_health": {
            "black_frames_count": len(black_indices),
            "black_frame_times": black_times[:8],
            "magenta_frames_count": len(magenta_indices),
            "magenta_frame_times": magenta_times[:8],
        },
        "roi": roi_summary,
        "alerts": alerts,
    }
    return summary, key_events


def _render_filmstrip(
    frame_paths: list[Path],
    sampled_fps: float,
    key_events: list[tuple[int, str]],
    out_dir: Path,
    stem: str,
    target_count: int,
) -> Path | None:
    n = len(frame_paths)
    if n == 0:
        return None
    k = min(n, max(4, min(12, target_count)))

    chosen: dict[int, str] = {}
    chosen[0] = "START"
    chosen[n - 1] = "END"
    for idx, tag in key_events:
        if len(chosen) >= k:
            break
        if idx not in chosen:
            chosen[idx] = tag
    if len(chosen) < k:
        anchors = [int(round(i * (n - 1) / max(1, k - 1))) for i in range(k)]
        for a in anchors:
            if len(chosen) >= k:
                break
            if a not in chosen:
                chosen[a] = ""

    ordered = sorted(chosen.items(), key=lambda x: x[0])[:k]
    with Image.open(frame_paths[0]) as first_im:
        fw, fh = first_im.size
    tile_w = min(320, max(180, fw))
    tile_h = max(100, int(round(tile_w * fh / max(1, fw))))
    cols = 4 if len(ordered) >= 4 else len(ordered)
    rows = (len(ordered) + cols - 1) // cols
    pad = 10
    header_h = 22
    sheet_w = cols * tile_w + (cols + 1) * pad
    sheet_h = rows * (tile_h + header_h) + (rows + 1) * pad

    sheet = Image.new("RGB", (sheet_w, sheet_h), (20, 23, 28))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    for pos, (fidx, tag) in enumerate(ordered):
        r, c = divmod(pos, cols)
        ox = pad + c * (tile_w + pad)
        oy = pad + r * (tile_h + header_h + pad)
        label = f"t={fidx / sampled_fps:.2f}s" + (f" [{tag}]" if tag else "")
        border_col = (235, 75, 90) if tag in ("FLICKER", "SPIKE", "FREEZE", "BLACK", "MAGENTA") else (70, 78, 92)
        draw.text((ox + 2, oy + 2), label, fill=(245, 195, 95) if tag else (210, 215, 224), font=font)
        with Image.open(frame_paths[fidx]) as im:
            thumb = im.convert("RGB").resize((tile_w, tile_h), Image.Resampling.BILINEAR)
            sheet.paste(thumb, (ox, oy + header_h))
        draw.rectangle([ox - 1, oy + header_h - 1, ox + tile_w, oy + header_h + tile_h], outline=border_col, width=2)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{stem}_filmstrip.png"
    sheet.save(out_path)
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze motion smoothness, freezes, flicker, frame health, and audio.")
    ap.add_argument("input", nargs="?", help="Path to video file (.mp4/.webm/.mov/.gif) or frame directory")
    ap.add_argument("--self-check", action="store_true", help="Check pillow/numpy and ffmpeg availability without an input")
    ap.add_argument("--frames-dir", action="store_true", help="Treat input as a directory of sequential image frames (no ffmpeg required)")
    ap.add_argument("--out-dir", default=None, help="Directory for <stem>_filmstrip.png (defaults next to input)")
    ap.add_argument("--sample-fps", type=float, default=10.0, help="Sampling rate for video extraction (default: 10, max: 15)")
    ap.add_argument("--filmstrip-frames", type=int, default=8, help="Number of frames in <stem>_filmstrip.png (4..12)")
    ap.add_argument("--box", default=None, help="Optional ROI box x,y,w,h[:label] for localized motion/flicker")
    ap.add_argument("--json-only", action="store_true", help="Emit JSON telemetry without writing PNG files")
    args = ap.parse_args()

    ffmpeg_bin, ffprobe_bin = _find_binaries()

    if _MISSING_DEPS:
        print(json.dumps({
            "ok": False,
            "status": "degraded_missing_deps",
            "missing": _MISSING_DEPS,
            "has_ffmpeg": ffmpeg_bin is not None,
            "hint": "Install pillow and numpy into skill .venv or run in vision-only degraded mode.",
        }, ensure_ascii=False, indent=2))
        return 0

    if args.self_check:
        status = "ready" if (ffmpeg_bin and ffprobe_bin) else "degraded_missing_ffmpeg"
        print(json.dumps({
            "ok": status == "ready",
            "status": status,
            "has_ffmpeg": ffmpeg_bin is not None,
            "has_ffprobe": ffprobe_bin is not None,
            "missing": [] if status == "ready" else [b for b, v in (("ffmpeg", ffmpeg_bin), ("ffprobe", ffprobe_bin)) if not v],
        }, ensure_ascii=False, indent=2))
        return 0

    if not args.input:
        print(json.dumps({"ok": False, "error": "Input video or frames directory required unless --self-check is set"}, ensure_ascii=False))
        return 2

    src = Path(args.input)
    if not src.exists():
        print(json.dumps({"ok": False, "error": f"Input not found: {src}"}, ensure_ascii=False))
        return 2

    roi_box = _parse_box(args.box) if args.box else None
    is_dir = args.frames_dir or src.is_dir()
    out_dir = None if args.json_only else (Path(args.out_dir) if args.out_dir else (src if is_dir else src.parent))

    if is_dir:
        frame_paths = _load_frame_dir(src)
        if len(frame_paths) < 2:
            print(json.dumps({"ok": False, "error": "Need at least 2 frame images in frames directory"}, ensure_ascii=False))
            return 2
        eff_fps = min(max(1.0, args.sample_fps), 30.0)
        summary, key_events = _analyze_sequence(frame_paths, eff_fps, roi_box)
        filmstrip = None
        if out_dir is not None:
            filmstrip = _render_filmstrip(frame_paths, eff_fps, key_events, out_dir, src.name, args.filmstrip_frames)
        result = {
            "ok": True,
            "input": str(src),
            "mode": "frames_dir",
            "filmstrip_image": str(filmstrip) if filmstrip else None,
            "meta": {
                "duration_sec": round((len(frame_paths) - 1) / eff_fps, 3),
                "source_fps": eff_fps,
                "sampled_fps": eff_fps,
                "frames_analyzed": len(frame_paths),
                "width": summary.pop("width"),
                "height": summary.pop("height"),
            },
            **summary,
            "audio": None,
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if not ffmpeg_bin or not ffprobe_bin:
        print(json.dumps({
            "ok": False,
            "status": "degraded_missing_ffmpeg",
            "has_ffmpeg": ffmpeg_bin is not None,
            "has_ffprobe": ffprobe_bin is not None,
            "missing": [b for b, v in (("ffmpeg", ffmpeg_bin), ("ffprobe", ffprobe_bin)) if not v],
            "hint": "Install ffmpeg/ffprobe or pass a folder of frames with --frames-dir.",
        }, ensure_ascii=False, indent=2))
        return 0

    probe = _probe_video(ffprobe_bin, src)
    duration_sec = float(probe.get("duration_sec") or 0.0)
    has_audio = bool(probe.get("has_audio_stream"))

    with tempfile.TemporaryDirectory(prefix="mfqa_vid_") as tmp:
        frame_paths, eff_fps = _extract_frames(ffmpeg_bin, src, args.sample_fps, duration_sec, Path(tmp))
        if len(frame_paths) < 2:
            print(json.dumps({"ok": False, "error": "Video produced fewer than 2 sampled frames"}, ensure_ascii=False))
            return 2
        summary, key_events = _analyze_sequence(frame_paths, eff_fps, roi_box)
        filmstrip = None
        if out_dir is not None:
            filmstrip = _render_filmstrip(frame_paths, eff_fps, key_events, out_dir, src.stem, args.filmstrip_frames)

    audio_info = _analyze_audio(ffmpeg_bin, src, has_audio)
    alerts = list(summary["alerts"])
    if audio_info.get("clipping_detected"):
        alerts.append("audio_clipping")
    summary["alerts"] = alerts

    result = {
        "ok": True,
        "input": str(src),
        "mode": "video",
        "filmstrip_image": str(filmstrip) if filmstrip else None,
        "meta": {
            "duration_sec": duration_sec or round((len(frame_paths) - 1) / eff_fps, 3),
            "source_fps": probe.get("source_fps") or eff_fps,
            "sampled_fps": eff_fps,
            "frames_analyzed": len(frame_paths),
            "width": summary.pop("width"),
            "height": summary.pop("height"),
        },
        **summary,
        "audio": audio_info,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
