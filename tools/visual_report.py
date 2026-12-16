#!/usr/bin/env python3
"""Zero-context Before/After visual QA report generator for My Friend QA.

Commands:
  visual_report.py --self-check
  visual_report.py add --run-dir <dir> --title <text> --before <png> --after <png> [--box x,y,w,h[:label] ...] [--note <text>] [--category <tag>]
  visual_report.py build --run-dir <dir> --project <name> [--checked N] [--taste <question> ...] [--title <text>]
"""
from __future__ import annotations

import argparse
import html
import json
import os
from collections import deque
from datetime import datetime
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

def _font_candidates(bold: bool) -> list[Path]:
    win_fonts = Path(os.environ.get("WINDIR") or os.environ.get("SystemRoot") or r"C:\Windows") / "Fonts"
    if bold:
        return [
            win_fonts / "segoeuib.ttf",
            win_fonts / "arialbd.ttf",
            win_fonts / "tahomabd.ttf",
            Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
            Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
        ]
    return [
        win_fonts / "segoeui.ttf",
        win_fonts / "arial.ttf",
        win_fonts / "tahoma.ttf",
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
        Path("/Library/Fonts/Arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
    ]


def _load_font(size: int, bold: bool = False):
    cands = _font_candidates(bold) + (_font_candidates(False) if bold else [])
    for fp in cands:
        if fp.is_file():
            try:
                return ImageFont.truetype(str(fp), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _parse_box(spec: str, idx: int) -> tuple[int, int, int, int, str]:
    label = str(idx)
    coords = spec
    if ":" in spec:
        coords, label = spec.split(":", 1)
    parts = [int(float(v.strip())) for v in coords.split(",")]
    if len(parts) != 4 or parts[2] <= 0 or parts[3] <= 0:
        raise ValueError(f"Invalid --box '{spec}'; expected x,y,w,h[:label]")
    return parts[0], parts[1], parts[2], parts[3], label.strip() or str(idx)


def _auto_detect_boxes(before_rgb: Image.Image, after_rgb: Image.Image) -> list[tuple[int, int, int, int, str]]:
    w, h = after_rgb.size
    b_resized = before_rgb.resize((w, h), Image.Resampling.BILINEAR) if before_rgb.size != (w, h) else before_rgb
    a_arr = np.asarray(after_rgb, dtype=np.int16)
    b_arr = np.asarray(b_resized, dtype=np.int16)
    diff = np.max(np.abs(a_arr - b_arr), axis=2) >= 18

    # Ignore top OS titlebar chrome if screenshot is full-height window capture
    if h > 240:
        diff[:32, :] = False

    cell = 24
    gw = (w + cell - 1) // cell
    gh = (h + cell - 1) // cell
    grid = np.zeros((gh, gw), dtype=bool)
    for gy in range(gh):
        y0, y1 = gy * cell, min(h, (gy + 1) * cell)
        for gx in range(gw):
            x0, x1 = gx * cell, min(w, (gx + 1) * cell)
            if int(diff[y0:y1, x0:x1].sum()) >= 6:
                grid[gy, gx] = True

    visited = np.zeros_like(grid)
    clusters: list[tuple[int, int, int, int, int]] = []
    for sy in range(gh):
        for sx in range(gw):
            if not grid[sy, sx] or visited[sy, sx]:
                continue
            q = deque([(sy, sx)])
            visited[sy, sx] = True
            minx = maxx = sx
            miny = maxy = sy
            cells_cnt = 0
            while q:
                cy, cx = q.popleft()
                cells_cnt += 1
                minx, maxx = min(minx, cx), max(maxx, cx)
                miny, maxy = min(miny, cy), max(maxy, cy)
                for dy in range(-2, 3):
                    for dx in range(-2, 3):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < gh and 0 <= nx < gw and grid[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx))
            px0 = max(0, minx * cell - 8)
            py0 = max(0, miny * cell - 8)
            px1 = min(w, (maxx + 1) * cell + 8)
            py1 = min(h, (maxy + 1) * cell + 8)
            bw, bh = px1 - px0, py1 - py0
            if bw >= 12 and bh >= 12:
                clusters.append((bw * bh, px0, py0, bw, bh))

    clusters.sort(reverse=True)
    # Fallback to tight diff bbox if cell clustering filtered tiny sub-threshold specks
    if not clusters and bool(diff.any()):
        ys, xs = np.where(diff)
        px0 = max(0, int(xs.min()) - 12)
        py0 = max(0, int(ys.min()) - 12)
        px1 = min(w, int(xs.max()) + 13)
        py1 = min(h, int(ys.max()) + 13)
        clusters = [((px1 - px0) * (py1 - py0), px0, py0, px1 - px0, py1 - py0)]

    return [(bx, by, bw, bh, str(i + 1)) for i, (_, bx, by, bw, bh) in enumerate(clusters[:4])]


def _draw_marked_screen(
    img: Image.Image,
    boxes: list[tuple[int, int, int, int, str]],
    color: tuple[int, int, int],
    badge_text: str,
) -> Image.Image:
    out = img.convert("RGB").copy()
    w, h = out.size
    draw = ImageDraw.Draw(out)
    stroke = max(2, min(4, w // 480))
    font = _load_font(max(13, min(18, w // 85)), bold=True)

    for idx, (bx, by, bw, bh, _) in enumerate(boxes, 1):
        x0 = max(0, min(w - 2, bx))
        y0 = max(0, min(h - 2, by))
        x1 = max(x0 + 1, min(w - 1, bx + bw))
        y1 = max(y0 + 1, min(h - 1, by + bh))
        draw.rectangle([x0, y0, x1, y1], outline=color, width=stroke)
        num_txt = str(idx)
        tb = draw.textbbox((0, 0), num_txt, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pill_w = max(22, tw + 12)
        pill_h = max(22, th + 8)
        px = max(0, min(w - pill_w, x0))
        py = y0 - pill_h - 2 if y0 >= pill_h + 2 else min(h - pill_h, y0 + 2)
        draw.rounded_rectangle([px, py, px + pill_w, py + pill_h], radius=4, fill=color)
        draw.text((px + (pill_w - tw) // 2, py + max(1, (pill_h - th) // 2 - 2)), num_txt, fill=(255, 255, 255), font=font)

    # Small corner tag ("ДО" / "ПОСЛЕ")
    tag_font = _load_font(14, bold=True)
    tb = draw.textbbox((0, 0), badge_text, font=tag_font)
    bw_p = (tb[2] - tb[0]) + 18
    bh_p = (tb[3] - tb[1]) + 10
    draw.rounded_rectangle([12, 12, 12 + bw_p, 12 + bh_p], radius=6, fill=color)
    draw.text((21, 16), badge_text, fill=(255, 255, 255), font=tag_font)
    return out


def _render_loupe(
    before_rgb: Image.Image,
    after_rgb: Image.Image,
    box: tuple[int, int, int, int, str],
) -> Image.Image:
    w, h = after_rgb.size
    b_res = before_rgb.resize((w, h), Image.Resampling.BILINEAR) if before_rgb.size != (w, h) else before_rgb
    bx, by, bw, bh, _ = box
    pad = max(18, min(40, max(bw, bh) // 3))
    x0 = max(0, bx - pad)
    y0 = max(0, by - pad)
    x1 = min(w, bx + bw + pad)
    y1 = min(h, by + bh + pad)
    cw, ch = max(20, x1 - x0), max(20, y1 - y0)

    scale = 2 if cw <= 340 and ch <= 220 else 1
    tw = min(480, cw * scale)
    th = max(60, int(round(ch * (tw / cw))))

    b_crop = b_res.crop((x0, y0, x1, y1)).resize((tw, th), Image.Resampling.NEAREST)
    a_crop = after_rgb.crop((x0, y0, x1, y1)).resize((tw, th), Image.Resampling.NEAREST)

    gap = 16
    hdr = 26
    pad_out = 14
    canvas = Image.new("RGB", (tw * 2 + gap + pad_out * 2, th + hdr + pad_out * 2), (21, 26, 35))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(13, bold=True)
    draw.text((pad_out, 8), "ЛУПА: ДО", fill=(239, 68, 68), font=font)
    draw.text((pad_out + tw + gap, 8), "ЛУПА: ПОСЛЕ", fill=(34, 197, 94), font=font)

    canvas.paste(b_crop, (pad_out, pad_out + hdr - 6))
    canvas.paste(a_crop, (pad_out + tw + gap, pad_out + hdr - 6))
    draw.rectangle([pad_out - 1, pad_out + hdr - 7, pad_out + tw, pad_out + hdr - 6 + th], outline=(239, 68, 68), width=2)
    draw.rectangle([pad_out + tw + gap - 1, pad_out + hdr - 7, pad_out + tw * 2 + gap, pad_out + hdr - 6 + th], outline=(34, 197, 94), width=2)
    return canvas


def _render_compare_card(
    item_id: int,
    title: str,
    note: str,
    before_marked: Image.Image,
    after_marked: Image.Image,
    loupe: Image.Image | None,
) -> Image.Image:
    pw = min(740, max(440, after_marked.width))
    ph = max(220, int(round(after_marked.height * (pw / max(1, after_marked.width)))))
    b_res = before_marked.resize((pw, ph), Image.Resampling.BILINEAR)
    a_res = after_marked.resize((pw, ph), Image.Resampling.BILINEAR)

    pad = 20
    gap = 16
    header_h = 62 if note else 42
    loupe_h = (loupe.height + 16) if loupe is not None else 0
    total_w = pw * 2 + gap + pad * 2
    total_h = header_h + ph + loupe_h + pad * 2

    card = Image.new("RGB", (total_w, total_h), (17, 21, 27))
    draw = ImageDraw.Draw(card)
    title_font = _load_font(18, bold=True)
    note_font = _load_font(14, bold=False)

    draw.text((pad, pad), f"#{item_id}  {title}", fill=(241, 245, 249), font=title_font)
    if note:
        draw.text((pad, pad + 28), note, fill=(148, 163, 184), font=note_font)

    y_img = pad + header_h
    card.paste(b_res, (pad, y_img))
    card.paste(a_res, (pad + pw + gap, y_img))
    draw.rectangle([pad - 1, y_img - 1, pad + pw, y_img + ph], outline=(51, 65, 85), width=1)
    draw.rectangle([pad + pw + gap - 1, y_img - 1, pad + pw * 2 + gap, y_img + ph], outline=(51, 65, 85), width=1)

    if loupe is not None:
        lx = pad + (pw * 2 + gap - loupe.width) // 2
        ly = y_img + ph + 16
        card.paste(loupe, (max(pad, lx), ly))
    return card


def _cmd_add(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    before_path = Path(args.before)
    after_path = Path(args.after)
    if not before_path.is_file() or not after_path.is_file():
        print(json.dumps({"ok": False, "error": "Before/after screenshot file not found"}, ensure_ascii=False))
        return 2

    assets_dir = run_dir / "report_assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = run_dir / "qa_report_items.jsonl"

    existing: list[dict] = []
    if jsonl_path.is_file():
        for ln in jsonl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.strip():
                try:
                    existing.append(json.loads(ln))
                except json.JSONDecodeError:
                    pass
    item_id = (max((int(it.get("id", 0)) for it in existing), default=0)) + 1

    with Image.open(before_path) as b_im, Image.open(after_path) as a_im:
        b_rgb = b_im.convert("RGB")
        a_rgb = a_im.convert("RGB")
        if b_rgb.size != a_rgb.size:
            b_rgb = b_rgb.resize(a_rgb.size, Image.Resampling.BILINEAR)
        w, h = a_rgb.size

        boxes = [_parse_box(spec, i + 1) for i, spec in enumerate(args.box)] if args.box else _auto_detect_boxes(b_rgb, a_rgb)
        before_marked = _draw_marked_screen(b_rgb, boxes, (239, 68, 68), "ДО")
        after_marked = _draw_marked_screen(a_rgb, boxes, (34, 197, 94), "ПОСЛЕ")

        loupe_img = None
        loupe_rel = None
        if boxes:
            main_area = boxes[0][2] * boxes[0][3]
            if main_area < 0.15 * (w * h):
                loupe_img = _render_loupe(b_rgb, a_rgb, boxes[0])
                loupe_file = assets_dir / f"{item_id}_loupe.png"
                loupe_img.save(loupe_file)
                loupe_rel = f"report_assets/{loupe_file.name}"

        b_file = assets_dir / f"{item_id}_before_marked.png"
        a_file = assets_dir / f"{item_id}_after_marked.png"
        c_file = assets_dir / f"{item_id}_compare.png"
        before_marked.save(b_file)
        after_marked.save(a_file)
        compare_img = _render_compare_card(item_id, args.title, args.note or "", before_marked, after_marked, loupe_img)
        compare_img.save(c_file)

    record = {
        "id": item_id,
        "title": args.title,
        "note": args.note or "",
        "category": args.category or "ui",
        "width": w,
        "height": h,
        "boxes": [{"x": bx, "y": by, "w": bw, "h": bh, "label": lbl} for bx, by, bw, bh, lbl in boxes],
        "before_rel": f"report_assets/{b_file.name}",
        "after_rel": f"report_assets/{a_file.name}",
        "loupe_rel": loupe_rel,
        "compare_path": str(c_file),
    }
    with jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(json.dumps({
        "ok": True,
        "id": item_id,
        "boxes": len(boxes),
        "has_loupe": loupe_rel is not None,
        "compare_card": str(c_file),
    }, ensure_ascii=False))
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    jsonl_path = run_dir / "qa_report_items.jsonl"
    items: list[dict] = []
    if jsonl_path.is_file():
        for ln in jsonl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.strip():
                try:
                    items.append(json.loads(ln))
                except json.JSONDecodeError:
                    pass

    now_str = datetime.now().strftime("%d.%m.%Y %H:%M")
    project = html.escape(args.project)
    report_title = html.escape(args.title or f"Визуальный отчёт: {args.project}")
    checked_cnt = args.checked if args.checked is not None else len(items)
    taste_list = args.taste or []

    cards_html: list[str] = []
    for it in items:
        iid = int(it["id"])
        title = html.escape(str(it.get("title", "")))
        note = html.escape(str(it.get("note", "")))
        cat = html.escape(str(it.get("category", "ui")).upper())
        b_rel = html.escape(str(it["before_rel"]))
        a_rel = html.escape(str(it["after_rel"]))
        l_rel = it.get("loupe_rel")

        loupe_html = ""
        if l_rel:
            l_esc = html.escape(str(l_rel))
            loupe_html = (
                f'<div class="loupe-wrap">'
                f'<div class="loupe-label">Увеличенный фрагмент</div>'
                f'<img src="{l_esc}" alt="Увеличенный фрагмент #{iid}" class="zoomable" loading="lazy">'
                f'</div>'
            )

        note_html = f'<p class="card-note">{note}</p>' if note else ""
        cards_html.append(
            f'<article class="card" id="fix-{iid}">'
            f'  <div class="card-head">'
            f'    <div>'
            f'      <div class="title-row"><span class="num">#{iid}</span><h2>{title}</h2><span class="cat">{cat}</span></div>'
            f'      {note_html}'
            f'    </div>'
            f'    <div class="mode-switch" role="group">'
            f'      <button type="button" class="mode-btn active" data-mode="slider" data-target="{iid}">Шторка</button>'
            f'      <button type="button" class="mode-btn" data-mode="side" data-target="{iid}">Рядом</button>'
            f'    </div>'
            f'  </div>'
            f'  <div class="stage-slider" id="stage-slider-{iid}">'
            f'    <div class="cmp-box" data-cmp>'
            f'      <img src="{b_rel}" alt="До #{iid}" class="cmp-before">'
            f'      <div class="cmp-after-wrap" style="clip-path: inset(0 0 0 50%);">'
            f'        <img src="{a_rel}" alt="После #{iid}" class="cmp-after">'
            f'      </div>'
            f'      <div class="cmp-line" style="left: 50%;"><span class="cmp-knob">&#8596;</span></div>'
            f'      <input type="range" min="0" max="100" value="50" class="cmp-range" aria-label="Сравнение До и После">'
            f'    </div>'
            f'  </div>'
            f'  <div class="stage-side hidden" id="stage-side-{iid}">'
            f'    <figure><figcaption class="tag-before">До</figcaption><img src="{b_rel}" alt="До #{iid}" class="zoomable"></figure>'
            f'    <figure><figcaption class="tag-after">После</figcaption><img src="{a_rel}" alt="После #{iid}" class="zoomable"></figure>'
            f'  </div>'
            f'  {loupe_html}'
            f'</article>'
        )

    taste_html = ""
    if taste_list:
        li_items = "".join(f"<li>{html.escape(q)}</li>" for q in taste_list)
        taste_html = f'<section class="taste-box"><h3>Вопросы на твой вкус</h3><ul>{li_items}</ul></section>'

    empty_msg = '<div class="empty">Зафиксированных визуальных правок в этом прогоне нет.</div>' if not items else ""

    page = f"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{report_title}</title>
<style>
  :root {{
    --bg: #0d1016; --panel: #151a23; --border: #262e3d;
    --text: #e2e8f0; --muted: #94a3b8; --red: #ef4444; --green: #22c55e; --accent: #38bdf8;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--bg); color: var(--text); font: 15px/1.5 "Segoe UI", system-ui, -apple-system, sans-serif; }}
  .wrap {{ max-width: 1240px; margin: 0 auto; padding: 28px 20px 56px; }}
  header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end; gap: 16px; border-bottom: 1px solid var(--border); padding-bottom: 18px; margin-bottom: 26px; }}
  h1 {{ margin: 0 0 4px; font-size: 24px; font-weight: 700; letter-spacing: -0.01em; }}
  .meta {{ color: var(--muted); font-size: 13px; }}
  .stats {{ display: flex; gap: 12px; flex-wrap: wrap; }}
  .stat {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 8px 14px; min-width: 110px; }}
  .stat b {{ display: block; font-size: 18px; color: #f8fafc; }}
  .stat span {{ font-size: 12px; color: var(--muted); }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 18px; margin-bottom: 22px; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; flex-wrap: wrap; margin-bottom: 14px; }}
  .title-row {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
  .num {{ background: #1e293b; color: var(--accent); border: 1px solid #334155; border-radius: 6px; padding: 2px 8px; font-weight: 700; font-size: 13px; }}
  h2 {{ margin: 0; font-size: 18px; }}
  .cat {{ font-size: 11px; color: var(--muted); border: 1px solid var(--border); border-radius: 5px; padding: 1px 6px; }}
  .card-note {{ margin: 6px 0 0; color: var(--muted); font-size: 14px; max-width: 72ch; }}
  .mode-switch {{ display: inline-flex; background: #0f131b; border: 1px solid var(--border); border-radius: 8px; padding: 3px; }}
  .mode-btn {{ background: transparent; color: var(--muted); border: 0; padding: 6px 12px; border-radius: 6px; cursor: pointer; font: inherit; font-size: 13px; }}
  .mode-btn.active {{ background: #263144; color: #fff; font-weight: 600; }}
  .cmp-box {{ position: relative; width: 100%; overflow: hidden; border-radius: 10px; border: 1px solid var(--border); user-select: none; background: #090b10; }}
  .cmp-box img {{ display: block; width: 100%; height: auto; pointer-events: none; }}
  .cmp-after-wrap {{ position: absolute; inset: 0; }}
  .cmp-line {{ position: absolute; top: 0; bottom: 0; width: 2px; background: #f8fafc; box-shadow: 0 0 8px rgba(0,0,0,0.85); pointer-events: none; transform: translateX(-1px); }}
  .cmp-knob {{ position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%); background: #0f172a; color: #fff; border: 2px solid #f8fafc; border-radius: 999px; width: 32px; height: 32px; display: grid; place-items: center; font-size: 13px; }}
  .cmp-range {{ position: absolute; inset: 0; width: 100%; height: 100%; opacity: 0; cursor: ew-resize; margin: 0; }}
  .stage-side {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  .stage-side figure {{ margin: 0; background: #090b10; border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }}
  .stage-side figcaption {{ padding: 6px 12px; font-size: 12px; font-weight: 700; border-bottom: 1px solid var(--border); }}
  .tag-before {{ color: var(--red); }}
  .tag-after {{ color: var(--green); }}
  .stage-side img {{ display: block; width: 100%; height: auto; cursor: zoom-in; }}
  .hidden {{ display: none; }}
  .loupe-wrap {{ margin-top: 12px; padding-top: 12px; border-top: 1px solid var(--border); }}
  .loupe-label {{ font-size: 12px; color: var(--muted); margin-bottom: 8px; }}
  .loupe-wrap img {{ max-width: 100%; border-radius: 8px; border: 1px solid var(--border); cursor: zoom-in; display: block; }}
  .taste-box {{ background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 18px; margin-top: 24px; }}
  .taste-box h3 {{ margin: 0 0 10px; font-size: 16px; }}
  .taste-box ul {{ margin: 0; padding-left: 20px; color: var(--text); }}
  .taste-box li {{ margin-bottom: 6px; }}
  .empty {{ padding: 28px; text-align: center; color: var(--muted); background: var(--panel); border: 1px solid var(--border); border-radius: 12px; }}
  #lightbox {{ position: fixed; inset: 0; background: rgba(6, 8, 12, 0.92); display: none; align-items: center; justify-content: center; padding: 20px; z-index: 99; cursor: zoom-out; }}
  #lightbox.open {{ display: flex; }}
  #lightbox img {{ max-width: 96vw; max-height: 92vh; border-radius: 10px; border: 1px solid var(--border); }}
  @media (max-width: 780px) {{ .stage-side {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>{report_title}</h1>
      <div class="meta">Проект: {project} &middot; Собрано: {now_str}</div>
    </div>
    <div class="stats">
      <div class="stat"><b>{checked_cnt}</b><span>Проверено экранов</span></div>
      <div class="stat"><b>{len(items)}</b><span>Починено</span></div>
      <div class="stat"><b>{len(taste_list)}</b><span>На вкус человека</span></div>
    </div>
  </header>
  {empty_msg}
  {''.join(cards_html)}
  {taste_html}
</div>
<div id="lightbox"><img src="" alt="Просмотр"></div>
<script>
  document.querySelectorAll('[data-cmp]').forEach(box => {{
    const range = box.querySelector('.cmp-range');
    const wrap = box.querySelector('.cmp-after-wrap');
    const line = box.querySelector('.cmp-line');
    const update = () => {{
      const v = range.value;
      wrap.style.clipPath = `inset(0 0 0 ${{v}}%)`;
      line.style.left = v + '%';
    }};
    range.addEventListener('input', update);
    update();
  }});
  document.querySelectorAll('.mode-btn').forEach(btn => {{
    btn.addEventListener('click', () => {{
      const id = btn.dataset.target;
      const mode = btn.dataset.mode;
      btn.parentElement.querySelectorAll('.mode-btn').forEach(b => b.classList.toggle('active', b === btn));
      document.getElementById('stage-slider-' + id).classList.toggle('hidden', mode !== 'slider');
      document.getElementById('stage-side-' + id).classList.toggle('hidden', mode !== 'side');
    }});
  }});
  const lb = document.getElementById('lightbox');
  const lbImg = lb.querySelector('img');
  document.querySelectorAll('.zoomable').forEach(img => {{
    img.addEventListener('click', () => {{ lbImg.src = img.src; lb.classList.add('open'); }});
  }});
  lb.addEventListener('click', () => lb.classList.remove('open'));
  document.addEventListener('keydown', e => {{ if (e.key === 'Escape') lb.classList.remove('open'); }});
</script>
</body>
</html>
"""
    out_html = run_dir / "morning_report.html"
    run_dir.mkdir(parents=True, exist_ok=True)
    out_html.write_text(page, encoding="utf-8")
    print(json.dumps({
        "ok": True,
        "html": str(out_html),
        "fixed_count": len(items),
        "compare_cards": [str(it.get("compare_path")) for it in items],
    }, ensure_ascii=False))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate zero-context Before/After visual QA cards and HTML gallery.")
    ap.add_argument("--self-check", action="store_true", help="Verify pillow/numpy availability")
    sub = ap.add_subparsers(dest="cmd")

    p_add = sub.add_parser("add", help="Append one Before/After fix record and render marked cards")
    p_add.add_argument("--run-dir", required=True)
    p_add.add_argument("--title", required=True)
    p_add.add_argument("--before", required=True)
    p_add.add_argument("--after", required=True)
    p_add.add_argument("--box", action="append", default=[])
    p_add.add_argument("--note", default="")
    p_add.add_argument("--category", default="ui")

    p_build = sub.add_parser("build", help="Compile morning_report.html from qa_report_items.jsonl")
    p_build.add_argument("--run-dir", required=True)
    p_build.add_argument("--project", required=True)
    p_build.add_argument("--checked", type=int, default=None)
    p_build.add_argument("--taste", action="append", default=[])
    p_build.add_argument("--title", default=None)

    args = ap.parse_args()
    if _MISSING_DEPS:
        print(json.dumps({
            "ok": False,
            "status": "degraded_missing_deps",
            "missing": _MISSING_DEPS,
            "hint": "Install pillow and numpy into skill .venv to render visual Before/After reports.",
        }, ensure_ascii=False))
        return 0

    if args.self_check:
        print(json.dumps({"ok": True, "status": "ready"}, ensure_ascii=False))
        return 0

    if args.cmd == "add":
        return _cmd_add(args)
    if args.cmd == "build":
        return _cmd_build(args)

    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
