#!/usr/bin/env python3
"""Compose before/after contact sheets from the real MuJoCo window screenshots.

Pure PIL.  The top-view camera looks exactly at the yaw axis, so the image
centre is the axis; a reticle is drawn there for the top view only.
"""
from __future__ import annotations

import argparse
import json
import pathlib

from PIL import Image, ImageDraw, ImageFont

FONT_PATH = "C:/Windows/Fonts/msyh.ttc"


def font(size: int):
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except Exception:
        return ImageFont.load_default()


def reticle(img: Image.Image) -> Image.Image:
    out = img.copy()
    d = ImageDraw.Draw(out)
    cx, cy = out.width // 2, out.height // 2
    d.line([(cx - 34, cy), (cx + 34, cy)], fill=(255, 40, 200), width=3)
    d.line([(cx, cy - 34), (cx, cy + 34)], fill=(255, 40, 200), width=3)
    d.ellipse([cx - 16, cy - 16, cx + 16, cy + 16], outline=(255, 40, 200), width=3)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots-dir", required=True, type=pathlib.Path)
    ap.add_argument("--angles", default="-90,0,60,180")
    ap.add_argument("--views", default="top,front,iso")
    args = ap.parse_args()

    angles = [int(float(x)) for x in args.angles.split(",")]
    views = [v.strip() for v in args.views.split(",")]
    man_b = json.loads((args.shots_dir / "manifest_before.json").read_text(encoding="utf-8"))
    man_a = json.loads((args.shots_dir / "manifest_after.json").read_text(encoding="utf-8"))

    titles = {
        "top": "云台 yaw 轴修正前后对比 · 俯视（真实 MuJoCo 桌面窗口截图，洋红十字 = yaw 轴）",
        "front": "云台 yaw 轴修正前后对比 · 前视（真实 MuJoCo 桌面窗口截图）",
        "iso": "云台 yaw 轴修正前后对比 · 斜视（真实 MuJoCo 桌面窗口截图）",
    }
    rows = {
        "before": ("修正前 v5\n轴心 x=0（底座座圈中心）\n云台本体绕轴公转 20.8~34.3 mm",
                   (255, 190, 150)),
        "after": ("修正后 v6\n轴心 x=-20.797 mm（云台底部几何中心）\n云台底部几何中心公转 0.001 mm",
                  (150, 240, 190)),
    }

    cell_w, cell_h = 520, 520
    left_w, top_h, row_h = 330, 110, 46

    def crop_center(im: Image.Image) -> Image.Image:
        side = int(min(im.width, im.height) * 0.92)
        cx, cy = im.width // 2, im.height // 2
        box = (cx - side // 2, cy - side // 2, cx + side // 2, cy + side // 2)
        return im.crop(box).resize((cell_w, cell_h), Image.Resampling.LANCZOS)

    for v in views:
        sheet = Image.new("RGB", (left_w + cell_w * len(angles),
                                  top_h + (cell_h + row_h) * 2), (18, 22, 30))
        d = ImageDraw.Draw(sheet)
        d.text((24, 16), titles[v], fill=(235, 241, 250), font=font(30))
        d.text((24, 62), "同一相机、同一 yaw 角度；两张图来自两个不同的模型文件",
               fill=(150, 165, 190), font=font(18))
        for ci, deg in enumerate(angles):
            x = left_w + ci * cell_w
            d.text((x + 18, top_h - 34), f"yaw {deg:+d}°" if deg else "yaw 0°",
                   fill=(185, 220, 255), font=font(26))
        for ri, tag in enumerate(("before", "after")):
            y0 = top_h + ri * (cell_h + row_h)
            d.rectangle([0, y0, left_w - 1, y0 + cell_h], fill=(29, 36, 48))
            label, color = rows[tag]
            for wi, line in enumerate(label.split("\n")):
                d.text((16, y0 + 24 + wi * 36), line, fill=color,
                       font=font(22 if wi == 0 else 18))
            for ci, deg in enumerate(angles):
                tagname = f"yaw_{deg:+d}".replace("+", "p").replace("-", "m")
                p = args.shots_dir / f"{v}_{tagname}_{tag}.png"
                if not p.exists():
                    continue
                im = Image.open(p).convert("RGB")
                im = crop_center(im)
                if v == "top":
                    im = reticle(im)
                x = left_w + ci * cell_w
                sheet.paste(im, (x, y0))
                d.rectangle([x, y0, x + cell_w - 1, y0 + cell_h - 1], outline=(70, 82, 100), width=1)
        out = args.shots_dir / f"compare_{v}_before_after.png"
        sheet.save(out)
        print("[sheet]", out)

    (args.shots_dir / "screenshots_manifest_summary.json").write_text(json.dumps({
        "before": man_b, "after": man_a,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
