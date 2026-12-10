"""Generate synthetic multi-view test images in e0/test_images.

Six "UAV views" of the same scene: each view shows a subset of coloured shapes on a
textured ground, with a view label. Shapes are placed so that the multiple-choice
question in smoke_multiimage.py (how many RED TRIANGLES in total across the views)
can only be answered by combining views. Ground truth is written to
test_images/ground_truth.json.
"""
import json
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent / "test_images"
W = H = 1024
SEED = 7

# per-view objects: (shape, colour, cx, cy, size)
VIEWS = {
    1: [("triangle", "red", 300, 400, 90), ("circle", "blue", 700, 300, 80), ("square", "green", 600, 750, 90)],
    2: [("triangle", "red", 500, 500, 100), ("triangle", "yellow", 250, 250, 80), ("circle", "blue", 800, 700, 70)],
    3: [("square", "red", 400, 300, 90), ("circle", "green", 700, 600, 90), ("triangle", "red", 250, 800, 85)],
    4: [("circle", "yellow", 500, 500, 110), ("square", "blue", 200, 200, 80)],
    5: [("triangle", "blue", 350, 650, 90), ("square", "red", 750, 350, 95), ("circle", "red", 600, 800, 70)],
    6: [("triangle", "red", 820, 220, 85), ("triangle", "green", 300, 500, 90), ("square", "yellow", 650, 650, 90)],
}
COL = {"red": (220, 30, 30), "blue": (30, 60, 220), "green": (30, 160, 60), "yellow": (240, 200, 20)}


def ground(draw, rng):
    for _ in range(2500):
        x, y = rng.randrange(W), rng.randrange(H)
        g = rng.randrange(95, 135)
        draw.rectangle([x, y, x + rng.randrange(4, 14), y + rng.randrange(4, 14)], fill=(g, g + 10, g - 20))
    for x in range(0, W, 128):
        draw.line([(x, 0), (x, H)], fill=(80, 80, 80), width=1)
    for y in range(0, H, 128):
        draw.line([(0, y), (W, y)], fill=(80, 80, 80), width=1)


def shape(draw, kind, colour, cx, cy, s):
    c = COL[colour]
    if kind == "circle":
        draw.ellipse([cx - s, cy - s, cx + s, cy + s], fill=c, outline=(0, 0, 0), width=4)
    elif kind == "square":
        draw.rectangle([cx - s, cy - s, cx + s, cy + s], fill=c, outline=(0, 0, 0), width=4)
    else:
        pts = [(cx + s * math.cos(a), cy + s * math.sin(a)) for a in (-math.pi / 2, math.pi / 6, 5 * math.pi / 6)]
        draw.polygon(pts, fill=c, outline=(0, 0, 0), width=4)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype("arial.ttf", 40)
    except OSError:
        font = ImageFont.load_default()
    gt = {"red_triangles_per_view": {}, "red_triangles_total": 0}
    for k, objs in VIEWS.items():
        rng = random.Random(SEED + k)
        img = Image.new("RGB", (W, H), (110, 120, 90))
        d = ImageDraw.Draw(img)
        ground(d, rng)
        for o in objs:
            shape(d, *o)
        d.rectangle([10, 10, 330, 70], fill=(255, 255, 255))
        d.text((20, 18), f"UAV-{k} view", fill=(0, 0, 0), font=font)
        img.save(OUT / f"view{k}.jpg", quality=92)
        n = sum(1 for o in objs if o[0] == "triangle" and o[1] == "red")
        gt["red_triangles_per_view"][k] = n
        gt["red_triangles_total"] += n
    (OUT / "ground_truth.json").write_text(json.dumps(gt, indent=2))
    print(gt)


if __name__ == "__main__":
    main()
