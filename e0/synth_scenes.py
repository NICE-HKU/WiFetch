"""Synthetic cross-view counting scenes (fan-in tasks for E4/E5).

Extends ``make_test_images.py`` / ``smoke_multiimage.py``: every scene has m in {3,4,5}
"UAV views" of textured ground with coloured shapes; the question asks for the TOTAL number
of one target class (colour + shape) across all views. The target objects are distributed
over r in {2,3} *required* views (1-2 per view); the remaining m - r views contain only
distractor objects (other colours / shapes), so they are optional / irrelevant. A correct
total therefore needs every required view (fan-in r), and dropping an optional view must
not change the answer. Four options (A-D), consecutive integers around the truth, the
correct letter in a random position (chance 25 %).

Images are rendered at 1024 px and stored at the model resolution (448 x 448, JPEG) so that
the stored file is exactly the write that the simulator transmits (L_v = file size).

    scenes = generate(out_dir, n_scenes, seed, res=448, quality=90)   # list of dicts
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W = H = 1024
COLOURS = {"red": (220, 30, 30), "blue": (30, 60, 220), "green": (30, 160, 60), "yellow": (240, 200, 20)}
SHAPES = ["triangle", "circle", "square"]
OPTIONS = ["A", "B", "C", "D"]
INSTRUCTION = "Answer with the option's letter from the given choices directly."


def _ground(draw, rng, ground: str = "default"):
    for _ in range(2500):
        x, y = rng.randrange(W), rng.randrange(H)
        g = rng.randrange(95, 135)
        fill = (g, g + 10, g - 20) if ground == "default" else (g + 30, g + 25, g + 15)   # 'grey': neutral tarmac
        draw.rectangle([x, y, x + rng.randrange(4, 14), y + rng.randrange(4, 14)], fill=fill)
    for x in range(0, W, 128):
        draw.line([(x, 0), (x, H)], fill=(80, 80, 80), width=1)
    for y in range(0, H, 128):
        draw.line([(0, y), (W, y)], fill=(80, 80, 80), width=1)


def _shape(draw, kind, colour, cx, cy, s):
    c = COLOURS[colour]
    if kind == "circle":
        draw.ellipse([cx - s, cy - s, cx + s, cy + s], fill=c, outline=(0, 0, 0), width=4)
    elif kind == "square":
        draw.rectangle([cx - s, cy - s, cx + s, cy + s], fill=c, outline=(0, 0, 0), width=4)
    else:
        pts = [(cx + s * math.cos(a), cy + s * math.sin(a)) for a in (-math.pi / 2, math.pi / 6, 5 * math.pi / 6)]
        draw.polygon(pts, fill=c, outline=(0, 0, 0), width=4)


def question_text(scene: dict) -> str:
    col, shp = scene["target"]
    opts = scene["options"]
    body = (f"Count the {col.upper()} {shp.upper()}S visible across ALL of the images above and add them up.\n"
            f"How many {col} {shp}s are there in total?\n"
            + "\n".join(f"{o}. {opts[o]}" for o in OPTIONS) + "\n" + INSTRUCTION)
    return body


def _render_view(path: Path, objs: list, label: str, seed: int, res: int, quality: int, font,
                 ground: str = "default") -> int:
    rng = random.Random(seed)
    img = Image.new("RGB", (W, H), (110, 120, 90) if ground == "default" else (150, 145, 135))
    d = ImageDraw.Draw(img)
    _ground(d, rng, ground)
    for kind, colour, cx, cy, s in objs:
        _shape(d, kind, colour, cx, cy, s)
    d.rectangle([10, 10, 330, 70], fill=(255, 255, 255))
    d.text((20, 18), f"{label} view", fill=(0, 0, 0), font=font)
    small = img.resize((res, res), Image.BICUBIC)
    small.save(path, "JPEG", quality=quality)
    return path.stat().st_size


def generate(out_dir: Path, n_scenes: int, seed: int, res: int = 448, quality: int = 90,
             m_choices=(3, 4, 5), r_choices=(2, 3), max_per_view: int = 2, distractors: str = "any",
             size_range=(70, 100), n_distract=(2, 3), distract_in_required: bool = True,
             target_colours=("red", "blue", "green", "yellow"), ground: str = "default",
             min_per_view: int = 1, spacing: int = 1) -> list[dict]:
    """Render n_scenes scenes into out_dir/scene_XXX/viewK.jpg and write out_dir/scenes.json.

    max_per_view: target objects per required view are drawn from 1..max_per_view;
    distractors: 'any' (any other class) or 'colour' (classes of a different colour only);
    size_range: shape radius in the 1024 px canvas; n_distract: distractors per view (min, max);
    distract_in_required: False puts distractors only on the optional views.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "scenes.json"
    variant = dict(max_per_view=max_per_view, distractors=distractors, size_range=list(size_range),
                   n_distract=list(n_distract), distract_in_required=distract_in_required,
                   target_colours=list(target_colours), ground=ground, min_per_view=min_per_view, spacing=spacing,
                   res=res, quality=quality, seed=seed)
    if meta_path.exists():
        scenes = json.loads(meta_path.read_text(encoding="utf-8"))
        if len(scenes) == n_scenes and scenes and scenes[0].get("variant") == variant and \
                all((out_dir / s["dir"] / f"view{k}.jpg").exists() for s in scenes for k in range(1, s["m"] + 1)):
            return scenes
    try:
        font = ImageFont.truetype("arial.ttf", 40)
    except OSError:
        font = ImageFont.load_default()
    rng = random.Random(seed)
    classes = [(c, s) for c in COLOURS for s in SHAPES]
    scenes = []
    for i in range(n_scenes):
        m = rng.choice(m_choices)
        r = rng.choice([x for x in r_choices if x < m])
        target = rng.choice([c for c in classes if c[0] in target_colours])
        if distractors == "colour":
            distract = [c for c in classes if c[0] != target[0]]
        else:
            distract = [c for c in classes if c != target]
        req = sorted(rng.sample(range(1, m + 1), r))
        per_view_count = {}
        objs_per_view = {}
        for k in range(1, m + 1):
            cells = [(cx, cy) for cx in range(3) for cy in range(3)]
            rng.shuffle(cells)
            objs = []
            n_t = rng.randint(min_per_view, max_per_view) if k in req else 0
            n_d = rng.randint(n_distract[0], n_distract[1]) if (distract_in_required or k not in req) else 0
            for j in range(n_t + n_d):
                cx, cy = cells[j]
                x = int(cx * 341 + 170 + rng.uniform(-60, 60))
                y = int(cy * 341 + 170 + rng.uniform(-60, 60))
                s = rng.randint(size_range[0], size_range[1])
                if j < n_t:
                    col, shp = target
                else:
                    col, shp = rng.choice(distract)
                objs.append((shp, col, x, y, s))
            objs_per_view[k] = objs
            per_view_count[k] = n_t
        total = sum(per_view_count.values())
        # options: four values total - j*spacing, ..., total + (3-j)*spacing, j random with the smallest >= 0
        j = rng.randint(0, min(3, total // spacing))
        lo = total - j * spacing
        values = [lo + i * spacing for i in range(4)]
        options = {o: str(v) for o, v in zip(OPTIONS, values)}
        answer = OPTIONS[values.index(total)]
        sdir = f"scene_{i:03d}"
        (out_dir / sdir).mkdir(exist_ok=True)
        sizes = {}
        for k in range(1, m + 1):
            sizes[k] = _render_view(out_dir / sdir / f"view{k}.jpg", objs_per_view[k], f"UAV{k}",
                                    seed * 1000 + i * 10 + k, res, quality, font, ground)
        scenes.append(dict(scene_id=f"{out_dir.name}/{sdir}", dir=sdir, m=m, r=r, required=req,
                           target=list(target), per_view_count={str(k): v for k, v in per_view_count.items()},
                           total=total, options=options, answer=answer,
                           view_bytes={str(k): v for k, v in sizes.items()}, res=res, quality=quality,
                           variant=variant))
    meta_path.write_text(json.dumps(scenes, indent=1), encoding="utf-8")
    return scenes


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synth_images/demo")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    sc = generate(Path(__file__).resolve().parent / a.out, a.n, a.seed)
    for s in sc:
        print(s["scene_id"], "m", s["m"], "r", s["r"], "req", s["required"], "target", s["target"], "total", s["total"],
              "answer", s["answer"], "bytes", s["view_bytes"])
