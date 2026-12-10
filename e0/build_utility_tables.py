"""Offline utility tables for the real-workload E4/E5 (one GPU pass, then CPU post-processing).

Part ``real`` (GPU): AirCopBench test split, task types Quality Assessment, Usability Assessment
(source Sim3 excluded: question-text leakage, E0_GATE §2.1), Scene Description, Object Grounding,
questions with a valid target UAV; stratified per type to at most --cap-real questions. Qwen3-VL-8B
NF4 at 448 px, **mode P** (one chunked prefill per view in canonical UAV order, then the question;
``vlm_common`` incremental path) and the option-letter read-out of ``eval_views``. Configurations per
question (m views): none, all, single:k (every k), drop:k (m >= 3), prefix:k (m >= 4). Every view is
re-encoded to 448 x 448 JPEG (--jpeg-quality) *before* it is fed to the model, and the byte size of
that file is the write size L_v (column view_bytes_448; the original file sizes of
data/view_sizes.csv are kept in view_bytes_orig).  -> results/utility_real_test.csv

Part ``synth`` (GPU): --n-synth cross-view counting scenes (``synth_scenes.py``; m in {3,4,5}, target
objects on r in {2,3} required views, distractors only on the other views) under configurations
none, all, drop:k (every k) and every non-empty subset of the required views; plus --n-cal further
scenes (different seed) that only serve to fit the scheduler-visible table.
-> results/utility_synth_test.csv, results/utility_synth_cal.csv

Part ``tables`` (CPU, no torch): expands the evaluated configurations into the ground-truth
u_k(S) over every subset S (column `approximated` marks subsets that were not evaluated: a real
subset takes the single:target result if the target view is in S, else the none result; a
synthetic subset takes the result of S ∩ required), writes the per-task tables with the view
sizes, the scheduler-visible calibration tables û (real: val accuracy per (task type, k,
target in S) from results/views_val.csv, test labels never used; synthetic: accuracy per
(r, #required in S, #optional in S) on the calibration scenes) and summary tables.
-> results/utility_{real,synth}_test_sets.csv, utility_{real,synth}_test_tasks.csv,
   uhat_real_table.csv, uhat_synth_table.csv, utility_real_summary.csv, utility_synth_summary.csv

Usage (from e0/, GPU parts need the venv and a free GPU):
    .venv\\Scripts\\python.exe build_utility_tables.py --part real
    .venv\\Scripts\\python.exe build_utility_tables.py --part synth
    .venv\\Scripts\\python.exe build_utility_tables.py --part tables      # any python with numpy/pandas
    .venv\\Scripts\\python.exe build_utility_tables.py --part all
Resumable: existing (question, config) rows are skipped.
"""
from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL import Image

import os

import argparse
import csv
import io
import itertools
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

E0 = Path(__file__).resolve().parent
ROOT = E0.parent
HF_ROOT = Path(os.environ.get("WIFETCH_IMAGES", ROOT / "data" / "aircopbench_raw" / "hf"))
SPLITS = ROOT / "data" / "splits"
RESULTS = E0 / "results"
SYNTH_DIR = E0 / "synth_images"
OPTIONS = ["A", "B", "C", "D"]
REAL_TYPES = ["Quality Assessment", "Usability Assessment", "Scene Description", "Object Grounding"]
EXCLUDE = {("Usability Assessment", "Sim3")}
# Scene variant chosen with tune_synth.py (results/tune_synth.csv, 24 scenes per variant): 2-3 target objects per
# required view, options spaced by 3 (a +-1 counting error does not flip the letter, a missing required view does),
# distractors of other colours only (1-2 per view), neutral grey ground. The 8B answers 83-88 % with the required set,
# 29 % with one required view missing and 33 % from the question alone (v17 in tune_synth.csv).
SYNTH_VARIANT = dict(min_per_view=2, max_per_view=3, spacing=3, distractors="colour", size_range=(80, 110),
                     n_distract=(1, 2), ground="grey")

REAL_FIELDS = ["question_id", "group_id", "source", "task_type", "n_views", "target_uav", "target_idx",
               "config", "k", "views_used", "target_in", "answer", "pred", "correct",
               "pA", "pB", "pC", "pD", "p_max", "mass_on_options", "n_tokens", "ms",
               "view_bytes_448", "view_bytes_orig", "jpeg_quality"]
SYNTH_FIELDS = ["scene_id", "m", "r", "required", "target", "total", "config", "k", "views_used",
                "n_req_in", "n_opt_in", "all_req_in", "answer", "pred", "correct",
                "pA", "pB", "pC", "pD", "p_max", "mass_on_options", "n_tokens", "ms",
                "view_bytes_448", "jpeg_quality"]


# ------------------------------------------------------------------------------------------
# sampling and configurations
# ------------------------------------------------------------------------------------------
def load_split(split: str) -> list[dict]:
    return [json.loads(l) for l in (SPLITS / f"{split}.jsonl").open(encoding="utf-8")]


def target_index(q: dict) -> int | None:
    t = q.get("target_uav") or ""
    if t.startswith("UAV") and t[3:].isdigit():
        i = int(t[3:])
        if 1 <= i <= q["n_views"]:
            return i
    return None


def select_real(rows: list[dict], cap: int, seed: int) -> list[dict]:
    qs = [q for q in rows if q["task_type"] in REAL_TYPES and (q["task_type"], q["source"]) not in EXCLUDE
          and target_index(q) is not None]
    if len(qs) > cap:
        # stratified by task type, proportional allocation, seeded
        rng = random.Random(seed)
        by_type = defaultdict(list)
        for q in qs:
            by_type[q["task_type"]].append(q)
        total = len(qs)
        out = []
        for t in sorted(by_type):
            g = by_type[t][:]
            rng.shuffle(g)
            take = int(round(cap * len(g) / total))
            out.extend(g[:take])
        qs = out
    qs.sort(key=lambda r: (r["group_id"], r["question_id"]))
    return qs


def real_configs(m: int) -> list[tuple[str, tuple[int, ...]]]:
    full = tuple(range(1, m + 1))
    cfgs = [("none", ()), ("all", full)]
    cfgs += [(f"single:{k}", (k,)) for k in full]
    if m >= 3:
        cfgs += [(f"drop:{k}", tuple(v for v in full if v != k)) for k in full]
    if m >= 4:
        cfgs += [(f"prefix:{k}", tuple(range(1, k + 1))) for k in range(2, m)]
    return dedupe(cfgs)


def synth_configs(m: int, required: list[int]) -> list[tuple[str, tuple[int, ...]]]:
    full = tuple(range(1, m + 1))
    cfgs = [("none", ()), ("all", full)]
    cfgs += [(f"drop:{k}", tuple(v for v in full if v != k)) for k in full]
    for n in range(1, len(required) + 1):
        for sub in itertools.combinations(required, n):
            cfgs.append(("req:" + "|".join(str(v) for v in sub), tuple(sub)))
    return dedupe(cfgs)


def dedupe(cfgs):
    seen, out = set(), []
    for name, idx in cfgs:
        if idx in seen:
            continue
        seen.add(idx)
        out.append((name, idx))
    return out


def vstr(idx) -> str:
    return "|".join(str(i) for i in idx)


# ------------------------------------------------------------------------------------------
# GPU evaluation
# ------------------------------------------------------------------------------------------
class Prober:
    """Encodes re-encoded views (cached per group) and probes subsets in mode P."""

    def __init__(self, eng, res: int):
        self.eng = eng
        self.res = res
        self._cache: dict[str, object] = {}
        self._cache_key = None

    def features(self, key: str, images: dict[str, "Image.Image"]) -> dict[str, object]:
        if key != self._cache_key:
            self._cache.clear()
            self._cache_key = key
        out = {}
        for p, img in images.items():
            if p not in self._cache:
                self._cache[p] = self.eng.encode(img, self.res)
            out[p] = self._cache[p]
        return out

    def probe(self, labels: list[str], feats: list, question: str, mode: str = "P"):
        import torch
        from vlm_common import merge_segments, now
        segs = self.eng.build_segments(labels, feats, question)
        state = self.eng.new_cache()
        t0 = now()
        with torch.no_grad():
            if mode == "E":
                seg = merge_segments(segs)
                last = self.eng.prefill(state, seg)
                n_tok = seg.length
            else:
                n_tok = 0
                for s in segs:
                    last = self.eng.prefill(state, s)
                    n_tok += s.length
        ms = 1e3 * (now() - t0)
        probe = self.eng.option_probs(last, OPTIONS)
        del state
        return probe, n_tok, ms


def reencode(path: Path, res: int, quality: int):
    """Return (PIL image as the model sees it, JPEG bytes at res x res)."""
    from PIL import Image
    img = Image.open(path).convert("RGB").resize((res, res), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    data = buf.getvalue()
    return Image.open(io.BytesIO(data)).convert("RGB"), len(data)


def probe_row(probe, n_tok, ms, answer):
    pr = probe["prob_restricted"]
    pred = probe["argmax"]
    return {"pred": pred, "correct": int(pred == answer),
            "pA": f"{pr['A']:.6f}", "pB": f"{pr['B']:.6f}", "pC": f"{pr['C']:.6f}", "pD": f"{pr['D']:.6f}",
            "p_max": f"{max(pr.values()):.6f}", "mass_on_options": f"{probe['mass_on_options']:.6f}",
            "n_tokens": n_tok, "ms": f"{ms:.1f}"}


def open_csv(path: Path, fields: list[str], key_fields: list[str]):
    done = set()
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                done.add(tuple(r[k] for k in key_fields))
    new = not path.exists() or path.stat().st_size == 0
    fh = path.open("a", encoding="utf-8", newline="")
    w = csv.DictWriter(fh, fieldnames=fields)
    if new:
        w.writeheader()
    return fh, w, done


def run_real(args, eng):
    from eval_views import question_text
    import torch
    rows = load_split("test")
    qs = select_real(rows, args.cap_real, args.seed)
    if args.limit:
        qs = qs[:args.limit]
    counts = defaultdict(int)
    for q in qs:
        counts[(q["task_type"], q["source"], q["n_views"])] += 1
    print(f"[real] {len(qs)} questions; per (type, source, m):")
    for k in sorted(counts):
        print(f"    {k[0]:22s} {k[1]:6s} m={k[2]}  n={counts[k]}")
    sizes = {}
    with (ROOT / "data" / "view_sizes.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            sizes[r["path"]] = int(r["bytes"])
    out = RESULTS / "utility_real_test.csv"
    fh, w, done = open_csv(out, REAL_FIELDS, ["question_id", "group_id", "config"])
    print(f"[real] resume: {len(done)} rows present")
    (RESULTS / "utility_real_test.meta.json").write_text(json.dumps(dict(
        model=eng.describe(), res=args.res, jpeg_quality=args.jpeg_quality, split="test", cap=args.cap_real,
        seed=args.seed, n_questions=len(qs), mode="P", types=REAL_TYPES, exclude=sorted(EXCLUDE),
        sample_counts={f"{k[0]}|{k[1]}|m={k[2]}": v for k, v in counts.items()}), indent=2))
    pr = Prober(eng, args.res)
    img_cache: dict[str, tuple] = {}
    cache_group = None
    t_start = time.perf_counter()
    n_probe = 0
    size_rows = {}
    for qi, q in enumerate(qs):
        m = q["n_views"]
        tgt = target_index(q)
        cfgs = real_configs(m)
        todo = [(c, idx) for c, idx in cfgs if (q["question_id"], q["group_id"], c) not in done]
        if not todo:
            continue
        if q["group_id"] != cache_group:
            img_cache.clear()
            cache_group = q["group_id"]
        imgs = {}
        b448 = []
        for p in q["views"]:
            if p not in img_cache:
                img_cache[p] = reencode(HF_ROOT / p, args.res, args.jpeg_quality)
            imgs[p] = img_cache[p][0]
            b448.append(img_cache[p][1])
            size_rows[p] = (sizes.get(p, ""), img_cache[p][1])
        feats = pr.features(q["group_id"], imgs)
        borig = [sizes.get(p, "") for p in q["views"]]
        base = {"question_id": q["question_id"], "group_id": q["group_id"], "source": q["source"],
                "task_type": q["task_type"], "n_views": m, "target_uav": q.get("target_uav") or "",
                "target_idx": tgt, "answer": q["answer"],
                "view_bytes_448": vstr(b448), "view_bytes_orig": vstr(borig), "jpeg_quality": args.jpeg_quality}
        for c, idx in todo:
            labels = [f"UAV{i}" for i in idx]
            fs = [feats[q["views"][i - 1]] for i in idx]
            probe, n_tok, ms = pr.probe(labels, fs, question_text(q), mode="P")
            row = dict(base, config=c, k=len(idx), views_used=vstr(idx), target_in=int(tgt in idx),
                       **probe_row(probe, n_tok, ms, q["answer"]))
            w.writerow(row)
            n_probe += 1
        fh.flush()
        if (qi + 1) % 25 == 0 or qi == len(qs) - 1:
            el = time.perf_counter() - t_start
            print(f"[real {qi+1}/{len(qs)}] {n_probe} probes, {el/60:.1f} min, {el/max(1,n_probe)*1e3:.0f} ms/probe, "
                  f"max_alloc {torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True)
    fh.close()
    # per-view size table (append-merge)
    sp = RESULTS / "view_sizes_448.csv"
    existing = {}
    if sp.exists():
        with sp.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                existing[r["path"]] = (r["bytes_orig"], int(r["bytes_448"]))
    existing.update(size_rows)
    with sp.open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["path", "bytes_orig", "bytes_448", "res", "jpeg_quality"])
        for p in sorted(existing):
            wr.writerow([p, existing[p][0], existing[p][1], args.res, args.jpeg_quality])
    print(f"[real] done: {out}")


def run_synth(args, eng, split: str, n: int, seed: int):
    from synth_scenes import generate, question_text
    from PIL import Image
    import torch
    sdir = SYNTH_DIR / split
    scenes = generate(sdir, n, seed, res=args.res, quality=args.jpeg_quality, **SYNTH_VARIANT)
    if args.limit:
        scenes = scenes[:args.limit]
    out = RESULTS / f"utility_synth_{split}.csv"
    fh, w, done = open_csv(out, SYNTH_FIELDS, ["scene_id", "config"])
    print(f"[synth/{split}] {len(scenes)} scenes; resume: {len(done)} rows present")
    (RESULTS / f"utility_synth_{split}.meta.json").write_text(json.dumps(dict(
        model=eng.describe(), res=args.res, jpeg_quality=args.jpeg_quality, n_scenes=len(scenes), seed=seed,
        mode="P", variant=SYNTH_VARIANT), indent=2))
    pr = Prober(eng, args.res)
    t_start = time.perf_counter()
    n_probe = 0
    for si, sc in enumerate(scenes):
        m, req = sc["m"], sc["required"]
        cfgs = synth_configs(m, req)
        todo = [(c, idx) for c, idx in cfgs if (sc["scene_id"], c) not in done]
        if not todo:
            continue
        paths = {k: sdir / sc["dir"] / f"view{k}.jpg" for k in range(1, m + 1)}
        imgs = {str(p): Image.open(p).convert("RGB") for p in paths.values()}
        feats = pr.features(sc["scene_id"], imgs)
        base = {"scene_id": sc["scene_id"], "m": m, "r": sc["r"], "required": vstr(req),
                "target": " ".join(sc["target"]), "total": sc["total"], "answer": sc["answer"],
                "view_bytes_448": vstr(sc["view_bytes"][str(k)] for k in range(1, m + 1)),
                "jpeg_quality": args.jpeg_quality}
        for c, idx in todo:
            labels = [f"UAV{i}" for i in idx]
            fs = [feats[str(paths[i])] for i in idx]
            probe, n_tok, ms = pr.probe(labels, fs, question_text(sc), mode="P")
            n_req_in = sum(1 for i in idx if i in req)
            row = dict(base, config=c, k=len(idx), views_used=vstr(idx), n_req_in=n_req_in,
                       n_opt_in=len(idx) - n_req_in, all_req_in=int(n_req_in == len(req)),
                       **probe_row(probe, n_tok, ms, sc["answer"]))
            w.writerow(row)
            n_probe += 1
        fh.flush()
        if (si + 1) % 25 == 0 or si == len(scenes) - 1:
            el = time.perf_counter() - t_start
            print(f"[synth/{split} {si+1}/{len(scenes)}] {n_probe} probes, {el/60:.1f} min, "
                  f"{el/max(1,n_probe)*1e3:.0f} ms/probe, max_alloc {torch.cuda.max_memory_allocated()/2**30:.2f} GiB",
                  flush=True)
    fh.close()
    print(f"[synth/{split}] done: {out}")


# ------------------------------------------------------------------------------------------
# CPU post-processing: ground-truth u_k(S) over all subsets, û tables, summaries
# ------------------------------------------------------------------------------------------
def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, fields: list[str], rows: list[dict]):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def subsets(m: int):
    for mask in range(1, 1 << m):
        yield mask, tuple(i + 1 for i in range(m) if mask >> i & 1)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95 % interval of a binomial proportion k/n."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return max(0.0, c - h), min(1.0, c + h)


def build_real_tables():
    rows = read_csv(RESULTS / "utility_real_test.csv")
    by_q: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        by_q[(r["question_id"], r["group_id"])][r["views_used"]] = r
    set_rows, task_rows = [], []
    n_direct = n_approx = 0
    for (qid, gid), cfgs in sorted(by_q.items()):
        any_row = next(iter(cfgs.values()))
        m = int(any_row["n_views"])
        tgt = int(any_row["target_idx"])
        none_r = cfgs.get("")
        tgt_r = cfgs.get(str(tgt))
        if none_r is None or tgt_r is None or vstr(range(1, m + 1)) not in cfgs:
            print(f"[tables] incomplete question {qid} ({gid}), skipped")
            continue
        for mask, idx in subsets(m):
            key = vstr(idx)
            if key in cfgs:
                src, u, approx = cfgs[key]["config"], int(cfgs[key]["correct"]), 0
                n_direct += 1
            elif tgt in idx:
                src, u, approx = "single:" + str(tgt), int(tgt_r["correct"]), 1
                n_approx += 1
            else:
                src, u, approx = "none", int(none_r["correct"]), 1
                n_approx += 1
            set_rows.append(dict(question_id=qid, group_id=gid, task_type=any_row["task_type"], source=any_row["source"],
                                 n_views=m, target_idx=tgt, mask=mask, views=key, k=len(idx), target_in=int(tgt in idx),
                                 u=u, approximated=approx, src_config=src))
        task_rows.append(dict(question_id=qid, group_id=gid, task_type=any_row["task_type"], source=any_row["source"],
                              n_views=m, target_idx=tgt, view_bytes_448=any_row["view_bytes_448"],
                              view_bytes_orig=any_row["view_bytes_orig"], jpeg_quality=any_row["jpeg_quality"],
                              acc_none=int(none_r["correct"]), acc_single_target=int(tgt_r["correct"]),
                              acc_all=int(cfgs[vstr(range(1, m + 1))]["correct"])))
    write_rows(RESULTS / "utility_real_test_sets.csv",
               ["question_id", "group_id", "task_type", "source", "n_views", "target_idx", "mask", "views", "k",
                "target_in", "u", "approximated", "src_config"], set_rows)
    write_rows(RESULTS / "utility_real_test_tasks.csv",
               ["question_id", "group_id", "task_type", "source", "n_views", "target_idx", "view_bytes_448",
                "view_bytes_orig", "jpeg_quality", "acc_none", "acc_single_target", "acc_all"], task_rows)
    print(f"[tables] real: {len(task_rows)} questions, {len(set_rows)} subsets ({n_direct} evaluated, {n_approx} approximated)")

    # summary per task type (and per source): accuracy of the evaluated configuration families
    def fam(r):
        c = r["config"]
        if c.startswith("single:"):
            return "single_target" if r["target_in"] == "1" else "single_other"
        if c.startswith("drop:"):
            return "drop_target" if r["target_in"] == "0" else "drop_other"
        if c.startswith("prefix:"):
            return "prefix_with_target" if r["target_in"] == "1" else "prefix_without_target"
        return c
    summ = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for grp in ((r["task_type"], "all"), (r["task_type"], r["source"])):
            summ[grp][fam(r)].append(int(r["correct"]))
    fams = ["none", "single_target", "single_other", "drop_target", "drop_other", "prefix_with_target",
            "prefix_without_target", "all"]
    srows = []
    for (t, s), d in sorted(summ.items()):
        nq = len({(r["question_id"], r["group_id"]) for r in rows if r["task_type"] == t and (s == "all" or r["source"] == s)})
        row = dict(task_type=t, source=s, n_questions=nq)
        for f in fams:
            v = d.get(f, [])
            row[f"acc_{f}"] = f"{sum(v)/len(v):.4f}" if v else ""
            row[f"n_{f}"] = len(v)
        srows.append(row)
    write_rows(RESULTS / "utility_real_summary.csv",
               ["task_type", "source", "n_questions"] + [x for f in fams for x in (f"acc_{f}", f"n_{f}")], srows)
    for r in srows:
        if r["source"] == "all":
            print(f"    {r['task_type']:22s} n={r['n_questions']:3d} none={r['acc_none']} single_target={r['acc_single_target']} "
                  f"single_other={r['acc_single_other']} drop_target={r['acc_drop_target']} drop_other={r['acc_drop_other']} all={r['acc_all']}")

    # scheduler-visible û: val accuracy per (task type, k, target in S), from results/views_val.csv
    val = read_csv(RESULTS / "views_val.csv")
    grp = defaultdict(list)
    for r in val:
        if r["task_type"] not in REAL_TYPES or (r["task_type"], r["source"]) in EXCLUDE:
            continue
        k = int(r["k"])
        if k == 0:
            continue
        t = r["target_uav"]
        if not (t.startswith("UAV") and t[3:].isdigit()):
            continue
        tin = int(t[3:] in r["views_used"].split("|"))
        c = int(r["correct"])
        m = int(r["n_views"])
        grp[(r["task_type"], m, k, tin)].append(c)       # finest level: m separates the sources (m = 2 Real2,
        grp[(r["task_type"], -1, k, tin)].append(c)      # 3 Sim3, 5 Sim5, 6 Sim6), so k no longer mixes them
        grp[(r["task_type"], -1, -1, tin)].append(c)
        grp[(r["task_type"], -1, -1, -1)].append(c)
    urows = []
    for (t, m, k, tin), v in sorted(grp.items()):
        level = "type_m_k_target" if m >= 0 else ("type_k_target" if k >= 0 else ("type_target" if tin >= 0 else "type"))
        lo, hi = wilson(sum(v), len(v))
        urows.append(dict(level=level, task_type=t, m=m, k=k, target_in=tin, n=len(v), acc=f"{sum(v)/len(v):.4f}",
                          lo=f"{lo:.4f}", hi=f"{hi:.4f}"))
    write_rows(RESULTS / "uhat_real_table.csv", ["level", "task_type", "m", "k", "target_in", "n", "acc", "lo", "hi"], urows)
    print(f"[tables] uhat_real_table.csv: {len(urows)} groups (m / k = -1: fallback levels; lo/hi = Wilson 95 %)")


def build_synth_tables():
    rows = read_csv(RESULTS / "utility_synth_test.csv")
    by_s: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        by_s[r["scene_id"]][r["views_used"]] = r
    set_rows, task_rows = [], []
    n_direct = n_approx = 0
    for sid, cfgs in sorted(by_s.items()):
        any_row = next(iter(cfgs.values()))
        m, r_ = int(any_row["m"]), int(any_row["r"])
        req = [int(x) for x in any_row["required"].split("|")]
        if "" not in cfgs or vstr(range(1, m + 1)) not in cfgs or vstr(req) not in cfgs:
            print(f"[tables] incomplete scene {sid}, skipped")
            continue
        for mask, idx in subsets(m):
            key = vstr(idx)
            inter = tuple(i for i in idx if i in req)
            if key in cfgs:
                src, u, approx = cfgs[key]["config"], int(cfgs[key]["correct"]), 0
                n_direct += 1
            else:
                k2 = vstr(inter)
                src, u, approx = cfgs[k2]["config"], int(cfgs[k2]["correct"]), 1
                n_approx += 1
            set_rows.append(dict(scene_id=sid, m=m, r=r_, required=any_row["required"], mask=mask, views=key, k=len(idx),
                                 n_req_in=len(inter), n_opt_in=len(idx) - len(inter), all_req_in=int(len(inter) == r_),
                                 u=u, approximated=approx, src_config=src))
        task_rows.append(dict(scene_id=sid, m=m, r=r_, required=any_row["required"], target=any_row["target"],
                              total=any_row["total"], view_bytes_448=any_row["view_bytes_448"],
                              jpeg_quality=any_row["jpeg_quality"], acc_none=int(cfgs[""]["correct"]),
                              acc_required=int(cfgs[vstr(req)]["correct"]), acc_all=int(cfgs[vstr(range(1, m + 1))]["correct"])))
    write_rows(RESULTS / "utility_synth_test_sets.csv",
               ["scene_id", "m", "r", "required", "mask", "views", "k", "n_req_in", "n_opt_in", "all_req_in", "u",
                "approximated", "src_config"], set_rows)
    write_rows(RESULTS / "utility_synth_test_tasks.csv",
               ["scene_id", "m", "r", "required", "target", "total", "view_bytes_448", "jpeg_quality", "acc_none",
                "acc_required", "acc_all"], task_rows)
    print(f"[tables] synth: {len(task_rows)} scenes, {len(set_rows)} subsets ({n_direct} evaluated, {n_approx} approximated)")

    # summary: the fan-in evidence (evaluated configurations only)
    def cat(r):
        c = r["config"]
        if c == "none" or c == "all":
            return c
        if c.startswith("drop:"):
            return "drop_required" if r["all_req_in"] == "0" else "drop_optional"
        return "required_full" if r["all_req_in"] == "1" else "required_partial"
    cats = ["none", "all", "drop_optional", "drop_required", "required_full", "required_partial"]
    summ = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for grp in (("all", "all"), (r["m"], r["r"])):
            summ[grp][cat(r)].append(int(r["correct"]))
    srows = []
    for (m, r_), d in sorted(summ.items(), key=lambda x: (str(x[0][0]), str(x[0][1]))):
        ns = len({r["scene_id"] for r in rows if (m == "all" or (r["m"] == m and r["r"] == r_))})
        row = dict(m=m, r=r_, n_scenes=ns)
        for c in cats:
            v = d.get(c, [])
            row[f"acc_{c}"] = f"{sum(v)/len(v):.4f}" if v else ""
            row[f"n_{c}"] = len(v)
        srows.append(row)
        if m == "all":
            print("    synth test: " + " ".join(f"{c}={row[f'acc_{c}']}(n={row[f'n_{c}']})" for c in cats))
    write_rows(RESULTS / "utility_synth_summary.csv",
               ["m", "r", "n_scenes"] + [x for c in cats for x in (f"acc_{c}", f"n_{c}")], srows)

    # scheduler-visible û from the calibration scenes: accuracy per (r, #required in S, #optional in S)
    cal = read_csv(RESULTS / "utility_synth_cal.csv")
    grp = defaultdict(list)
    for r in cal:
        if int(r["k"]) == 0:
            continue
        c = int(r["correct"])
        grp[(int(r["r"]), int(r["n_req_in"]), int(r["n_opt_in"]))].append(c)
        grp[(int(r["r"]), int(r["n_req_in"]), -1)].append(c)
        grp[(-1, -1, -1 if r["all_req_in"] == "0" else -2)].append(c)
    urows = []
    for (r_, nri, noi), v in sorted(grp.items()):
        level = "r_nreq_nopt" if noi >= 0 else ("r_nreq" if nri >= 0 else "all_req_in")
        lo, hi = wilson(sum(v), len(v))
        urows.append(dict(level=level, r=r_, n_req_in=nri, n_opt_in=noi, all_req_in=("" if r_ >= 0 else int(noi == -2)),
                          n=len(v), acc=f"{sum(v)/len(v):.4f}", lo=f"{lo:.4f}", hi=f"{hi:.4f}"))
    write_rows(RESULTS / "uhat_synth_table.csv", ["level", "r", "n_req_in", "n_opt_in", "all_req_in", "n", "acc", "lo", "hi"], urows)
    print(f"[tables] uhat_synth_table.csv: {len(urows)} groups")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["real", "synth", "tables", "all"])
    ap.add_argument("--model", default="qwen3vl8b-nf4")
    ap.add_argument("--res", type=int, default=448)
    ap.add_argument("--jpeg-quality", type=int, default=90)
    ap.add_argument("--cap-real", type=int, default=600)
    ap.add_argument("--n-synth", type=int, default=150)
    ap.add_argument("--n-cal", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261107)
    ap.add_argument("--limit", type=int, default=None, help="debug: first N questions / scenes")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    sys.path.insert(0, str(E0))
    if args.part in ("real", "synth", "all"):
        from vlm_common import gpu_mem, load_engine, now
        t0 = now()
        eng = load_engine(args.model)
        print(f"[load] {eng.repo} ({eng.quant}) in {now()-t0:.1f}s; {gpu_mem()}")
        if args.part in ("real", "all"):
            run_real(args, eng)
        if args.part in ("synth", "all"):
            run_synth(args, eng, "test", args.n_synth, args.seed + 1)
            run_synth(args, eng, "cal", args.n_cal, args.seed + 2)
    if args.part in ("tables", "all"):
        build_real_tables()
        build_synth_tables()


if __name__ == "__main__":
    main()
