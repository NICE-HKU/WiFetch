"""Build the AirCopBench inventory, group-level splits and per-view size table.

Run from the repo root, never from inside the data directory:

    python -I data/scripts/inventory.py [--raw data/aircopbench_raw/hf] [--seed 20261106]

Reads only the official VQA files ``train/*_VQA_train.json`` and ``test/*_VQA_test.json`` of the
pinned Hugging Face revision (see data/MANIFEST.md) plus the image files they reference.

Writes
  data/inventory.csv          one row per question (both official splits, duplicates flagged)
  data/splits/{train,val,test}.jsonl   our group-level 70/15/15 split (one line per question)
  data/view_sizes.csv         one row per image: bytes, width, height (the write size L_v)
  data/inventory_summary.md   tables that DATASET_NOTES.md quotes

Design notes
  * A *view group* is the set of images one question is asked about (all UAVs of one frame).
    Its id is derived from the image file names, not from ``sequence_frame`` (28 Real2 test
    records carry a question id in that field).
  * The *split unit* is the view group with any ``-loss``/``-noise`` suffix stripped, so a
    degraded copy of a frame always lands on the same side as its clean original.
  * The official test split is NOT disjoint from train at group level (every test group also
    occurs in train), so it is recorded but not used; see DATASET_NOTES.md.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import random
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"

SOURCES = ["Real2", "Sim3", "Sim5", "Sim6"]
SOURCE_DESC = {
    "Real2": "real world, 2 UAVs (MDMT)",
    "Sim3": "EmbodiedCity simulator, 3 UAVs",
    "Sim5": "Coperception-UAV simulator, 5 UAVs",
    "Sim6": "AeroCollab3D simulator, 6 UAVs",
}
# Sub-task names as they appear in the official files -> canonical AirCopBench sub-task
SUBTASK_ALIAS = {
    "Scene Understanding": "Scene Description",   # Sim3 train names 1.1 this way
    "UAV Target Counting": "Object Counting",
    "UAV Target Grounding": "Object Grounding",
    "UAV Target Matching": "Object Matching",
}
CATEGORY = {
    "Scene Description": "SU", "Scene Comparison": "SU", "Observing Posture": "SU",
    "Object Recognition": "OU", "Object Counting": "OU", "Object Grounding": "OU", "Object Matching": "OU",
    "Quality Assessment": "PA", "Usability Assessment": "PA", "Causal Assessment": "PA",
    "When to Collaborate": "CD", "What to Collaborate": "CD", "Who to Collaborate": "CD", "Why to Collaborate": "CD",
}
SUBTASK_ORDER = list(CATEGORY)
# Prior from the question semantics only (to be validated by E0 ablations, never by test labels):
#   multi   : the answer is defined across views (comparison / matching / partner selection)
#   target+context : the question is about one target UAV's view but the answer refers to what
#                    the other views show (collaboration decisions)
#   single  : the question is about one view
VIEW_DEP_PRIOR = {
    "Scene Comparison": "multi", "Observing Posture": "multi", "Object Matching": "multi",
    "Who to Collaborate": "multi",
    "When to Collaborate": "target+context", "What to Collaborate": "target+context",
    "Why to Collaborate": "target+context",
    "Scene Description": "single", "Object Recognition": "single", "Object Counting": "single",
    "Object Grounding": "single", "Quality Assessment": "single", "Usability Assessment": "single",
    "Causal Assessment": "single",
}
# Counts read off figures/statistics.pdf (panel a) of the official repo, used for the comparison table.
PAPER_SUBTASK_COUNTS = {
    "Scene Description": 1086, "Scene Comparison": 492, "Observing Posture": 271,
    "Object Recognition": 946, "Object Counting": 1133, "Object Grounding": 1230, "Object Matching": 989,
    "Quality Assessment": 1780, "Usability Assessment": 1743, "Causal Assessment": 1537,
    "When to Collaborate": 449, "What to Collaborate": 1366, "Who to Collaborate": 912, "Why to Collaborate": 670,
}
PAPER_TOTAL_Q, PAPER_TOTAL_GROUPS = 14610, 2920

MULTI_KW = re.compile(
    r"other UAV|another UAV|other views?|across (?:the )?(?:UAVs|views)|all (?:the )?UAVs|multiple UAVs|"
    r"other perspective|different UAV|which UAV|between UAVs|among (?:the )?UAVs|collaborat|other drones?|"
    r"from (?:the )?other", re.I)


# --------------------------------------------------------------------------- parsing helpers
def parse_qtype(qt: str):
    """'4.2 What to Collaborate (UAV2)' -> ('What to Collaborate', 'UAV2'); 'Object Matching' -> (.., None)."""
    m = re.match(r"^\s*(?:\d+\.\d+\s+)?(.+?)\s*(?:\((.*?)\))?\s*$", qt)
    name, paren = m.group(1).strip(), m.group(2)
    uav = None
    if paren:
        mm = re.match(r"(UAV\d)", paren)
        uav = mm.group(1) if mm else None
    name = SUBTASK_ALIAS.get(name, name)
    if name not in CATEGORY:
        raise ValueError(f"unknown sub-task {qt!r}")
    return name, uav


def frame_id_from_path(path: str) -> str:
    """Strip directory and the per-UAV token so all views of one frame map to the same id."""
    stem = Path(path).name
    stem = re.sub(r"\.(jpg|jpeg|png)$", "", stem, flags=re.I)
    stem = re.sub(r"(^|[-_])UAV_?\d", "", stem)        # '-UAV1', '_UAV_1', leading 'UAV1' -> ''
    if "Sim_3_UAVs" in path:                            # .../images/scene_001/UAV1/UAV1_frame_001.jpg
        scene = Path(path).parts[-3]
        stem = f"{scene}_{stem.lstrip('_')}"
    return stem


def scene_id(source: str, frame: str) -> str:
    if source == "Real2":
        return frame.split("-")[0]                      # '23-00000001' -> '23'
    if source == "Sim3":
        return frame.split("_frame")[0]                 # 'scene_001_frame_001' -> 'scene_001'
    if source == "Sim5":
        return "-".join(frame.split("-")[:2])           # '3-40m-1623936157944367872' -> '3-40m'
    if source == "Sim6":
        return frame.split("_")[0]                      # 'c0003-2023-01-07-10-45-20+0800_1619928912'
    raise ValueError(source)


def degradation(frame: str) -> str:
    if frame.endswith("-loss"):
        return "loss"
    if frame.endswith("-noise"):
        return "noise"
    return "clean"


def load_official(raw: Path):
    rows = []
    for split in ["train", "test"]:
        for src in SOURCES:
            p = raw / split / f"{src}_VQA_{split}.json"
            d = json.loads(p.read_text(encoding="utf-8"))
            d = d.get("results", d) if isinstance(d, dict) else d
            for i, r in enumerate(d):
                rows.append((split, src, i, r))
    return rows


# --------------------------------------------------------------------------- inventory
def build_inventory(raw: Path):
    inv = []
    seen_exact = {}
    for split, src, idx, r in load_official(raw):
        subtask, uav_in_type = parse_qtype(r["question_type"])
        uav = r.get("uav_id") or uav_in_type
        if uav_in_type and r.get("uav_id") and uav_in_type != r["uav_id"]:
            raise AssertionError(f"uav mismatch {r['question_id']}")
        views = [r["uav_paths"][k] for k in sorted(r["uav_paths"], key=lambda k: int(re.sub(r"\D", "", k)))]
        frames = {frame_id_from_path(v) for v in views}
        if len(frames) != 1:
            raise AssertionError(f"views of {r['question_id']} map to several frames: {frames}")
        frame = frames.pop()
        group_id = f"{src}/{frame}"
        unit = re.sub(r"-(loss|noise)$", "", frame)
        text = r["question"] + " || " + " ".join(r["options"].values())
        key = (tuple(views), r["question"].strip(), tuple(sorted(r["options"].items())))
        dup_of = seen_exact.get(key)
        if dup_of is None:
            seen_exact[key] = r["question_id"]
        inv.append({
            "question_id": r["question_id"],
            "source": src,
            "official_split": split,
            "official_file": f"{split}/{src}_VQA_{split}.json",
            "official_index": idx,
            "category": CATEGORY[subtask],
            "subtask": subtask,
            "question_type_raw": r["question_type"],
            "target_uav": uav or "",
            "n_views": len(views),
            "group_id": group_id,
            "split_unit": f"{src}/{unit}",
            "scene_id": f"{src}/{scene_id(src, frame)}",
            "degradation": degradation(frame),
            "view_dependency_prior": VIEW_DEP_PRIOR[subtask],
            "multi_view_wording": int(bool(MULTI_KW.search(text))),
            "n_uavs_mentioned": len(set(re.findall(r"UAV\s?(\d)", text))),
            "sequence_frame_raw": r.get("sequence_frame", ""),
            "sequence_frame_ok": int(r.get("sequence_frame", "").replace(".png", "").replace(".jpg", "")
                                     .replace("_UAV", "") in (frame, frame.replace("_", "-")) or
                                     r.get("sequence_frame", "").split(".")[0] == frame),
            "generation_source": r.get("source", ""),
            "correct_answer": r["correct_answer"],
            "n_options": len(r["options"]),
            "views": ";".join(views),
            "question": r["question"],
            "options_json": json.dumps(r["options"], ensure_ascii=False),
            "exact_duplicate_of": dup_of or "",
        })
    # conflicting answers among exact duplicates
    by_key = collections.defaultdict(set)
    for row in inv:
        by_key[(row["views"], row["question"].strip(), row["options_json"])].add(row["correct_answer"])
    for row in inv:
        row["answer_conflict"] = int(len(by_key[(row["views"], row["question"].strip(), row["options_json"])]) > 1)
    return inv


# --------------------------------------------------------------------------- splits
def make_splits(inv, seed: int, fracs=(0.70, 0.15, 0.15)):
    """Group-level split: all questions of a split unit go to one side; stratified by source."""
    rng = random.Random(seed)
    assignment = {}
    per_source = {}
    for src in SOURCES:
        units = sorted({row["split_unit"] for row in inv if row["source"] == src})
        rng.shuffle(units)
        n = len(units)
        n_train = round(fracs[0] * n)
        n_val = round(fracs[1] * n)
        for i, u in enumerate(units):
            assignment[u] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
        per_source[src] = (n, n_train, n_val, n - n_train - n_val)
    for row in inv:
        row["our_split"] = assignment[row["split_unit"]]
        # exact duplicates and answer conflicts are kept in the inventory but excluded from splits
        row["in_split"] = int(not row["exact_duplicate_of"] and not row["answer_conflict"])
    return per_source


def write_splits(inv, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {s: open(out_dir / f"{s}.jsonl", "w", encoding="utf-8") for s in ["train", "val", "test"]}
    counts = collections.Counter()
    for row in inv:
        if not row["in_split"]:
            continue
        rec = {
            "group_id": row["group_id"],
            "split_unit": row["split_unit"],
            "scene_id": row["scene_id"],
            "question_id": row["question_id"],
            "source": row["source"],
            "task_category": row["category"],
            "task_type": row["subtask"],
            "question_type_raw": row["question_type_raw"],
            "target_uav": row["target_uav"] or None,
            "n_views": row["n_views"],
            "views": row["views"].split(";"),
            "degradation": row["degradation"],
            "view_dependency_prior": row["view_dependency_prior"],
            "question": row["question"],
            "options": json.loads(row["options_json"]),
            "answer": row["correct_answer"],
            "official_split": row["official_split"],
        }
        files[row["our_split"]].write(json.dumps(rec, ensure_ascii=False) + "\n")
        counts[(row["source"], row["our_split"])] += 1
    for f in files.values():
        f.close()
    # leakage check: no group on two sides
    sides = collections.defaultdict(set)
    for row in inv:
        sides[row["split_unit"]].add(row["our_split"])
    assert all(len(v) == 1 for v in sides.values()), "split unit on two sides"
    return counts


# --------------------------------------------------------------------------- view sizes
def build_view_sizes(inv, raw: Path):
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover
        Image = None
        print("WARNING: Pillow not installed; width/height left blank", file=sys.stderr)
    meta = {}
    for row in inv:
        for v in row["views"].split(";"):
            if v in meta:
                continue
            p = raw / v
            rec = {"path": v, "source": row["source"], "group_id": row["group_id"], "split_unit": row["split_unit"],
                   "scene_id": row["scene_id"], "our_split": row["our_split"], "degradation": row["degradation"],
                   "uav": re.search(r"/(UAV\d)/", v).group(1), "bytes": "", "width": "", "height": "",
                   "format": "", "mode": ""}
            if p.exists():
                rec["bytes"] = p.stat().st_size
                if Image is not None:
                    try:
                        with Image.open(p) as im:
                            rec["width"], rec["height"], rec["format"], rec["mode"] = im.width, im.height, im.format, im.mode
                    except Exception as ex:  # noqa: BLE001
                        rec["format"] = f"ERROR {type(ex).__name__}"
            meta[v] = rec
    return list(meta.values())


# --------------------------------------------------------------------------- summary
def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def write_summary(inv, per_source, split_counts, views, seed, out: Path):
    L = []
    L.append("# AirCopBench inventory summary\n")
    L.append(f"Generated by `python -I data/scripts/inventory.py` (seed {seed}); do not edit by hand.\n")

    # ---- per source overview
    L.append("## Per source (official files, before de-duplication)\n")
    L.append("| source | description | views/question | questions (train+test) | official train | official test | distinct view groups | groups in both official splits | split units (loss/noise merged) | scenes |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    tot = collections.Counter()
    for src in SOURCES:
        rows = [r for r in inv if r["source"] == src]
        g_tr = {r["group_id"] for r in rows if r["official_split"] == "train"}
        g_te = {r["group_id"] for r in rows if r["official_split"] == "test"}
        units = {r["split_unit"] for r in rows}
        scenes = {r["scene_id"] for r in rows}
        nv = sorted({r["n_views"] for r in rows})
        n_tr = sum(r["official_split"] == "train" for r in rows)
        n_te = sum(r["official_split"] == "test" for r in rows)
        L.append(f"| {src} | {SOURCE_DESC[src]} | {'/'.join(map(str, nv))} | {len(rows)} | {n_tr} | {n_te} | "
                 f"{len(g_tr | g_te)} | {len(g_tr & g_te)} | {len(units)} | {len(scenes)} |")
        tot["q"] += len(rows); tot["g"] += len(g_tr | g_te); tot["u"] += len(units); tot["s"] += len(scenes)
        tot["tr"] += n_tr; tot["te"] += n_te
    L.append(f"| **total** | | | **{tot['q']}** | {tot['tr']} | {tot['te']} | **{tot['g']}** | | {tot['u']} | {tot['s']} |")
    L.append(f"\nPaper/README: {PAPER_TOTAL_Q:,} questions over {PAPER_TOTAL_GROUPS:,} multi-view groups. Difference: "
             f"{tot['q'] - PAPER_TOTAL_Q:+d} questions, {tot['g'] - PAPER_TOTAL_GROUPS:+d} groups.\n")

    # ---- subtask x source
    L.append("## Questions per sub-task and source (official train + test)\n")
    L.append("| category | sub-task | view-dependency prior | " + " | ".join(SOURCES) + " | total | paper fig. | diff |")
    L.append("|---|---|---|" + "---:|" * (len(SOURCES) + 3))
    cnt = collections.Counter((r["subtask"], r["source"]) for r in inv)
    cat_tot = collections.Counter()
    cat_paper = collections.Counter()
    for st in SUBTASK_ORDER:
        row_tot = sum(cnt[(st, s)] for s in SOURCES)
        cat_tot[CATEGORY[st]] += row_tot
        cat_paper[CATEGORY[st]] += PAPER_SUBTASK_COUNTS[st]
        L.append(f"| {CATEGORY[st]} | {st} | {VIEW_DEP_PRIOR[st]} | " + " | ".join(str(cnt[(st, s)]) for s in SOURCES) +
                 f" | {row_tot} | {PAPER_SUBTASK_COUNTS[st]} | {row_tot - PAPER_SUBTASK_COUNTS[st]:+d} |")
    L.append("| | **total** | | " + " | ".join(str(sum(cnt[(st, s)] for st in SUBTASK_ORDER)) for s in SOURCES) +
             f" | **{sum(cat_tot.values())}** | {sum(cat_paper.values())} | {sum(cat_tot.values()) - sum(cat_paper.values()):+d} |")
    L.append("\n| category | ours | paper fig. | diff |\n|---|---:|---:|---:|")
    for c in ["SU", "OU", "PA", "CD"]:
        L.append(f"| {c} | {cat_tot[c]} | {cat_paper[c]} | {cat_tot[c] - cat_paper[c]:+d} |")
    L.append("")

    # ---- groups per subtask (distinct view groups a sub-task is asked about)
    L.append("## Distinct view groups per sub-task and source\n")
    L.append("| sub-task | " + " | ".join(SOURCES) + " |")
    L.append("|---|" + "---:|" * len(SOURCES))
    gs = collections.defaultdict(set)
    for r in inv:
        gs[(r["subtask"], r["source"])].add(r["group_id"])
    for st in SUBTASK_ORDER:
        L.append(f"| {st} | " + " | ".join(str(len(gs[(st, s)])) for s in SOURCES) + " |")
    L.append("")

    # ---- data quality
    L.append("## Data-quality flags\n")
    n_dup = sum(1 for r in inv if r["exact_duplicate_of"])
    n_conf = sum(1 for r in inv if r["answer_conflict"])
    n_badseq = sum(1 for r in inv if not r["sequence_frame_ok"])
    L.append(f"- exact duplicates (same views, question and options): {n_dup} "
             f"({collections.Counter(r['source'] for r in inv if r['exact_duplicate_of'])})")
    L.append(f"- records whose exact duplicate carries a different answer: {n_conf} "
             f"({collections.Counter(r['source'] for r in inv if r['answer_conflict'])}); excluded from splits")
    L.append(f"- records whose `sequence_frame` does not name the frame (question id instead): {n_badseq} "
             f"({collections.Counter((r['source'], r['official_split']) for r in inv if not r['sequence_frame_ok'])})")
    L.append(f"- questions excluded from our splits (duplicates + conflicts): {sum(1 for r in inv if not r['in_split'])}")
    L.append(f"- answer letter distribution: {dict(sorted(collections.Counter(r['correct_answer'] for r in inv).items()))}")
    L.append(f"- degradation of view groups: {dict(collections.Counter(r['degradation'] for r in {r['group_id']: r for r in inv}.values()))}")
    L.append("")

    # ---- our splits
    L.append(f"## Our group-level split (seed {seed}, 70/15/15 of split units per source)\n")
    L.append("| source | split units | train units | val units | test units | train q | val q | test q |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for src in SOURCES:
        n, a, b, c = per_source[src]
        L.append(f"| {src} | {n} | {a} | {b} | {c} | {split_counts[(src, 'train')]} | {split_counts[(src, 'val')]} | {split_counts[(src, 'test')]} |")
    L.append(f"| **total** | {sum(v[0] for v in per_source.values())} | {sum(v[1] for v in per_source.values())} | "
             f"{sum(v[2] for v in per_source.values())} | {sum(v[3] for v in per_source.values())} | "
             f"{sum(v for k, v in split_counts.items() if k[1]=='train')} | {sum(v for k, v in split_counts.items() if k[1]=='val')} | "
             f"{sum(v for k, v in split_counts.items() if k[1]=='test')} |")
    L.append("\nQuestions per sub-task in our val split (the set E0 measures on):\n")
    L.append("| sub-task | " + " | ".join(SOURCES) + " | total |")
    L.append("|---|" + "---:|" * (len(SOURCES) + 1))
    vc = collections.Counter((r["subtask"], r["source"]) for r in inv if r["in_split"] and r["our_split"] == "val")
    for st in SUBTASK_ORDER:
        L.append(f"| {st} | " + " | ".join(str(vc[(st, s)]) for s in SOURCES) + f" | {sum(vc[(st, s)] for s in SOURCES)} |")
    L.append("")

    # ---- view sizes
    L.append("## View (image) sizes = write size L_v\n")
    have = [v for v in views if v["bytes"] != ""]
    L.append(f"{len(views)} distinct images referenced; {len(have)} present on disk when this summary was generated.\n")
    L.append("| source | images | resolution(s) | format | bytes min | p5 | p50 | mean | p95 | max | group bytes p50 (sum of views) |")
    L.append("|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for src in SOURCES:
        vs = [v for v in have if v["source"] == src]
        if not vs:
            L.append(f"| {src} | 0 | | | | | | | | | |")
            continue
        b = [v["bytes"] for v in vs]
        res = collections.Counter(f"{v['width']}x{v['height']}" for v in vs)
        fmt = collections.Counter(v["format"] for v in vs)
        gsum = collections.defaultdict(int)
        for v in vs:
            gsum[v["group_id"]] += v["bytes"]
        L.append(f"| {src} | {len(vs)} | {', '.join(f'{k} ({n})' for k, n in res.most_common())} | {', '.join(f'{k} ({n})' for k, n in fmt.most_common())} | "
                 f"{min(b):,} | {pct(b, .05):,.0f} | {pct(b, .5):,.0f} | {statistics.mean(b):,.0f} | {pct(b, .95):,.0f} | {max(b):,} | {pct(list(gsum.values()), .5):,.0f} |")
    L.append("")
    out.write_text("\n".join(L), encoding="utf-8")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(DATA / "aircopbench_raw" / "hf"))
    ap.add_argument("--seed", type=int, default=20261106)
    args = ap.parse_args()
    raw = Path(args.raw)

    inv = build_inventory(raw)
    per_source = make_splits(inv, args.seed)
    split_counts = write_splits(inv, DATA / "splits")

    cols = ["question_id", "source", "official_split", "official_file", "official_index", "category", "subtask",
            "question_type_raw", "target_uav", "n_views", "group_id", "split_unit", "scene_id", "degradation",
            "view_dependency_prior", "multi_view_wording", "n_uavs_mentioned", "sequence_frame_raw", "sequence_frame_ok",
            "generation_source", "correct_answer", "n_options", "exact_duplicate_of", "answer_conflict", "our_split",
            "in_split", "views", "question", "options_json"]
    with open(DATA / "inventory.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in inv:
            w.writerow({c: row[c] for c in cols})

    views = build_view_sizes(inv, raw)
    with open(DATA / "view_sizes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "source", "uav", "group_id", "split_unit", "scene_id", "our_split",
                                          "degradation", "bytes", "width", "height", "format", "mode"])
        w.writeheader()
        w.writerows(views)

    write_summary(inv, per_source, split_counts, views, args.seed, DATA / "inventory_summary.md")
    missing = sum(1 for v in views if v["bytes"] == "")
    print(f"inventory: {len(inv)} questions, {len({r['group_id'] for r in inv})} groups, "
          f"{len({r['split_unit'] for r in inv})} split units; views: {len(views)} ({missing} missing on disk)")
    print("splits:", dict(split_counts))


if __name__ == "__main__":
    main()
