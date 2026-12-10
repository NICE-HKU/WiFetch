"""E0 workload measurement on AirCopBench: accuracy vs. committed views, view ablations, commit order.

Two sub-tasks (``--task``):

* ``views`` (default): for every sampled question, prefill *once per view subset* in **mode E**
  (all selected view segments + question merged into one segment, ``merge_segments``) and read the
  answer from the option-letter logits (``option_probs``, argmax of the restricted softmax; no
  generation, no parsing, no random fallback). Subsets per question with m views:

      none              zero views (question text only)              -> u(empty) lower bound
      all               all m views in canonical UAV order
      single:k          only view k                                  (k = 1..m)
      drop:k            all views except k                           (m >= 3)
      prefix:k          views 1..k                                   (m >= 4, 2 <= k <= m-1)
      rand:k:i          i-th random subset of size k                 (m >= 5, 2 <= k <= m-2, i = 1,2)

  For m = 2, ``drop:k`` coincides with ``single:(3-k)`` and is not recomputed; for m = 3,
  ``prefix:2`` coincides with ``drop:3``. The analysis (``analyze_views.py``) derives the
  per-k accuracy from every subset of size k.

* ``order``: for questions with exactly 3 views, **mode P** (one chunked prefill per view through
  ``vlm_common``'s incremental path, then the question chunk) in canonical UAV order and in
  ``--n-perm`` random non-identity permutations of the commit order.

Prompt (official AirCopBench format + explicit target UAV + per-view labels so that a subset is
still attributable to UAVs):

    Image from UAV1:<image>\nImage from UAV2:<image>\n ...
    The question is about UAV2.          (only if the record names a target UAV)
    <question>\nA. ..\nB. ..\nC. ..\nD. ..\nAnswer with the option's letter from the given choices directly.

Sampling: per task type at most ``--cap`` questions; the small view-count groups (m = 2, 5, 6)
are kept entirely and the remainder is filled from the largest group (m = 3) so that every m has
as many questions as the split allows. Seeded (``--seed``), group-sorted so that a group's images
are encoded once.

Output: one CSV row per (question, config) with the four restricted option probabilities, the
full-vocabulary mass on the four letters, the prediction and the prefill wall time. Resumable:
existing (question_id, config) rows are skipped.

Usage (from e0/):
    .venv\\Scripts\\python.exe eval_views.py --model qwen3vl8b-nf4 --split val --cap 150
    .venv\\Scripts\\python.exe eval_views.py --model qwen3vl8b-nf4 --split train --total-cap 600 --out results/views_train.csv
    .venv\\Scripts\\python.exe eval_views.py --model qwen3vl8b-nf4 --split val --cap 150 --task order --out results/order_val.csv
    .venv\\Scripts\\python.exe eval_views.py --model qwen3vl2b --split val --cap 150 --configs none,all,single --out results/views_val_2b.csv
"""
from __future__ import annotations

import os

import argparse
import csv
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vlm_common import E0, MODEL_SPECS, Segment, gpu_mem, load_engine, merge_segments, now  # noqa: E402

ROOT = E0.parent
HF_ROOT = Path(os.environ.get("WIFETCH_IMAGES", ROOT / "data" / "aircopbench_raw" / "hf"))
SPLITS = ROOT / "data" / "splits"
OPTIONS = ["A", "B", "C", "D"]
INSTRUCTION = "Answer with the option's letter from the given choices directly."

FIELDS = ["question_id", "source", "task_category", "task_type", "view_dependency_prior", "n_views", "target_uav",
          "group_id", "config", "k", "views_used", "answer", "pred", "correct",
          "pA", "pB", "pC", "pD", "p_max", "mass_on_options", "n_tokens", "ms"]


# ------------------------------------------------------------------------------------------
# sampling
# ------------------------------------------------------------------------------------------
def load_split(split: str) -> list[dict]:
    rows = [json.loads(l) for l in (SPLITS / f"{split}.jsonl").open(encoding="utf-8")]
    for r in rows:
        r["views"] = list(r["views"])
    return rows


def sample_questions(rows: list[dict], cap: int | None, total_cap: int | None, seed: int,
                     only_n_views: int | None = None, types: list[str] | None = None) -> list[dict]:
    """Per task type: keep every question of the minority view-count groups, fill from the largest."""
    if only_n_views is not None:
        rows = [r for r in rows if r["n_views"] == only_n_views]
    if types:
        rows = [r for r in rows if r["task_type"] in types]
    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_type[r["task_type"]].append(r)
    n_types = len(by_type)
    per_type_cap = cap
    if total_cap is not None:
        per_type_cap = min(cap or 10**9, max(1, total_cap // n_types))
    rng = random.Random(seed)
    out = []
    for t in sorted(by_type):
        qs = by_type[t]
        if per_type_cap is None or len(qs) <= per_type_cap:
            out.extend(qs)
            continue
        by_m: dict[int, list[dict]] = defaultdict(list)
        for q in qs:
            by_m[q["n_views"]].append(q)
        # smallest view-count groups first; each group gets min(len, remaining budget / remaining groups)
        groups = sorted(by_m.values(), key=len)
        budget = per_type_cap
        chosen = []
        for i, g in enumerate(groups):
            share = budget // (len(groups) - i)
            take = min(len(g), share)
            g = g[:]
            rng.shuffle(g)
            chosen.extend(g[:take])
            budget -= take
        out.extend(chosen)
    # group-sorted so that a group's images are encoded once
    out.sort(key=lambda r: (r["group_id"], r["question_id"]))
    return out


# ------------------------------------------------------------------------------------------
# configs
# ------------------------------------------------------------------------------------------
def configs_for(m: int, qid: str, families: set[str] | None = None) -> list[tuple[str, tuple[int, ...]]]:
    """Return [(config_name, 1-based view indices in canonical order)]."""
    full = tuple(range(1, m + 1))
    cfgs: list[tuple[str, tuple[int, ...]]] = [("none", ()), ("all", full)]
    cfgs += [(f"single:{k}", (k,)) for k in full]
    if m >= 3:
        cfgs += [(f"drop:{k}", tuple(v for v in full if v != k)) for k in full]
    if m >= 4:
        cfgs += [(f"prefix:{k}", tuple(range(1, k + 1))) for k in range(2, m)]
    if m >= 5:
        rng = random.Random(f"{qid}|rand")
        seen = {c[1] for c in cfgs}
        for k in range(2, m - 1):
            tries = 0
            i = 0
            while i < 2 and tries < 50:
                tries += 1
                s = tuple(sorted(rng.sample(full, k)))
                if s in seen:
                    continue
                seen.add(s)
                i += 1
                cfgs.append((f"rand:{k}:{i}", s))
    if families:
        cfgs = [c for c in cfgs if c[0].split(":")[0] in families]
    return cfgs


# ------------------------------------------------------------------------------------------
# prompt
# ------------------------------------------------------------------------------------------
def question_text(q: dict) -> str:
    opts = q["options"]
    body = q["question"].strip() + "\n" + "\n".join(f"{o}. {opts[o]}" for o in OPTIONS) + "\n" + INSTRUCTION
    t = q.get("target_uav")
    if t and t.startswith("UAV") and t[3:].isdigit():
        body = f"The question is about {t}.\n" + body
    return body


class Evaluator:
    def __init__(self, eng, res: int):
        self.eng = eng
        self.res = res
        self._cache: dict[str, object] = {}
        self._cache_group = None

    def features(self, q: dict) -> list:
        if q["group_id"] != self._cache_group:
            self._cache.clear()
            self._cache_group = q["group_id"]
        feats = []
        for p in q["views"]:
            if p not in self._cache:
                img = Image.open(HF_ROOT / p)
                self._cache[p] = self.eng.encode(img, self.res)
            feats.append(self._cache[p])
        return feats

    @torch.no_grad()
    def probe_subset(self, q: dict, feats: list, idx: tuple[int, ...], mode: str = "E") -> tuple[dict, int, float]:
        """idx: 1-based view indices in the order they are committed. Returns (probe, n_tokens, ms)."""
        labels = [f"UAV{i}" for i in idx]
        fs = [feats[i - 1] for i in idx]
        segs = self.eng.build_segments(labels, fs, question_text(q))
        state = self.eng.new_cache()
        t0 = now()
        if mode == "E":
            seg = merge_segments(segs)
            last = self.eng.prefill(state, seg)
            n_tok = seg.length
        else:  # mode P: one chunk per view, then the question chunk
            n_tok = 0
            for s in segs:
                last = self.eng.prefill(state, s)
                n_tok += s.length
        ms = 1e3 * (now() - t0)
        probe = self.eng.option_probs(last, OPTIONS)
        del state
        return probe, n_tok, ms


def row_for(q: dict, config: str, idx: tuple[int, ...], probe: dict, n_tok: int, ms: float) -> dict:
    pr = probe["prob_restricted"]
    pred = probe["argmax"]
    return {
        "question_id": q["question_id"], "source": q["source"], "task_category": q["task_category"],
        "task_type": q["task_type"], "view_dependency_prior": q["view_dependency_prior"], "n_views": q["n_views"],
        "target_uav": q.get("target_uav") or "", "group_id": q["group_id"],
        "config": config, "k": len(idx), "views_used": "|".join(str(i) for i in idx),
        "answer": q["answer"], "pred": pred, "correct": int(pred == q["answer"]),
        "pA": f"{pr['A']:.6f}", "pB": f"{pr['B']:.6f}", "pC": f"{pr['C']:.6f}", "pD": f"{pr['D']:.6f}",
        "p_max": f"{max(pr.values()):.6f}", "mass_on_options": f"{probe['mass_on_options']:.6f}",
        "n_tokens": n_tok, "ms": f"{ms:.1f}",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3vl8b-nf4", choices=list(MODEL_SPECS))
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--task", default="views", choices=["views", "order"])
    ap.add_argument("--res", type=int, default=448)
    ap.add_argument("--cap", type=int, default=150, help="max questions per task type")
    ap.add_argument("--total-cap", type=int, default=None, help="max questions in total (split evenly over types)")
    ap.add_argument("--seed", type=int, default=20261106)
    ap.add_argument("--configs", default=None, help="comma list of config families, e.g. none,all,single")
    ap.add_argument("--types", default=None, help="comma list of task types to restrict to")
    ap.add_argument("--n-perm", type=int, default=1, help="order task: random permutations per question")
    ap.add_argument("--limit", type=int, default=None, help="debug: stop after N questions")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out = Path(args.out) if args.out else E0 / "results" / f"{args.task}_{args.split}.csv"
    if not out.is_absolute():
        out = E0 / out
    out.parent.mkdir(parents=True, exist_ok=True)
    families = set(args.configs.split(",")) if args.configs else None
    types = args.types.split(",") if args.types else None

    rows = load_split(args.split)
    qs = sample_questions(rows, args.cap, args.total_cap, args.seed,
                          only_n_views=3 if args.task == "order" else None, types=types)
    if args.limit:
        qs = qs[:args.limit]
    counts = defaultdict(int)
    for q in qs:
        counts[(q["task_type"], q["n_views"])] += 1
    print(f"[sample] {len(qs)} questions from {args.split}; per (type, m):")
    for k in sorted(counts):
        print(f"    {k[0]:22s} m={k[1]}  n={counts[k]}")

    # resume key includes group_id: a few question_ids are not unique within a split (same id, different group)
    done: set[tuple[str, str, str]] = set()
    if out.exists():
        with out.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                done.add((r["question_id"], r["group_id"], r["config"]))
        print(f"[resume] {len(done)} (question, config) rows already in {out}")

    t0 = now()
    eng = load_engine(args.model)
    print(f"[load] {eng.repo} ({eng.quant}) in {now()-t0:.1f}s; {gpu_mem()}")
    ev = Evaluator(eng, args.res)

    meta = {"model": eng.describe(), "res": args.res, "split": args.split, "task": args.task, "cap": args.cap,
            "total_cap": args.total_cap, "seed": args.seed, "configs": args.configs, "n_questions": len(qs),
            "n_perm": args.n_perm, "instruction": INSTRUCTION, "sample_counts": {f"{k[0]}|m={k[1]}": v for k, v in counts.items()}}
    meta_path = out.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2))

    new_file = not out.exists() or out.stat().st_size == 0
    fh = out.open("a", encoding="utf-8", newline="")
    writer = csv.DictWriter(fh, fieldnames=FIELDS + (["perm"] if args.task == "order" else []))
    if new_file:
        writer.writeheader()

    t_start = time.perf_counter()
    n_probe = 0
    for qi, q in enumerate(qs):
        m = q["n_views"]
        if args.task == "views":
            cfgs = configs_for(m, q["question_id"], families)
            todo = [(c, idx) for c, idx in cfgs if (q["question_id"], q["group_id"], c) not in done]
            if not todo:
                continue
            feats = ev.features(q)
            for c, idx in todo:
                probe, n_tok, ms = ev.probe_subset(q, feats, idx, mode="E")
                writer.writerow(row_for(q, c, idx, probe, n_tok, ms))
                n_probe += 1
        else:
            rng = random.Random(f"{q['question_id']}|perm|{args.seed}")
            canon = tuple(range(1, m + 1))
            perms = [("canonical", canon)]
            seen = {canon}
            for i in range(args.n_perm):
                p = canon
                while p in seen:
                    p = tuple(rng.sample(canon, m))
                seen.add(p)
                perms.append((f"random:{i+1}", p))
            todo = [(c, p) for c, p in perms if (q["question_id"], q["group_id"], c) not in done]
            if not todo:
                continue
            feats = ev.features(q)
            for c, p in todo:
                probe, n_tok, ms = ev.probe_subset(q, feats, p, mode="P")
                r = row_for(q, c, p, probe, n_tok, ms)
                r["perm"] = "|".join(str(i) for i in p)
                writer.writerow(r)
                n_probe += 1
        fh.flush()
        if (qi + 1) % 25 == 0 or qi == len(qs) - 1:
            el = time.perf_counter() - t_start
            print(f"[{qi+1}/{len(qs)}] {n_probe} probes, {el/60:.1f} min, "
                  f"{el/max(1,n_probe)*1e3:.0f} ms/probe, max_alloc {torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True)
    fh.close()
    print(f"[done] wrote {out}; {gpu_mem()}")


if __name__ == "__main__":
    main()
