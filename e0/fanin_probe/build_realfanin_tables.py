"""Utility tables for the real fan-in anchor: AirCopBench Real2 (MDMT) Scene Comparison, all 83 questions
(train 57 / val 14 / test 12), m = 2 views, both required (r = 2).

GPU part (Qwen3-VL-8B NF4, 448 px, mode P = one chunked prefill per view then the question, option-letter
read-out of eval_views): prompt = probe_aircop.prompt_explicit (explicit multi-view framing, options shuffled
with a permutation seeded by the question_id), configurations none / single:1 / single:2 / all = every subset
of the two views, so no subset is approximated. Views are re-encoded to 448 x 448 JPEG q90 before inference
(build_utility_tables.reencode) and the file size is the write size L_v (view_bytes_448; merged into
results/view_sizes_448.csv). Per-chunk prefill times and vision-encoder times are recorded.

Outputs (e0/results/):
    utility_realfanin.csv           one row per question x configuration, utility_synth_test.csv schema
                                    (scene_id = question_id, target/total empty) + question_id, group_id, source,
                                    task_type, split, perm, answer_orig, pred_orig
    utility_realfanin_sets.csv      every subset (mask 1..3) with u = 0/1, utility_synth_test_sets.csv schema
    utility_realfanin_tasks.csv     one row per question, utility_synth_test_tasks.csv schema
    utility_realfanin_timing.csv    per (question, config, chunk): n_tokens and ms; chunk = UAV1 / UAV2 / question
                                    / encode:UAVk (vision encoder + merger, per view)
    uhat_realfanin_table.csv        scheduler-visible table in the uhat_synth_table.csv schema (level, r, n_req_in,
                                    n_opt_in, all_req_in, n, acc, lo, hi) + holdout_question_id:
                                    LEAVE-ONE-QUESTION-OUT: the rows with holdout_question_id = Q are computed from
                                    the other 82 questions and are the ones to schedule Q with; the rows with
                                    holdout_question_id = POOLED use all 83 (reference only). Header comment line
                                    starts with '#'.

Usage (from e0/):
    .venv\\Scripts\\python.exe fanin_probe\\build_realfanin_tables.py            # GPU + tables
    .venv\\Scripts\\python.exe fanin_probe\\build_realfanin_tables.py --tables-only
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
E0 = HERE.parent
ROOT = E0.parent
RESULTS = E0 / "results"

SPLITS = ROOT / "data" / "splits"
sys.path.insert(0, str(E0))
sys.path.insert(0, str(HERE))
from build_utility_tables import HF_ROOT, SYNTH_FIELDS, open_csv, read_csv, reencode, vstr, wilson, write_rows  # noqa: E402
from probe_aircop import OPTIONS, prompt_explicit  # noqa: E402

TASK_TYPE = "Scene Comparison"
SOURCE = "Real2"
EXTRA_FIELDS = ["question_id", "group_id", "source", "task_type", "split", "perm", "answer_orig", "pred_orig"]
FIELDS = SYNTH_FIELDS + EXTRA_FIELDS
TIMING_FIELDS = ["question_id", "config", "chunk", "n_tokens", "ms"]
CONFIGS = [("none", ()), ("single:1", (1,)), ("single:2", (2,)), ("all", (1, 2))]
OUT = RESULTS / "utility_realfanin.csv"


def load_questions() -> list[dict]:
    qs = []
    for sp in ("train", "val", "test"):
        for line in (SPLITS / f"{sp}.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            if r["task_type"] == TASK_TYPE and r["source"] == SOURCE:
                r["split"] = sp
                qs.append(r)
    assert all(q["n_views"] == 2 for q in qs)
    qs.sort(key=lambda r: (r["group_id"], r["question_id"]))
    return qs


def option_perm(qid: str) -> list[str]:
    """perm[i] = dataset letter shown at presented position i; deterministic per question_id."""
    rng = random.Random(f"{qid}|shuf")
    p = list(OPTIONS)
    rng.shuffle(p)
    return p


# ------------------------------------------------------------------------------------------
def run_gpu(args):
    import torch
    from vlm_common import gpu_mem, load_engine, now
    qs = load_questions()
    if args.limit:
        qs = qs[:args.limit]
    print(f"[realfanin] {len(qs)} questions ({', '.join(f'{sp} {sum(q['split']==sp for q in qs)}' for sp in ('train','val','test'))})")
    sizes = {}
    with (ROOT / "data" / "view_sizes.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            sizes[r["path"]] = int(r["bytes"])
    fh, w, done = open_csv(OUT, FIELDS, ["question_id", "config"])
    tfh, tw, _ = open_csv(RESULTS / "utility_realfanin_timing.csv", TIMING_FIELDS, ["question_id", "config", "chunk"])
    print(f"[realfanin] resume: {len(done)} rows present")
    t0 = now()
    eng = load_engine(args.model)
    print(f"[load] {eng.repo} ({eng.quant}) in {now()-t0:.1f}s; {gpu_mem()}")
    (RESULTS / "utility_realfanin.meta.json").write_text(json.dumps(dict(
        model=eng.describe(), res=args.res, jpeg_quality=args.jpeg_quality, task_type=TASK_TYPE, source=SOURCE,
        splits=["train", "val", "test"], n_questions=len(qs), mode="P", prompt="probe_aircop.prompt_explicit",
        option_perm="random.Random(f'{question_id}|shuf').shuffle(['A','B','C','D'])",
        configs=[c for c, _ in CONFIGS], readout="restricted softmax over option letters (eval_views)"), indent=2))
    size_rows = {}
    t_start = time.perf_counter()
    n_probe = 0
    for qi, q in enumerate(qs):
        todo = [(c, idx) for c, idx in CONFIGS if (q["question_id"], c) not in done]
        if not todo:
            continue
        imgs, b448, feats, enc_ms = [], [], [], []
        for p in q["views"]:
            img, nbytes = reencode(HF_ROOT / p, args.res, args.jpeg_quality)
            imgs.append(img)
            b448.append(nbytes)
            size_rows[p] = (sizes.get(p, ""), nbytes)
            t1 = now()
            feats.append(eng.encode(img, args.res))
            enc_ms.append(1e3 * (now() - t1))
        perm = option_perm(q["question_id"])
        ans_shown = OPTIONS[perm.index(q["answer"])]
        base = {"scene_id": q["question_id"], "m": 2, "r": 2, "required": "1|2", "target": "", "total": "",
                "answer": ans_shown, "view_bytes_448": vstr(b448), "jpeg_quality": args.jpeg_quality,
                "question_id": q["question_id"], "group_id": q["group_id"], "source": q["source"],
                "task_type": q["task_type"], "split": q["split"], "perm": "".join(perm), "answer_orig": q["answer"]}
        for c, idx in todo:
            labels = [f"UAV{i}" for i in idx]
            fs = [feats[i - 1] for i in idx]
            segs = eng.build_segments(labels, fs, prompt_explicit(q, perm, idx))
            state = eng.new_cache()
            n_tok, ms_total = 0, 0.0
            with torch.no_grad():
                for s in segs:
                    t1 = now()
                    last = eng.prefill(state, s)
                    ms = 1e3 * (now() - t1)
                    ms_total += ms
                    n_tok += s.length
                    tw.writerow(dict(question_id=q["question_id"], config=c, chunk=s.name, n_tokens=s.length, ms=f"{ms:.1f}"))
            probe = eng.option_probs(last, OPTIONS)
            del state
            for i in idx:
                tw.writerow(dict(question_id=q["question_id"], config=c, chunk=f"encode:UAV{i}", n_tokens=feats[i - 1].n_tokens,
                                 ms=f"{enc_ms[i - 1]:.1f}"))
            pr = probe["prob_restricted"]
            pred = probe["argmax"]
            pred_orig = perm[OPTIONS.index(pred)]
            k = len(idx)
            w.writerow(dict(base, config=c, k=k, views_used=vstr(idx), n_req_in=k, n_opt_in=0, all_req_in=int(k == 2),
                            pred=pred, correct=int(pred_orig == q["answer"]), pred_orig=pred_orig,
                            pA=f"{pr['A']:.6f}", pB=f"{pr['B']:.6f}", pC=f"{pr['C']:.6f}", pD=f"{pr['D']:.6f}",
                            p_max=f"{max(pr.values()):.6f}", mass_on_options=f"{probe['mass_on_options']:.6f}",
                            n_tokens=n_tok, ms=f"{ms_total:.1f}"))
            n_probe += 1
        fh.flush()
        tfh.flush()
        if (qi + 1) % 20 == 0 or qi == len(qs) - 1:
            el = time.perf_counter() - t_start
            print(f"[realfanin {qi+1}/{len(qs)}] {n_probe} probes, {el/60:.1f} min, max_alloc {torch.cuda.max_memory_allocated()/2**30:.2f} GiB",
                  flush=True)
    fh.close()
    tfh.close()
    # merge the 448-px sizes into the shared size table
    sp = RESULTS / "view_sizes_448.csv"
    existing = {}
    if sp.exists():
        for r in read_csv(sp):
            existing[r["path"]] = (r["bytes_orig"], int(r["bytes_448"]))
    existing.update(size_rows)
    with sp.open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["path", "bytes_orig", "bytes_448", "res", "jpeg_quality"])
        for p in sorted(existing):
            wr.writerow([p, existing[p][0], existing[p][1], args.res, args.jpeg_quality])
    print(f"[realfanin] done: {OUT}; {len(size_rows)} view sizes merged into {sp.name}")


# ------------------------------------------------------------------------------------------
def uhat_rows(rows: list[dict], holdout: str) -> list[dict]:
    """uhat_synth_table.csv levels for m = 2, r = 2 (no optional views): r_nreq_nopt == r_nreq, plus all_req_in."""
    grp = defaultdict(list)
    for r in rows:
        k = int(r["k"])
        c = int(r["correct"])
        grp[("r_nreq_nopt", 2, k, 0)].append(c)
        grp[("r_nreq", 2, k, -1)].append(c)
        grp[("all_req_in", -1, -1, -2 if k == 2 else -1)].append(c)
    out = []
    for (level, r_, nri, noi), v in sorted(grp.items(), key=lambda x: (x[0][0], x[0][2], x[0][3])):
        lo, hi = wilson(sum(v), len(v))
        out.append(dict(holdout_question_id=holdout, level=level, r=r_, n_req_in=nri, n_opt_in=noi,
                        all_req_in=("" if level != "all_req_in" else int(noi == -2)), n=len(v),
                        acc=f"{sum(v)/len(v):.4f}", lo=f"{lo:.4f}", hi=f"{hi:.4f}"))
    return out


def build_tables():
    rows = read_csv(OUT)
    by_q = defaultdict(dict)
    for r in rows:
        by_q[r["question_id"]][r["views_used"]] = r
    set_rows, task_rows = [], []
    for qid, cfgs in sorted(by_q.items()):
        if any(v not in cfgs for v in ("", "1", "2", "1|2")):
            print(f"[tables] incomplete question {qid}, skipped")
            continue
        a = cfgs["1|2"]
        for mask, idx in ((1, (1,)), (2, (2,)), (3, (1, 2))):
            key = vstr(idx)
            set_rows.append(dict(scene_id=qid, m=2, r=2, required="1|2", mask=mask, views=key, k=len(idx), n_req_in=len(idx),
                                 n_opt_in=0, all_req_in=int(len(idx) == 2), u=int(cfgs[key]["correct"]), approximated=0,
                                 src_config=cfgs[key]["config"]))
        task_rows.append(dict(scene_id=qid, m=2, r=2, required="1|2", target="", total="", view_bytes_448=a["view_bytes_448"],
                              jpeg_quality=a["jpeg_quality"], acc_none=int(cfgs[""]["correct"]), acc_required=int(a["correct"]),
                              acc_all=int(a["correct"]), question_id=qid, group_id=a["group_id"], split=a["split"]))
    write_rows(RESULTS / "utility_realfanin_sets.csv",
               ["scene_id", "m", "r", "required", "mask", "views", "k", "n_req_in", "n_opt_in", "all_req_in", "u", "approximated",
                "src_config"], set_rows)
    write_rows(RESULTS / "utility_realfanin_tasks.csv",
               ["scene_id", "m", "r", "required", "target", "total", "view_bytes_448", "jpeg_quality", "acc_none", "acc_required",
                "acc_all", "question_id", "group_id", "split"], task_rows)
    print(f"[tables] {len(task_rows)} questions, {len(set_rows)} subsets (all evaluated, none approximated)")

    # leave-one-question-out uhat + pooled reference
    complete = {t["question_id"] for t in task_rows}
    rows = [r for r in rows if r["question_id"] in complete and int(r["k"]) > 0 or (r["question_id"] in complete and int(r["k"]) == 0)]
    urows = []
    for qid in sorted(complete):
        urows += uhat_rows([r for r in rows if r["question_id"] != qid], qid)
    pooled = uhat_rows(rows, "POOLED")
    urows += pooled
    up = RESULTS / "uhat_realfanin_table.csv"
    with up.open("w", encoding="utf-8", newline="") as f:
        f.write("# LEAVE-ONE-QUESTION-OUT scheduler-visible utility table for the real fan-in anchor (Real2 Scene Comparison, "
                "m=2, r=2). Rows with holdout_question_id = Q are computed from the other questions only and are the table "
                "to schedule Q with (its own label never enters). holdout_question_id = POOLED uses all questions (reference). "
                "k = n_req_in (no optional views); k = 0 rows give u(empty set). lo/hi = Wilson 95 %. Readers must skip this line.\n")
        wr = csv.DictWriter(f, fieldnames=["holdout_question_id", "level", "r", "n_req_in", "n_opt_in", "all_req_in", "n", "acc", "lo", "hi"])
        wr.writeheader()
        wr.writerows(urows)
    print(f"[tables] {up.name}: {len(urows)} rows ({len(complete)} hold-outs x {len(pooled)} + pooled)")
    print("pooled (level r_nreq_nopt):")
    for r in pooled:
        if r["level"] == "r_nreq_nopt":
            print(f"    k={r['n_req_in']}  n={r['n']:4d}  acc={r['acc']}  [{r['lo']}, {r['hi']}]")
    loo = [r for r in urows if r["holdout_question_id"] != "POOLED" and r["level"] == "r_nreq_nopt"]
    for k in (0, 1, 2):
        v = [float(r["acc"]) for r in loo if int(r["n_req_in"]) == k]
        print(f"    LOO k={k}: acc range {min(v):.4f}-{max(v):.4f}")
    # timing summary
    tp = RESULTS / "utility_realfanin_timing.csv"
    if tp.exists():
        import statistics
        t = defaultdict(list)
        for r in read_csv(tp):
            if r["question_id"] not in complete:
                continue
            kind = "encode" if r["chunk"].startswith("encode") else ("question" if r["chunk"] == "question" else "view")
            t[(kind, r["config"] if kind != "encode" else "any")].append(float(r["ms"]))
        print("timing (ms, median / p90):")
        for key, v in sorted(t.items()):
            v.sort()
            print(f"    {key[0]:8s} {key[1]:9s} n={len(v):4d}  {statistics.median(v):6.1f} / {v[int(0.9*len(v))-1]:6.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3vl8b-nf4")
    ap.add_argument("--res", type=int, default=448)
    ap.add_argument("--jpeg-quality", type=int, default=90)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tables-only", action="store_true")
    args = ap.parse_args()
    if not args.tables_only:
        run_gpu(args)
    build_tables()


if __name__ == "__main__":
    main()
