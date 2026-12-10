"""Option-order-robust utility tables for the real fan-in anchor (Real2 Scene Comparison, 83 questions, m = 2, r = 2).

Why: the 8B's answers on these questions depend on the order of the options (README_utility_tables.md, caveat), so
a single shuffle gives noisy 0/1 utilities. Here every question x configuration is evaluated under the 4 cyclic
rotations of its base shuffle (option_perm in build_realfanin_tables.py), so the correct option appears at each of
the 4 positions exactly once and any position prior cancels. The per-question utility is the mean correctness over
the 4 rotations (u in {0, .25, .5, .75, 1}).

Same model, resolution, JPEG re-encode, mode-P chunked prefill, prompt (prompt_explicit) and read-out as
build_realfanin_tables.py. The original single-shuffle files are left untouched.

Outputs (e0/results/):
    utility_realfanin_perm4_raw.csv       one row per question x config x rotation (0/1 correct, probabilities)
    utility_realfanin_perm4_sets.csv      utility_synth_test_sets.csv schema, u = mean over rotations (float)
    utility_realfanin_perm4_tasks.csv     utility_synth_test_tasks.csv schema, acc_* = mean over rotations
    uhat_realfanin_perm4_table.csv        leave-one-question-out scheduler table (same schema as uhat_realfanin_table.csv),
                                          acc = mean of per-question rotation-averaged correctness; lo/hi = Wilson
                                          on the 4n underlying probes (conservative for clustering: see summary CIs)
    utility_realfanin_perm4_summary.csv   paired effects with question-level bootstrap CIs

Usage (from e0/):
    .venv\\Scripts\\python.exe fanin_probe\\build_realfanin_perm4.py
    .venv\\Scripts\\python.exe fanin_probe\\build_realfanin_perm4.py --tables-only
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
E0 = HERE.parent
ROOT = E0.parent
RESULTS = E0 / "results"

sys.path.insert(0, str(E0))
sys.path.insert(0, str(HERE))
from build_utility_tables import HF_ROOT, open_csv, read_csv, reencode, vstr, wilson, write_rows  # noqa: E402
from probe_aircop import OPTIONS, prompt_explicit  # noqa: E402
from build_realfanin_tables import CONFIGS, load_questions, option_perm  # noqa: E402

RAW = RESULTS / "utility_realfanin_perm4_raw.csv"
RAW_FIELDS = ["question_id", "group_id", "split", "config", "views_used", "k", "rot", "perm", "answer_orig", "answer_shown",
              "pred", "pred_orig", "correct", "pA", "pB", "pC", "pD", "view_bytes_448"]


def rotations(qid: str) -> list[list[str]]:
    base = option_perm(qid)
    return [base[r:] + base[:r] for r in range(4)]


def run_gpu(args):
    import torch
    from vlm_common import gpu_mem, load_engine, now
    qs = load_questions()
    if args.limit:
        qs = qs[:args.limit]
    fh, w, done = open_csv(RAW, RAW_FIELDS, ["question_id", "config", "rot"])
    print(f"[perm4] {len(qs)} questions; resume: {len(done)} rows present", flush=True)
    t0 = now()
    eng = load_engine(args.model)
    print(f"[load] {eng.repo} ({eng.quant}) in {now()-t0:.1f}s; {gpu_mem()}", flush=True)
    t_start = time.perf_counter()
    n_probe = 0
    for qi, q in enumerate(qs):
        perms = rotations(q["question_id"])
        todo = [(c, idx, r) for c, idx in CONFIGS for r in range(4) if (q["question_id"], c, str(r)) not in done]
        if not todo:
            continue
        feats, b448 = [], []
        for p in q["views"]:
            img, nbytes = reencode(HF_ROOT / p, args.res, args.jpeg_quality)
            b448.append(nbytes)
            feats.append(eng.encode(img, args.res))
        for c, idx, r in todo:
            perm = perms[r]
            labels = [f"UAV{i}" for i in idx]
            fs = [feats[i - 1] for i in idx]
            segs = eng.build_segments(labels, fs, prompt_explicit(q, perm, idx))
            state = eng.new_cache()
            with torch.no_grad():
                for s in segs:
                    last = eng.prefill(state, s)
            probe = eng.option_probs(last, OPTIONS)
            del state
            pr = probe["prob_restricted"]
            pred = probe["argmax"]
            pred_orig = perm[OPTIONS.index(pred)]
            w.writerow(dict(question_id=q["question_id"], group_id=q["group_id"], split=q["split"], config=c,
                            views_used=vstr(idx), k=len(idx), rot=r, perm="".join(perm), answer_orig=q["answer"],
                            answer_shown=OPTIONS[perm.index(q["answer"])], pred=pred, pred_orig=pred_orig,
                            correct=int(pred_orig == q["answer"]), pA=f"{pr['A']:.6f}", pB=f"{pr['B']:.6f}",
                            pC=f"{pr['C']:.6f}", pD=f"{pr['D']:.6f}", view_bytes_448=vstr(b448)))
            n_probe += 1
        fh.flush()
        if (qi + 1) % 20 == 0 or qi == len(qs) - 1:
            el = time.perf_counter() - t_start
            print(f"[perm4 {qi+1}/{len(qs)}] {n_probe} probes, {el/60:.1f} min, max_alloc "
                  f"{torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True)
    fh.close()


def boot_ci(diffs: list[float], B: int = 4000, seed: int = 20261108) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return means[int(0.025 * B)], means[int(0.975 * B) - 1]


def build_tables():
    raw = read_csv(RAW)
    by_q = defaultdict(lambda: defaultdict(list))
    meta = {}
    for r in raw:
        by_q[r["question_id"]][r["views_used"]].append(int(r["correct"]))
        meta[r["question_id"]] = r
    complete = sorted(q for q, d in by_q.items() if all(len(d.get(v, [])) == 4 for v in ("", "1", "2", "1|2")))
    print(f"[tables] {len(complete)} complete questions (4 configs x 4 rotations)")
    U = {q: {v: sum(by_q[q][v]) / 4 for v in ("", "1", "2", "1|2")} for q in complete}

    set_rows, task_rows = [], []
    for q in complete:
        for mask, idx in ((1, (1,)), (2, (2,)), (3, (1, 2))):
            key = vstr(idx)
            set_rows.append(dict(scene_id=q, m=2, r=2, required="1|2", mask=mask, views=key, k=len(idx), n_req_in=len(idx),
                                 n_opt_in=0, all_req_in=int(len(idx) == 2), u=f"{U[q][key]:.4f}", approximated=0,
                                 src_config={"1": "single:1", "2": "single:2", "1|2": "all"}[key]))
        task_rows.append(dict(scene_id=q, m=2, r=2, required="1|2", target="", total="",
                              view_bytes_448=meta[q]["view_bytes_448"], jpeg_quality=90, acc_none=f"{U[q]['']:.4f}",
                              acc_required=f"{U[q]['1|2']:.4f}", acc_all=f"{U[q]['1|2']:.4f}", question_id=q,
                              group_id=meta[q]["group_id"], split=meta[q]["split"]))
    write_rows(RESULTS / "utility_realfanin_perm4_sets.csv",
               ["scene_id", "m", "r", "required", "mask", "views", "k", "n_req_in", "n_opt_in", "all_req_in", "u",
                "approximated", "src_config"], set_rows)
    write_rows(RESULTS / "utility_realfanin_perm4_tasks.csv",
               ["scene_id", "m", "r", "required", "target", "total", "view_bytes_448", "jpeg_quality", "acc_none",
                "acc_required", "acc_all", "question_id", "group_id", "split"], task_rows)

    def uhat(qs: list[str], holdout: str) -> list[dict]:
        out = []
        for k, keys in ((0, ("",)), (1, ("1", "2")), (2, ("1|2",))):
            vals = [U[q][v] for q in qs for v in keys]
            probes = [c for q in qs for v in keys for c in by_q[q][v]]
            lo, hi = wilson(sum(probes), len(probes))
            acc = sum(vals) / len(vals)
            for level, noi in (("r_nreq_nopt", 0), ("r_nreq", -1)):
                out.append(dict(holdout_question_id=holdout, level=level, r=2, n_req_in=k, n_opt_in=noi, all_req_in="",
                                n=len(vals), acc=f"{acc:.4f}", lo=f"{lo:.4f}", hi=f"{hi:.4f}"))
        a_in = [U[q]["1|2"] for q in qs]
        a_out = [U[q][v] for q in qs for v in ("", "1", "2")]
        for noi, vals in ((-2, a_in), (-1, a_out)):
            n4 = 4 * len(vals)
            lo, hi = wilson(round(sum(vals) * 4), n4)
            out.append(dict(holdout_question_id=holdout, level="all_req_in", r=-1, n_req_in=-1, n_opt_in=noi,
                            all_req_in=int(noi == -2), n=len(vals), acc=f"{sum(vals)/len(vals):.4f}", lo=f"{lo:.4f}",
                            hi=f"{hi:.4f}"))
        return out

    urows = []
    for q in complete:
        urows += uhat([x for x in complete if x != q], q)
    pooled = uhat(complete, "POOLED")
    urows += pooled
    up = RESULTS / "uhat_realfanin_perm4_table.csv"
    with up.open("w", encoding="utf-8", newline="") as f:
        f.write("# LEAVE-ONE-QUESTION-OUT scheduler-visible utility table for the real fan-in anchor (Real2 Scene Comparison, "
                "m=2, r=2), OPTION-ORDER ROBUST: each question x subset averaged over the 4 cyclic rotations of its option "
                "shuffle. Rows with holdout_question_id = Q exclude Q. POOLED = all questions (reference). lo/hi = Wilson "
                "95 % on the underlying probes. Readers must skip this line.\n")
        wr = csv.DictWriter(f, fieldnames=["holdout_question_id", "level", "r", "n_req_in", "n_opt_in", "all_req_in", "n",
                                           "acc", "lo", "hi"])
        wr.writeheader()
        wr.writerows(urows)

    # paired effects, question-level bootstrap
    def eff(name, a, b):
        d = [U[q][a] - U[q][b] for q in complete]
        lo, hi = boot_ci(d)
        return dict(effect=name, n=len(d), mean=f"{100*sum(d)/len(d):+.1f}", lo=f"{100*lo:+.1f}", hi=f"{100*hi:+.1f}")
    summ = [dict(effect=f"acc[{v or 'none'}]", n=len(complete),
                 mean=f"{100*sum(U[q][v] for q in complete)/len(complete):.1f}", lo="", hi="")
            for v in ("", "1", "2", "1|2")]
    summ += [eff("all - none", "1|2", ""), eff("drop UAV1 = all - single:2", "1|2", "2"),
             eff("drop UAV2 = all - single:1", "1|2", "1")]
    d_mean = [U[q]["1|2"] - (U[q]["1"] + U[q]["2"]) / 2 for q in complete]
    lo, hi = boot_ci(d_mean)
    summ.append(dict(effect="all - mean single", n=len(complete), mean=f"{100*sum(d_mean)/len(d_mean):+.1f}",
                     lo=f"{100*lo:+.1f}", hi=f"{100*hi:+.1f}"))
    d_min = [U[q]["1|2"] - max(U[q]["1"], U[q]["2"]) for q in complete]
    lo, hi = boot_ci(d_min)
    summ.append(dict(effect="all - best single (per question)", n=len(complete), mean=f"{100*sum(d_min)/len(d_min):+.1f}",
                     lo=f"{100*lo:+.1f}", hi=f"{100*hi:+.1f}"))
    # position prior check: accuracy by position of the correct option
    pos = defaultdict(list)
    for r in raw:
        if r["question_id"] in complete:
            pos[(r["views_used"], r["answer_shown"])].append(int(r["correct"]))
    for v in ("", "1|2"):
        for L in OPTIONS:
            x = pos[(v, L)]
            summ.append(dict(effect=f"acc[{v or 'none'}] | correct at {L}", n=len(x), mean=f"{100*sum(x)/len(x):.1f}",
                             lo="", hi=""))
    write_rows(RESULTS / "utility_realfanin_perm4_summary.csv", ["effect", "n", "mean", "lo", "hi"], summ)
    for s in summ:
        print(f"    {s['effect']:38s} n={s['n']:>4}  {s['mean']:>6}  [{s['lo']}, {s['hi']}]")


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
