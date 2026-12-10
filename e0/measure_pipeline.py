"""E0 latency / memory measurement of the progressive multi-view VQA pipeline.

For every candidate model and every fixed input resolution (all views resized to res x res):

mode P (progressive): for j = 1..V the view j is encoded (vision tower, e_j) and immediately
    prefilled into the shared KV cache behind the label "Image from UAV-j:" (p_j); g_j = e_j + p_j.
    At answer time only the question is prefilled (q) and a short answer is decoded (d):
    h_P = q + d.
mode E (encode-only): all views are encoded at write time; at answer time the first S views
    (canonical order) and the question are prefilled in ONE forward and the answer is decoded:
    h_E(S) = prefill(S views + question) + d,  for S in --sizes (default 1 2 3 5 6).

Also records: visual tokens per view, encoder-feature bytes per view (GPU buffer kept in mode E),
KV-cache bytes per view (theory from layers x kv_heads x head_dim and measured allocator delta),
CPU preprocessing time (resize + normalise), decode time per token, and the dispersion of g across
views (different image content, same resolution).

Each configuration is repeated --reps times after --warmup warm-up runs; median / P95 / mean / min
are written to results/pipeline_timing.csv, model/memory facts to results/pipeline_meta.json and a
figure to results/pipeline_timing.png|pdf.

Usage:
    .venv\\Scripts\\python.exe measure_pipeline.py --models qwen3vl2b qwen3vl8b-nf4 internvl35-4b --res 448 896
    .venv\\Scripts\\python.exe measure_pipeline.py --plot-only
"""
import argparse
import gc
import json
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vlm_common import E0, MODEL_SPECS, gpu_mem, load_engine, merge_segments, now  # noqa: E402

RESULTS = E0 / "results"
QUESTION = ("Count the RED TRIANGLES visible across ALL of the images above and add them up.\n"
            "How many red triangles are there in total?\n"
            "A. 1\nB. 2\nC. 3\nD. 4\nE. 5\n"
            "Answer with the option letter only.")


def stats(xs_s):
    xs = np.asarray(xs_s) * 1e3
    return {"n": len(xs), "median_ms": float(np.median(xs)), "p95_ms": float(np.percentile(xs, 95)),
            "mean_ms": float(xs.mean()), "min_ms": float(xs.min()), "max_ms": float(xs.max())}


def gpu_busy(fn, n: int = 5) -> dict:
    """Wall time vs summed CUDA-kernel time of fn() (median of n profiled calls).

    The gap between the two is host-side overhead (Python / kernel launch) of the eager HF
    implementation; a serving engine with CUDA graphs would approach the kernel time.
    """
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile
    fn()
    walls, kerns = [], []
    for _ in range(n):            # un-profiled wall time (the profiler itself adds host overhead)
        t = now()
        fn()
        walls.append(now() - t)
    for _ in range(n):            # kernel time: sum of CUDA-device events only (no CPU-op double counting)
        with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
            fn()
            now()
        k = sum(e.time_range.elapsed_us() for e in prof.events() if e.device_type == DeviceType.CUDA)
        kerns.append(k / 1e6)
    return {"wall_ms": 1e3 * st.median(walls), "kernel_ms": 1e3 * st.median(kerns)}


def run_model(key: str, res_list: list[int], views: int, sizes: list[int], reps: int, warmup: int, max_new: int):
    rows, meta = [], {}
    t0 = time.perf_counter()
    eng = load_engine(key)
    load_s = time.perf_counter() - t0
    info = eng.describe()
    info.update({"load_s": load_s, "gpu_after_load": gpu_mem()})
    print(f"[{key}] loaded in {load_s:.0f}s: {info['n_params_total']/1e9:.2f}B params, "
          f"{info['weights_gpu_bytes']/2**30:.2f} GiB on GPU, KV {info['kv_bytes_per_token']/1024:.0f} KiB/token")
    imgs = [Image.open(E0 / "test_images" / f"view{k}.jpg") for k in range(1, views + 1)]
    labels = [f"UAV-{k}" for k in range(1, views + 1)]
    meta[key] = {"info": info, "res": {}}

    for res in res_list:
        print(f"[{key}] --- resolution {res}x{res} ---")
        # CPU preprocessing (resize + normalise + patchify), timed separately, done once per view
        pre_t, pre = [], []
        for im in imgs:
            t = time.perf_counter()
            pre.append(eng.preprocess(im, res))
            torch.cuda.synchronize()
            pre_t.append(time.perf_counter() - t)

        def encode_view(j):
            args = pre[j] if isinstance(pre[j], tuple) else (pre[j],)
            return eng.encode_tensors(*args)

        feats0 = [encode_view(j) for j in range(views)]
        n_tok = feats0[0].n_tokens
        feat_bytes = feats0[0].nbytes()
        segs = eng.build_segments(labels, feats0, QUESTION)
        seg_len = [s.length for s in segs]
        print(f"[{key}] {n_tok} visual tokens/view, segment lengths {seg_len}, "
              f"encoder features {feat_bytes/2**20:.2f} MiB/view, KV theory {n_tok*eng.kv_bytes_per_token()/2**20:.2f} MiB/view(img tokens)")

        # ------------------------------------------------------------------ mode P
        enc = [[] for _ in range(views)]
        pre_ = [[] for _ in range(views)]
        kv_delta = [[] for _ in range(views)]
        q_t, dec_tok_t, h_p, n_dec, answers = [], [], [], [], []
        for r in range(warmup + reps):
            rec = r >= warmup
            state = eng.new_cache()
            for j in range(views):
                t = now()
                f = encode_view(j)
                te = now() - t
                segs[j].features = [f]
                m0 = torch.cuda.memory_allocated()
                t = now()
                last = eng.prefill(state, segs[j])
                tp = now() - t
                if rec:
                    enc[j].append(te)
                    pre_[j].append(tp)
                    kv_delta[j].append(torch.cuda.memory_allocated() - m0)
            t = now()
            last = eng.prefill(state, segs[-1])
            tq = now() - t
            toks, times = eng.decode(state, last, max_new_tokens=max_new)
            if rec:
                q_t.append(tq)
                dec_tok_t.extend(times)
                h_p.append(tq + sum(times))
                n_dec.append(len(toks))
                answers.append(eng.tok.decode(toks, skip_special_tokens=True).strip())
            del state
        for j in range(views):
            g = [a + b for a, b in zip(enc[j], pre_[j])]
            for stage, xs in (("encode", enc[j]), ("prefill", pre_[j]), ("g", g)):
                rows.append({"model": key, "res": res, "tokens_per_view": n_tok, "mode": "P", "stage": stage,
                             "index": j + 1, "seg_tokens": seg_len[j], **stats(xs)})
        rows.append({"model": key, "res": res, "tokens_per_view": n_tok, "mode": "P", "stage": "question_prefill",
                     "index": 0, "seg_tokens": seg_len[-1], **stats(q_t)})
        rows.append({"model": key, "res": res, "tokens_per_view": n_tok, "mode": "P", "stage": "decode_per_token",
                     "index": 0, "seg_tokens": 1, **stats(dec_tok_t)})
        rows.append({"model": key, "res": res, "tokens_per_view": n_tok, "mode": "P", "stage": "h",
                     "index": views, "seg_tokens": seg_len[-1], **stats(h_p), "n_decode_tokens_mean": float(np.mean(n_dec))})
        g_med = [st.median([a + b for a, b in zip(enc[j], pre_[j])]) for j in range(views)]
        g_all = [a + b for j in range(views) for a, b in zip(enc[j], pre_[j])]
        disp = {"g_median_per_view_ms": [1e3 * x for x in g_med],
                "cv_across_views": float(np.std(g_med) / np.mean(g_med)),
                "p95_over_median_all": float(np.percentile(g_all, 95) / np.median(g_all)),
                "answers_modeP": sorted(set(answers))}
        print(f"[{key}] mode P: g_j median = {[round(x,1) for x in disp['g_median_per_view_ms']]} ms "
              f"(CV across views {disp['cv_across_views']:.3f}); h_P median {1e3*st.median(h_p):.1f} ms "
              f"({np.mean(n_dec):.1f} decode tokens, {1e3*st.median(dec_tok_t):.1f} ms/token); answers {disp['answers_modeP']}")

        # ------------------------------------------------------------------ mode E
        feats = [encode_view(j) for j in range(views)]
        for j in range(views):
            segs[j].features = [feats[j]]
        hE = {}
        for S in sizes:
            if S > views:
                continue
            seg_S = merge_segments(segs[:S] + [segs[-1]], name=f"E{S}")
            pf, hs, ans = [], [], []
            for r in range(warmup + reps):
                state = eng.new_cache()
                t = now()
                last = eng.prefill(state, seg_S)
                tp = now() - t
                toks, times = eng.decode(state, last, max_new_tokens=max_new)
                if r >= warmup:
                    pf.append(tp)
                    hs.append(tp + sum(times))
                    ans.append(eng.tok.decode(toks, skip_special_tokens=True).strip())
                del state
            rows.append({"model": key, "res": res, "tokens_per_view": n_tok, "mode": "E", "stage": "answer_prefill",
                         "index": S, "seg_tokens": seg_S.length, **stats(pf)})
            rows.append({"model": key, "res": res, "tokens_per_view": n_tok, "mode": "E", "stage": "h",
                         "index": S, "seg_tokens": seg_S.length, **stats(hs)})
            hE[S] = {"median_ms": 1e3 * st.median(hs), "answers": sorted(set(ans))}
        print(f"[{key}] mode E: h_E(S) median = { {S: round(v['median_ms'],1) for S, v in hE.items()} } ms")

        # ------------------------------------------------------------------ GPU busy vs wall (overhead split)
        busy = {}
        busy["encode"] = gpu_busy(lambda: encode_view(1))
        st_ = eng.new_cache()
        eng.prefill(st_, segs[0])
        snap = [st_.cache, getattr(st_, "cursor", None), getattr(st_, "abs", None)]

        def prefill_one():
            s2 = eng.new_cache()
            eng.prefill(s2, segs[0])
            eng.prefill(s2, segs[1])
        b12 = gpu_busy(prefill_one)   # views 1 and 2
        b1 = gpu_busy(lambda: (lambda s: eng.prefill(s, segs[0]))(eng.new_cache()))  # view 1 only
        busy["prefill_1view_first"] = b1
        busy["prefill_1view_after_1"] = {k: b12[k] - b1[k] for k in b1}
        full = eng.new_cache()
        for s in segs:
            last_full = eng.prefill(full, s)
        tok0 = int(eng.lm_head(last_full.to(eng.lm_head.weight.dtype))[0].argmax())

        def dec_step():
            eng._step(full, tok0)
        busy["decode_step"] = gpu_busy(dec_step)
        segE = merge_segments(segs[:views] + [segs[-1]], name="Eall")
        busy[f"prefill_E{views}"] = gpu_busy(lambda: (lambda s: eng.prefill(s, segE))(eng.new_cache()))
        del st_, snap
        full = None
        for name, b in busy.items():
            rows.append({"model": key, "res": res, "tokens_per_view": n_tok, "mode": "profile", "stage": name + "_wall",
                         "index": 0, "seg_tokens": 0, "n": 5, "median_ms": b["wall_ms"]})
            rows.append({"model": key, "res": res, "tokens_per_view": n_tok, "mode": "profile", "stage": name + "_kernel",
                         "index": 0, "seg_tokens": 0, "n": 5, "median_ms": b["kernel_ms"]})
        print(f"[{key}] GPU kernel / wall ms: " + ", ".join(f"{k} {v['kernel_ms']:.1f}/{v['wall_ms']:.1f}" for k, v in busy.items()))

        kv_meas = [st.median(kv_delta[j]) for j in range(views)]
        meta[key]["res"][str(res)] = {
            "tokens_per_view": n_tok, "segment_tokens": seg_len,
            "preprocess_cpu_ms": [1e3 * x for x in pre_t],
            "encoder_feature_bytes_per_view": feat_bytes,
            "kv_bytes_per_view_theory_img_tokens": n_tok * eng.kv_bytes_per_token(),
            "kv_bytes_per_view_theory_segment": [L * eng.kv_bytes_per_token() for L in seg_len[:-1]],
            "kv_bytes_per_view_measured_median": kv_meas,
            "dispersion": disp, "hE": hE, "gpu_busy": busy,
            "gpu_peak": gpu_mem(),
        }
        torch.cuda.reset_peak_memory_stats()

    eng = None
    gc.collect()
    torch.cuda.empty_cache()
    return rows, meta


def plot(df: pd.DataFrame, meta: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(dict.fromkeys(df["model"]))
    res_list = sorted(df["res"].unique())
    colors = {m: c for m, c in zip(models, ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"])}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

    ax = axes[0]
    r0 = res_list[0]
    for m in models:
        d = df[(df.model == m) & (df.res == r0) & (df["mode"] == "P")]
        e = d[d.stage == "encode"].sort_values("index")
        p = d[d.stage == "prefill"].sort_values("index")
        g = d[d.stage == "g"].sort_values("index")
        x = e["index"].values
        ax.bar(x - 0.3 + 0.6 * models.index(m) / max(1, len(models) - 1) if len(models) > 1 else x,
               e["median_ms"].values, width=0.6 / max(1, len(models)), color=colors[m], alpha=0.5, label=f"{m} encode")
        ax.bar(x - 0.3 + 0.6 * models.index(m) / max(1, len(models) - 1) if len(models) > 1 else x,
               p["median_ms"].values, bottom=e["median_ms"].values, width=0.6 / max(1, len(models)), color=colors[m], label=f"{m} prefill")
        ax.errorbar(x - 0.3 + 0.6 * models.index(m) / max(1, len(models) - 1) if len(models) > 1 else x,
                    g["median_ms"].values, yerr=[np.zeros(len(x)), (g["p95_ms"] - g["median_ms"]).values], fmt="none", ecolor="k", capsize=2)
    ax.set_xlabel("view position j (mode P)")
    ax.set_ylabel("ms (median, whisker to P95)")
    ax.set_title(f"g_j = encode + prefill, {r0}x{r0}")
    ax.legend(fontsize=7)

    ax = axes[1]
    for m in models:
        for res, ls in zip(res_list, ["-", "--", ":"]):
            d = df[(df.model == m) & (df.res == res) & (df["mode"] == "E") & (df.stage == "h")].sort_values("index")
            if len(d):
                ax.errorbar(d["index"], d["median_ms"], yerr=[np.zeros(len(d)), (d["p95_ms"] - d["median_ms"]).values],
                            marker="o", ls=ls, color=colors[m], capsize=2, label=f"{m} h_E, {res}px")
            hp = df[(df.model == m) & (df.res == res) & (df["mode"] == "P") & (df.stage == "h")]
            if len(hp):
                ax.axhline(hp["median_ms"].iloc[0], color=colors[m], ls=ls, lw=0.8, alpha=0.6)
    ax.set_xlabel("views S prefilled at answer time")
    ax.set_ylabel("answer step h (ms)")
    ax.set_title("mode E h_E(S) (lines) vs mode P h_P (thin horizontal)")
    ax.legend(fontsize=7)

    ax = axes[2]
    for m in models:
        d = df[(df.model == m) & (df["mode"] == "P") & (df.stage == "g") & (df["index"] > 1)]
        gm = d.groupby("res")["median_ms"].median()
        tk = d.groupby("res")["tokens_per_view"].first()
        ax.plot(tk.values, gm.values, marker="s", color=colors[m], label=f"{m} g (steady-state views)")
        hp = df[(df.model == m) & (df["mode"] == "P") & (df.stage == "h")].groupby("res")["median_ms"].first()
        ax.plot(tk.values, hp.values, marker="^", ls="--", color=colors[m], label=f"{m} h_P")
    ax.set_xlabel("visual tokens per view")
    ax.set_ylabel("ms")
    ax.set_title("g and h_P vs visual-token budget")
    ax.legend(fontsize=7)
    for a in axes:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "pipeline_timing.png", dpi=150)
    fig.savefig(RESULTS / "pipeline_timing.pdf")
    print("[plot] wrote", RESULTS / "pipeline_timing.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen3vl2b"], choices=list(MODEL_SPECS))
    ap.add_argument("--res", nargs="+", type=int, default=[448, 896])
    ap.add_argument("--views", type=int, default=6)
    ap.add_argument("--sizes", nargs="+", type=int, default=[1, 2, 3, 5, 6])
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--append", action="store_true", help="merge with existing csv/meta instead of overwriting")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    csv_p, meta_p = RESULTS / "pipeline_timing.csv", RESULTS / "pipeline_meta.json"

    if args.plot_only:
        plot(pd.read_csv(csv_p), json.loads(meta_p.read_text()))
        return

    rows, meta = [], {}
    for key in args.models:
        r, m = run_model(key, args.res, args.views, args.sizes, args.reps, args.warmup, args.max_new)
        rows += r
        meta.update(m)
        # save after every model so partial results survive a crash
        df = pd.DataFrame(rows)
        if args.append and csv_p.exists():
            old = pd.read_csv(csv_p)
            old = old[~old.model.isin(df.model.unique())]
            df = pd.concat([old, df], ignore_index=True)
            old_meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
            old_meta.update(meta)
            meta_all = old_meta
        else:
            meta_all = meta
        df.to_csv(csv_p, index=False)
        meta_p.write_text(json.dumps(meta_all, indent=2))
    plot(pd.read_csv(csv_p), json.loads(meta_p.read_text()))


if __name__ == "__main__":
    main()
