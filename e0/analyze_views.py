"""Compute view-subset accuracy and train-fitted confidence calibration."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent / "results"
TYPE_ORDER = ["Scene Description", "Scene Comparison", "Observing Posture",
              "Object Recognition", "Object Counting", "Object Grounding", "Object Matching",
              "Quality Assessment", "Usability Assessment", "Causal Assessment",
              "When to Collaborate", "What to Collaborate", "Who to Collaborate", "Why to Collaborate"]
PRIOR = {"Scene Description": "single", "Scene Comparison": "multi", "Observing Posture": "multi",
         "Object Recognition": "single", "Object Counting": "single", "Object Grounding": "single",
         "Object Matching": "multi", "Quality Assessment": "single", "Usability Assessment": "single",
         "Causal Assessment": "single", "When to Collaborate": "target+context",
         "What to Collaborate": "target+context", "Who to Collaborate": "multi", "Why to Collaborate": "target+context"}
M_SRC = {2: "Real2", 3: "Sim3", 5: "Sim5", 6: "Sim6"}


def wilson(k: float, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def family(cfg: str) -> str:
    return cfg.split(":")[0]


def view_of(cfg: str) -> int | None:
    p = cfg.split(":")
    return int(p[1]) if p[0] in ("single", "drop") else None


def target_idx(t: str) -> int | None:
    return int(t[3:]) if isinstance(t, str) and t.startswith("UAV") and t[3:].isdigit() else None


def load(name: str) -> pd.DataFrame:
    p = R / name
    df = pd.read_csv(p)
    # a few question_ids repeat within a split with a different group; key on both
    df["question_id"] = df["question_id"].astype(str) + "@" + df["group_id"].astype(str)
    df["family"] = df["config"].map(family)
    df["view"] = df["config"].map(view_of)
    df["tgt"] = df["target_uav"].map(target_idx)
    # role of the single/dropped view relative to the target UAV
    role = []
    for f, v, t in zip(df["family"], df["view"], df["tgt"]):
        if f in ("single", "drop") and t is not None:
            role.append("target" if v == t else "other")
        elif f in ("single", "drop"):
            role.append("notarget")
        else:
            role.append("")
    df["role"] = role
    for c in ("pA", "pB", "pC", "pD", "p_max", "mass_on_options"):
        df[c] = df[c].astype(float)
    return df


def per_question_k(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (question, k): mean correctness over all subsets of size k; m = 2 derives drop from single."""
    g = df.groupby(["task_type", "n_views", "question_id", "k"], as_index=False).agg(acc=("correct", "mean"), n_cfg=("correct", "size"))
    return g


def acc_vs_k(df: pd.DataFrame) -> pd.DataFrame:
    q = per_question_k(df)
    rows = []
    for (t, m, k), s in q.groupby(["task_type", "n_views", "k"]):
        n = len(s)
        a = s["acc"].mean()
        lo, hi = wilson(a * n, n)
        rows.append(dict(task_type=t, m=m, k=k, n_questions=n, n_subsets=int(s["n_cfg"].sum()), acc=a, ci_lo=lo, ci_hi=hi))
    # pooled over m
    for (t, k), s in q.groupby(["task_type", "k"]):
        n = len(s)
        a = s["acc"].mean()
        lo, hi = wilson(a * n, n)
        rows.append(dict(task_type=t, m=0, k=k, n_questions=n, n_subsets=int(s["n_cfg"].sum()), acc=a, ci_lo=lo, ci_hi=hi))
    out = pd.DataFrame(rows)
    out["task_type"] = pd.Categorical(out["task_type"], TYPE_ORDER)
    return out.sort_values(["task_type", "m", "k"]).reset_index(drop=True)


def config_acc(df: pd.DataFrame, mask) -> tuple[float, int]:
    s = df[mask]
    if len(s) == 0:
        return float("nan"), 0
    # average within question first (equal weight per question), then across questions
    q = s.groupby("question_id")["correct"].mean()
    return float(q.mean()), int(len(q))


def summary_views(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups = [((t, m), s) for (t, m), s in df.groupby(["task_type", "n_views"])] + [((t, 0), s) for t, s in df.groupby("task_type")]
    for (t, m), s in groups:
        nq = s["question_id"].nunique()
        r = dict(task_type=t, m=m, source=M_SRC.get(m, "all"), prior=PRIOR[t], n_questions=nq,
                 base_random=0.25, base_all_A=float(s.drop_duplicates("question_id")["answer"].eq("A").mean()))
        r["acc_none"], _ = config_acc(s, s["family"] == "none")
        r["acc_all"], _ = config_acc(s, s["family"] == "all")
        r["acc_single_mean"], _ = config_acc(s, s["family"] == "single")
        r["acc_single_target"], r["n_target"] = config_acc(s, (s["family"] == "single") & (s["role"] == "target"))
        r["acc_single_other"], _ = config_acc(s, (s["family"] == "single") & (s["role"] == "other"))
        r["acc_single_best"] = float(s[s["family"] == "single"].groupby("question_id")["correct"].max().mean()) if (s["family"] == "single").any() else float("nan")
        if m == 2 or (m == 0):
            # for m = 2, drop:k == single:(3-k); synthesize drop rows from single rows
            s2 = s[(s["n_views"] == 2) & (s["family"] == "single")].copy()
            s2["role"] = s2["role"].map({"target": "other", "other": "target", "notarget": "notarget"})
            sd = pd.concat([s[(s["n_views"] != 2) & (s["family"] == "drop")], s2])
        else:
            sd = s[s["family"] == "drop"]
        r["acc_drop_mean"], _ = config_acc(sd, sd.index == sd.index)
        r["acc_drop_target"], _ = config_acc(sd, sd["role"] == "target")
        r["acc_drop_other"], _ = config_acc(sd, sd["role"] == "other")
        r["acc_drop_worst"] = float(sd.groupby("question_id")["correct"].min().mean()) if len(sd) else float("nan")
        r["delta_drop_target"] = r["acc_all"] - r["acc_drop_target"]
        r["delta_drop_other"] = r["acc_all"] - r["acc_drop_other"]
        r["delta_all_vs_single_target"] = r["acc_all"] - r["acc_single_target"]
        r["delta_all_vs_single_mean"] = r["acc_all"] - r["acc_single_mean"]
        r["delta_all_vs_none"] = r["acc_all"] - r["acc_none"]
        # paired 95% CIs (per-question differences, normal approximation)
        a_all = s[s["family"] == "all"].groupby("question_id")["correct"].mean()
        for name, other in (("drop_target", sd[sd["role"] == "target"]), ("drop_other", sd[sd["role"] == "other"]),
                            ("single_target", s[(s["family"] == "single") & (s["role"] == "target")]), ("none", s[s["family"] == "none"])):
            b = other.groupby("question_id")["correct"].mean()
            common = a_all.index.intersection(b.index)
            d = (a_all.loc[common] - b.loc[common]).values
            if len(d) >= 2:
                se = d.std(ddof=1) / math.sqrt(len(d))
                r[f"pd_{name}"], r[f"ci_{name}_lo"], r[f"ci_{name}_hi"], r[f"n_{name}_paired"] = d.mean(), d.mean() - 1.96 * se, d.mean() + 1.96 * se, len(d)
            else:
                r[f"pd_{name}"], r[f"ci_{name}_lo"], r[f"ci_{name}_hi"], r[f"n_{name}_paired"] = float("nan"), float("nan"), float("nan"), len(d)
        # monotonicity of acc(k), k = 1..m (pooled over all subsets of size k)
        q = per_question_k(s)
        ak = q[q["k"] >= 1].groupby("k")["acc"].mean()
        ks = sorted(ak.index)
        r["acc_by_k"] = " ".join(f"{k}:{ak[k]:.3f}" for k in ks)
        diffs = [ak[ks[i + 1]] - ak[ks[i]] for i in range(len(ks) - 1)]
        r["monotone_min_step"] = min(diffs) if diffs else float("nan")
        r["monotone_violations_gt2pt"] = int(sum(d < -0.02 for d in diffs))
        r["mean_pmax_all"] = float(s[s["family"] == "all"]["p_max"].mean())
        r["mean_pmax_none"] = float(s[s["family"] == "none"]["p_max"].mean())
        r["mean_ms_all"] = float(s[s["family"] == "all"]["ms"].median())
        rows.append(r)
    out = pd.DataFrame(rows)
    out["task_type"] = pd.Categorical(out["task_type"], TYPE_ORDER)
    return out.sort_values(["task_type", "m"]).reset_index(drop=True)


class Isotonic:
    def __init__(self, x: np.ndarray, y: np.ndarray):
        o = np.argsort(x, kind="stable")
        x, y = x[o].astype(float), y[o].astype(float)
        # pool adjacent violators
        blocks = [[x[i], x[i], y[i], 1.0] for i in range(len(x))]  # xmin, xmax, mean, weight
        out: list[list[float]] = []
        for b in blocks:
            out.append(b)
            while len(out) >= 2 and out[-2][2] > out[-1][2]:
                b2, b1 = out.pop(), out.pop()
                w = b1[3] + b2[3]
                out.append([b1[0], b2[1], (b1[2] * b1[3] + b2[2] * b2[3]) / w, w])
        self.xs = np.array([(b[0] + b[1]) / 2 for b in out])
        self.ys = np.array([b[2] for b in out])
        self.n = len(x)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if len(self.xs) == 1:
            return np.full(len(x), self.ys[0])
        return np.interp(x, self.xs, self.ys)


def ece(conf: np.ndarray, correct: np.ndarray, nbins: int = 10) -> float:
    edges = np.linspace(0, 1, nbins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, nbins - 1)
    e = 0.0
    for b in range(nbins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(e)


def auroc(score: np.ndarray, y: np.ndarray) -> float:
    pos, neg = score[y == 1], score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # rank-based (Mann-Whitney) with tie handling
    allv = np.concatenate([pos, neg])
    ranks = pd.Series(allv).rank().values
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def fit_calibrators(train: pd.DataFrame, min_n: int = 40) -> dict:
    tr = train[train["k"] >= 1]
    cal = {"global": Isotonic(tr["p_max"].values, tr["correct"].values)}
    for t, s in tr.groupby("task_type"):
        if len(s) >= min_n:
            cal[("type", t)] = Isotonic(s["p_max"].values, s["correct"].values)
    for (t, k), s in tr.groupby(["task_type", "k"]):
        if len(s) >= min_n:
            cal[("type_k", t, k)] = Isotonic(s["p_max"].values, s["correct"].values)
    return cal


def apply_calibration(df: pd.DataFrame, cal: dict) -> pd.DataFrame:
    df = df[df["k"] >= 1].copy()
    out = np.empty(len(df))
    level = []
    for i, (t, k, p) in enumerate(zip(df["task_type"], df["k"], df["p_max"])):
        if ("type_k", t, k) in cal:
            c, lv = cal[("type_k", t, k)], "type_k"
        elif ("type", t) in cal:
            c, lv = cal[("type", t)], "type"
        else:
            c, lv = cal["global"], "global"
        out[i] = c(np.array([p]))[0]
        level.append(lv)
    df["u_cal"] = out
    df["cal_level"] = level
    return df


def calibration_tables(val: pd.DataFrame, nbins: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    """val must carry u_cal. Groups: overall, per task type, per k, per (type, k) with n >= 30."""
    groups: list[tuple[str, str, pd.DataFrame]] = [("overall", "ALL", val)]
    groups += [("task_type", t, s) for t, s in val.groupby("task_type")]
    groups += [("k", str(k), s) for k, s in val.groupby("k")]
    groups += [("prior", p, s) for p, s in val.groupby("view_dependency_prior")]
    groups += [("type_k", f"{t}|k={k}", s) for (t, k), s in val.groupby(["task_type", "k"]) if len(s) >= 30]
    summ, bins = [], []
    edges = np.linspace(0, 1, nbins + 1)
    for gk, gname, s in groups:
        c, u, y = s["p_max"].values, s["u_cal"].values, s["correct"].values
        summ.append(dict(group_kind=gk, group=gname, n=len(s), n_questions=s["question_id"].nunique(), acc=float(y.mean()),
                         mean_conf_raw=float(c.mean()), mean_conf_cal=float(u.mean()),
                         ece_raw=ece(c, y, nbins), ece_cal=ece(u, y, nbins),
                         brier_raw=float(((c - y) ** 2).mean()), brier_cal=float(((u - y) ** 2).mean()),
                         auroc=auroc(c, y), frac_type_k=float((s["cal_level"] == "type_k").mean())))
        if gk in ("overall", "task_type", "k", "prior"):
            idx = np.clip(np.digitize(c, edges[1:-1]), 0, nbins - 1)
            for b in range(nbins):
                m = idx == b
                n = int(m.sum())
                if n == 0:
                    continue
                lo, hi = wilson(y[m].sum(), n)
                bins.append(dict(group_kind=gk, group=gname, bin=b, bin_lo=edges[b], bin_hi=edges[b + 1], n=n,
                                 mean_conf_raw=float(c[m].mean()), mean_conf_cal=float(u[m].mean()), acc=float(y[m].mean()),
                                 ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(summ), pd.DataFrame(bins)


def main():
    val = load("views_val.csv")
    train = load("views_train.csv")
    summary_views(val).to_csv(R / "summary_views.csv", index=False)
    acc_vs_k(val).to_csv(R / "acc_vs_views.csv", index=False)
    summary, bins = calibration_tables(apply_calibration(val, fit_calibrators(train)))
    summary.to_csv(R / "calibration_summary.csv", index=False)
    bins.to_csv(R / "calibration.csv", index=False)


if __name__ == "__main__":
    main()
