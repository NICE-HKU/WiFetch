"""Measured multi-view tasks, wireless schedules and image payloads for live inference."""
from __future__ import annotations

import io
import json
import math
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from sim.wrsim.real_workload import MB, RealConfig, make_real_instance, load_pools

ROOT = Path(__file__).resolve().parents[2]
HF_ROOT = Path(os.environ.get("WIFETCH_IMAGES", ROOT.parent / "data" / "aircopbench_raw" / "hf"))
SPLITS = ROOT.parent / "data" / "splits"
DEFAULT_CACHE = ROOT / "payloads"

# R4 application mix (sim/experiments/r4_realfanin.SEM): task type -> (relative deadline s, value)
SEM = {"Object Grounding": (1.0, 2.0), "Quality Assessment": (1.0, 2.0), "Scene Description": (4.0, 1.0),
       "Usability Assessment": (4.0, 1.0), "Scene Comparison": (2.0, 1.0)}
GROUP = {"Object Grounding": "safety", "Quality Assessment": "safety", "Scene Description": "background",
         "Usability Assessment": "background", "Scene Comparison": "fan-in"}

CONDITIONS = {
    f"App{mb}_{round(10*load):02d}": dict(kind="mixed", p_real=2/3, load=load,
                                         mbar=mb*MB, semantic_classes=SEM)
    for mb in (256,8000) for load in (.6,1.2,2.,2.5)
}
BASE = dict(g=0.125, h=0.100, timing="8b", fanin_pool="realfanin", realfanin_structure="learned",
            n_sources=3, results_dir=str(ROOT / "utility"))


def selected_pools(cfg):
    pools = load_pools(cfg.results_dir, cfg.uhat, cfg.min_group)
    pools['real'] = [e for e in pools['real'] if e.m in (2, 3)]
    pools['realfanin'] = [e for e in pools['realfanin'] if e.m in (2, 3)]
    entries = pools['real'] + pools['realfanin']
    assert len(entries) == len({e.ident for e in entries}) == 550
    return dict(pools, synth=pools['realfanin'])


def real_config(cond: str, n_tasks: int, delta: float, rollout_H: int) -> RealConfig:
    return RealConfig(n_tasks=n_tasks, delta=delta, rollout_H=rollout_H, **BASE, **CONDITIONS[cond])


def _rng(seed: int, cfg: RealConfig) -> np.random.Generator:
    # Application traffic shares a random stream across task-memory budgets.
    input_mb = 120 if cfg.semantic_classes else round(cfg.mbar / MB)
    return np.random.default_rng([seed, int(round(cfg.load * 1000)), int(round(cfg.slack * 100)),
                                  {"real": 0, "synth": 1, "mixed": 2}[cfg.kind], input_mb,
                                  0 if cfg.timing == "8b" else 1])


def make_instance(cond: str, seed: int, duration: float, delta: float = 0.01, rollout_H: int = 400, lam_arr=None):
    """-> (SlotInstance, RealConfig). The number of tasks is lambda_arr * duration, so arrivals span ~duration s.
    The arrival rate depends only on the channels (drawn first from the same generator), so a 1-task probe gives it."""
    probe_cfg = real_config(cond, 1, delta, rollout_H)
    pools = selected_pools(probe_cfg)
    probe = make_real_instance(_rng(seed, probe_cfg), probe_cfg, pools=pools)
    n = max(1, int(round((probe.meta["lam_arr"] if lam_arr is None else lam_arr) * duration)))
    cfg = real_config(cond, n, delta, rollout_H)
    cfg.lam_arr = lam_arr
    inst = make_real_instance(_rng(seed, cfg), cfg, pools=pools)
    return inst, cfg


def relay_schedule(inst) -> dict:
    """Relay schedule (bit/s per slot) from the instance's realised paths (channel rates are bytes/s)."""
    rates = {}
    means = []
    for i, ch in inst.channels.items():
        rates[str(i)] = [float(ch.rates[s]) * 8.0 for s in inst.paths[i]]
        means.append(ch.mean_rate() * 8.0)
    return {"delta": inst.delta, "default_rate": float(np.mean(means)), "rates": rates}


# ------------------------------------------------------------------------------------------ questions
_QCACHE: Dict[str, dict] = {}


def _load_questions() -> Dict[str, dict]:
    """question records by the instance's task id: real '<question_id>@<group_id>' (test split) and fan-in
    '<question_id>' (Real2 Scene Comparison, every split, as the perm4 tables)."""
    if _QCACHE:
        return _QCACHE
    for sp in ("train", "val", "test"):
        with (SPLITS / f"{sp}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                q = json.loads(line)
                if sp == "test":
                    _QCACHE[f"{q['question_id']}@{q['group_id']}"] = dict(q, split=sp)
                if q["task_type"] == "Scene Comparison" and q["source"] == "Real2":
                    _QCACHE[q["question_id"]] = dict(q, split=sp)
    return _QCACHE


def task_records(inst) -> Dict[int, dict]:
    """tid -> question record (+ 'fanin' flag) for the executor."""
    qs = _load_questions()
    out = {}
    for k in inst.tasks:
        q = qs[k.meta["id"]]
        assert len(q["views"]) == k.m, (k.meta["id"], len(q["views"]), k.m)
        out[k.tid] = dict(q, fanin=(k.meta.get("fanin_src") == "realfanin"), ttype=k.meta["type"],
                          value=float(k.meta.get("value", 1.0)))
    return out


# ------------------------------------------------------------------------------------------ payloads
def jpeg448(path: Path, res: int = 448, quality: int = 90) -> bytes:
    """e0/build_utility_tables.reencode: the bytes whose decode is what the model saw in E0."""
    from PIL import Image
    img = Image.open(path).convert("RGB").resize((res, res), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def cache_path(rel: str, cache: Path = DEFAULT_CACHE) -> Path:
    return cache / (rel.replace("/", "__").replace("\\", "__") + ".448q90.jpg")


def build_manifest(inst, recs: Dict[int, dict], cache: Path = DEFAULT_CACHE) -> Dict[int, str]:
    """vid -> cached JPEG path (created if missing); the file size must equal the view's write size."""
    cache.mkdir(parents=True, exist_ok=True)
    man = {}
    n_new = 0
    for k in inst.tasks:
        q = recs[k.tid]
        for j, v in enumerate(k.views):
            rel = q["views"][j]
            p = cache_path(rel, cache)
            if not p.exists():
                p.write_bytes(jpeg448(HF_ROOT / rel))
                n_new += 1
            n = p.stat().st_size
            assert n == int(v.size), f"{rel}: re-encoded {n} B != view_bytes_448 {int(v.size)} B"
            man[v.vid] = str(p)
    return man


def describe(inst, cfg: RealConfig) -> dict:
    kinds = {}
    for k in inst.tasks:
        g = GROUP.get(k.meta["type"], k.meta["type"]) if cfg.semantic_classes else ("fan-in" if k.meta.get("fanin_src") else "real")
        kinds[g] = kinds.get(g, 0) + 1
    m = inst.meta
    return dict(n_tasks=len(inst.tasks), lam_arr=m["lam_arr"], rho_wireless=m["load_eff"], rho_gpu=m["gpu_occupancy"],
                lam0=m["lam0"], lam_floor=m["lam_floor"], nu0=m["nu0"], mu0=m["mu0"], g=m["g"], h=m["h"],
                horizon_s=inst.n_slots * inst.delta, last_arrival=max(k.arrival for k in inst.tasks),
                mbar_mb=inst.mbar / MB, classes=kinds, cfg={k: v for k, v in asdict(cfg).items() if k != "results_dir"})
