"""Multi-view prompt used for the real two-camera comparison workload."""
from __future__ import annotations

from eval_views import INSTRUCTION, OPTIONS


def target_idx(q: dict) -> int | None:
    t = q.get("target_uav") or ""
    if t.startswith("UAV") and t[3:].isdigit() and 1 <= int(t[3:]) <= q["n_views"]:
        return int(t[3:])
    return None


def options_block(q: dict, perm: list[str]) -> str:
    return "\n".join(f"{o}. {q['options'][perm[i]]}" for i, o in enumerate(OPTIONS))


def target_line(q: dict) -> str:
    t = target_idx(q)
    return f"The question is about UAV{t}.\n" if t else ""


def framing(q: dict, idx: tuple[int, ...]) -> str:
    m = q["n_views"]
    missing = [k for k in range(1, m + 1) if k not in idx]
    if idx:
        s = (f"The scene is observed by {m} UAVs (UAV1" + "".join(f", UAV{k}" for k in range(2, m + 1)) + ") at the same moment. "
             f"You are given {len(idx)} of these images; each image above is labelled with the UAV that took it "
             f"({', '.join(f'UAV{k}' for k in idx)}).")
        if missing:
            s += f" The images from {', '.join(f'UAV{k}' for k in missing)} are NOT available and you cannot see them."
        s += " Compare the available views carefully and use information from all of them to answer.\n"
    else:
        s = (f"The scene is observed by {m} UAVs, but NO image is available; answer from the question alone.\n")
    return s


def prompt_explicit(q: dict, perm: list[str], idx: tuple[int, ...], notes: dict[int, str] | None = None) -> str:
    s = framing(q, idx)
    if notes and idx:
        s += "Notes on each available view:\n" + "".join(f"UAV{k}: {notes[k].strip()}\n" for k in idx)
    return s + target_line(q) + q["question"].strip() + "\n" + options_block(q, perm) + "\n" + INSTRUCTION
