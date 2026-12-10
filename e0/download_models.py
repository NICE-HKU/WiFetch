"""Download the candidate VLM checkpoints into e0/models/<name>/ (plain directories, resumable).

Why not plain `snapshot_download`: on this machine (HF reached through a local proxy) both the xet
transport and the HTTP transport of huggingface_hub 2.x stalled repeatedly, and hub 2.x writes to a
process-unique temp file that is NOT resumed after a restart. This script fetches each repo file with
HTTP Range requests into `<file>.part`, resumes from the current size, verifies the final size, and
renames. The model directories are then loaded as local paths (see vlm_common.MODEL_SPECS).

Usage (from a shell with the venv activated, or via .venv\\Scripts\\python.exe):
    python download_models.py                 # all candidates
    python download_models.py qwen3vl8b       # one of the keys below
    python download_models.py --workers 4 ... # parallel files (default 3)
    # slow proxy? use a mirror directly:
    $env:HF_ENDPOINT="https://hf-mirror.com"; python download_models.py --no-proxy --workers 8
"""
import argparse
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from huggingface_hub import HfApi, hf_hub_url

E0 = Path(__file__).resolve().parent
MODELS = E0 / "models"

CANDIDATES = {
    "qwen3vl2b":     "Qwen/Qwen3-VL-2B-Instruct",
    "qwen3vl8b":     "Qwen/Qwen3-VL-8B-Instruct",       # bf16 source for bitsandbytes NF4/INT8
    "internvl35_4b": "OpenGVLab/InternVL3_5-4B-hf",
    "qwen3vl8bfp8":  "Qwen/Qwen3-VL-8B-Instruct-FP8",   # not runnable on Windows (see ENV.md); optional
}
EXTS = (".json", ".safetensors", ".txt", ".py", ".md", ".model", ".tiktoken", ".jinja")
CHUNK = 4 << 20
_lock = threading.Lock()
_progress = {}
_session = requests.Session()


def local_dir(repo: str) -> Path:
    return MODELS / repo.split("/")[-1]


def fetch(repo: str, fname: str, size: int, revision: str, token: str | None):
    dst = local_dir(repo) / fname
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and (size is None or dst.stat().st_size == size):
        return "cached"
    part = dst.with_suffix(dst.suffix + ".part")
    url = hf_hub_url(repo, fname, revision=revision)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    attempt = 0
    while True:
        have = part.stat().st_size if part.exists() else 0
        if size is not None and have >= size:
            break
        attempt += 1
        try:
            h = dict(headers)
            if have:
                h["Range"] = f"bytes={have}-"
            with _session.get(url, headers=h, stream=True, timeout=(30, 60), allow_redirects=True) as r:
                if have and r.status_code != 206:
                    raise RuntimeError(f"server ignored Range (status {r.status_code}); restarting file")
                r.raise_for_status()
                with part.open("ab" if have else "wb") as f:
                    for chunk in r.iter_content(CHUNK):
                        f.write(chunk)
                        have += len(chunk)
                        with _lock:
                            _progress[fname] = (have, size)
            if size is None or (part.stat().st_size == size):
                break
            print(f"  [{fname}] short read {part.stat().st_size}/{size}, resuming", flush=True)
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            if "ignored Range" in msg and part.exists():
                part.unlink()
            wait = min(60, 2 * attempt)
            print(f"  [{fname}] attempt {attempt} failed: {type(e).__name__}: {msg[:100]} -> retry in {wait}s", flush=True)
            time.sleep(wait)
    if size is not None and part.stat().st_size != size:
        raise RuntimeError(f"{fname}: size mismatch {part.stat().st_size} != {size}")
    part.replace(dst)
    return "downloaded"


def reporter(stop: threading.Event):
    last = 0
    while not stop.wait(15):
        with _lock:
            tot = sum(h for h, _ in _progress.values())
            exp = sum((s or 0) for _, s in _progress.values())
        print(f"  progress {tot/1e9:.2f}/{exp/1e9:.2f} GB  ({(tot-last)/15/1e6:.1f} MB/s)", flush=True)
        last = tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", nargs="*", default=list(CANDIDATES))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--no-proxy", action="store_true", help="ignore env/system proxy for the file transfers")
    args = ap.parse_args()
    if args.no_proxy:
        _session.trust_env = False
    # HF_ENDPOINT (e.g. https://hf-mirror.com) is honoured by hf_hub_url / HfApi
    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    for k in args.keys:
        repo = CANDIDATES[k]
        info = api.model_info(repo, files_metadata=True)
        files = [(s.rfilename, s.size) for s in info.siblings if s.rfilename.endswith(EXTS)]
        total = sum((s or 0) for _, s in files)
        print(f"[download] {k} -> {repo} @ {info.sha[:8]}: {len(files)} files, {total/1e9:.1f} GB -> {local_dir(repo)}", flush=True)
        t0 = time.time()
        stop = threading.Event()
        rep = threading.Thread(target=reporter, args=(stop,), daemon=True)
        rep.start()
        with ThreadPoolExecutor(args.workers) as ex:
            res = list(ex.map(lambda fs: fetch(repo, fs[0], fs[1], info.sha, token), files))
        stop.set()
        (local_dir(repo) / "DOWNLOAD_OK").write_text(f"{repo}\n{info.sha}\n")
        print(f"[download] done {k} in {time.time()-t0:.0f}s ({res.count('downloaded')} fetched, {res.count('cached')} cached)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
