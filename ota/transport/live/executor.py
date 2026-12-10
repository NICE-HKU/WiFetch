"""Real GPU executor of the integrated experiment: Qwen3-VL-8B NF4 at 448 px in mode P, one worker thread = one
GPU queue shared by all tasks (the engine decides what runs next, non-preemptively, exactly like the simulator's
shared-GPU mode; this class only executes).

  stage(view):  JPEG bytes (the committed payload, read from the pinned staging slot) -> PIL decode -> the E0
                image processor -> vision encoder + merger -> chunked prefill of "Image from UAVk:<image>\\n" (with
                the chat preamble for the task's first view) into the task's own KV cache, in commit order
  answer(task): prefill of the question chunk (+ assistant header) into the task's cache -> option-letter read-out
                (restricted softmax over A-D, argmax; `vlm_common.option_probs`) -> correct against the label

Prompts are E0's: `eval_views.question_text` for the gated real types (options in dataset order, target-UAV line)
and `probe_aircop.prompt_explicit` with the per-question option shuffle `build_realfanin_tables.option_perm`
(rotation 0 of the perm4 tables) for the Real2 Scene Comparison fan-in questions; the framing names the views
that are available (the used set). Durations are wall clock with a CUDA synchronize at the end of each job, so
the CPU decode and image processing are part of the measured g.
"""
from __future__ import annotations

import io
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
E0 = ROOT.parent / "e0"
for p in (E0, E0 / "fanin_probe"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

OPTIONS = ["A", "B", "C", "D"]


@dataclass
class Job:
    kind: str                     # 'stage' | 'answer' | 'drop'
    tid: int
    vid: int = -1
    label: str = ""               # 'UAVk' of the view (stage)
    data: bytes = b""             # JPEG payload (stage)
    labels: List[str] = field(default_factory=list)   # labels of the processed views, in prefill order (answer)
    idx: tuple = ()               # 1-based UAV indices of the used set, sorted (answer, fan-in framing)
    t_submit: float = 0.0


@dataclass
class Result:
    kind: str
    tid: int
    vid: int
    t_submit: float
    t_start: float
    t_end: float
    decode_ms: float = 0.0        # JPEG decode + image processor (CPU) + H2D of the pixels
    encode_ms: float = 0.0        # vision encoder + merger
    prefill_ms: float = 0.0       # chunked prefill of the segment
    n_tokens: int = 0
    pred: str = ""
    correct: int = 0
    p_max: float = 0.0
    error: str = ""


class VLMExecutor:
    def __init__(self, model: str = "qwen3vl8b-nf4", res: int = 448, verbose: bool = True, threaded: bool = True):
        import torch
        from vlm_common import ViewFeature, gpu_mem, load_engine
        from eval_views import question_text
        from probe_aircop import prompt_explicit
        from build_realfanin_tables import option_perm
        self.torch = torch
        self.res = res
        self._question_text = question_text
        self._prompt_explicit = prompt_explicit
        self._option_perm = option_perm
        t0 = time.perf_counter()
        self.eng = load_engine(model)
        self.load_s = time.perf_counter() - t0
        n_tok = self.eng.tokens_for_res(res)
        side = res // self.eng.patch
        self._dummy = ViewFeature(n_tok, None, [], torch.tensor([1, side, side]))
        self.n_view_tokens = n_tok
        if verbose:
            print(f"[executor] {self.eng.repo} ({self.eng.quant}) loaded in {self.load_s:.1f}s; {gpu_mem()}", flush=True)
        self.records: Dict[int, dict] = {}        # tid -> question record (set per run)
        self.states: Dict[int, object] = {}       # tid -> QwenState (KV cache + M-RoPE cursor)
        self.prefilled: Dict[int, List[str]] = {}
        self._in: "queue.SimpleQueue[Optional[Job]]" = queue.SimpleQueue()
        self._out: "queue.SimpleQueue[Result]" = queue.SimpleQueue()
        self.busy = threading.Event()
        self.done_flag = threading.Event()
        self._thread = None
        if threaded:
            self._thread = threading.Thread(target=self._loop, name="vlm-executor", daemon=True)
            self._thread.start()

    # ------------------------------------------------------------------ engine side
    def set_records(self, recs: Dict[int, dict]):
        self.reset()
        self.records = recs

    def reset(self):
        """Drop every task's KV cache (between runs)."""
        self.submit(Job("reset", -1))
        self.wait_idle()
        while True:
            try:
                self._out.get_nowait()
            except queue.Empty:
                break

    def submit(self, job: Job):
        job.t_submit = time.perf_counter()
        self.busy.set()
        self._in.put(job)

    def poll(self) -> List[Result]:
        out = []
        while True:
            try:
                out.append(self._out.get_nowait())
            except queue.Empty:
                break
        if out:
            self.done_flag.clear()
        return out

    def wait_idle(self, timeout: float = 30.0) -> bool:
        t_end = time.perf_counter() + timeout
        while self.busy.is_set() and time.perf_counter() < t_end:
            time.sleep(0.002)
        return not self.busy.is_set()

    def close(self):
        self._in.put(None)
        if self._thread is not None:
            self._thread.join(timeout=10)

    # ------------------------------------------------------------------ worker
    def run_job(self, job: Job) -> Result:
        torch = self.torch
        t_start = time.perf_counter()
        res = Result(job.kind, job.tid, job.vid, job.t_submit, t_start, t_start)
        try:
            if job.kind == "stage":
                self._stage(job, res)
            elif job.kind == "answer":
                self._answer(job, res)
            elif job.kind == "drop":
                self.states.pop(job.tid, None)
                self.prefilled.pop(job.tid, None)
            elif job.kind == "reset":
                self.states.clear()
                self.prefilled.clear()
                torch.cuda.empty_cache()
        except Exception as ex:          # a failed job is reported, never kills the queue
            import traceback
            res.error = f"{type(ex).__name__}: {ex}"
            traceback.print_exc()
        torch.cuda.synchronize()
        res.t_end = time.perf_counter()
        return res

    def _loop(self):
        while True:
            job = self._in.get()
            if job is None:
                return
            res = self.run_job(job)
            if job.kind in ("stage", "answer"):
                self._out.put(res)
                self.done_flag.set()
            if self._in.empty():
                self.busy.clear()

    def _segments(self, labels: List[str], question: str):
        return self.eng.build_segments(labels, [self._dummy] * len(labels), question)

    def _stage(self, job: Job, res: Result):
        from PIL import Image
        torch = self.torch
        eng = self.eng
        t0 = time.perf_counter()
        img = Image.open(io.BytesIO(job.data)).convert("RGB")
        pv, thw = eng.preprocess(img, self.res)          # resize_square (identity at 448) + processor, as E0
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        feat = eng.encode_tensors(pv, thw)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        st = self.states.get(job.tid)
        if st is None:
            st = eng.new_cache()
            self.states[job.tid] = st
            self.prefilled[job.tid] = []
        labels = self.prefilled[job.tid] + [job.label]
        seg = self._segments(labels, "?")[len(labels) - 1]   # view segments do not depend on the question text
        seg.features = [feat]
        with torch.no_grad():
            eng.prefill(st, seg)
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        self.prefilled[job.tid] = labels
        res.decode_ms, res.encode_ms, res.prefill_ms = 1e3 * (t1 - t0), 1e3 * (t2 - t1), 1e3 * (t3 - t2)
        res.n_tokens = seg.length

    def _answer(self, job: Job, res: Result):
        torch = self.torch
        eng = self.eng
        q = self.records[job.tid]
        st = self.states.pop(job.tid, None)
        labels = self.prefilled.pop(job.tid, [])
        assert st is not None and labels, f"task {job.tid}: answer without a processed view"
        t0 = time.perf_counter()
        if q.get("fanin"):
            perm = self._option_perm(q["question_id"])
            question = self._prompt_explicit(q, perm, tuple(job.idx))
        else:
            perm = list(OPTIONS)
            question = self._question_text(q)
        seg = self._segments(labels, question)[-1]
        with torch.no_grad():
            last = eng.prefill(st, seg)
            probe = eng.option_probs(last, OPTIONS)
        del st
        pred = probe["argmax"]
        pred_orig = perm[OPTIONS.index(pred)]
        res.pred = pred_orig
        res.correct = int(pred_orig == q["answer"])
        res.p_max = max(probe["prob_restricted"].values())
        res.prefill_ms = 1e3 * (time.perf_counter() - t0)
        res.n_tokens = seg.length


# ---------------------------------------------------------------------------------------------- separate process
def _child_main(jobs_conn, res_conn, model: str, res: int):
    """Executor process: the model and every KV cache live here; jobs in, results out (two one-way pipes)."""
    ex = VLMExecutor(model, res, verbose=True, threaded=False)
    res_conn.send(("ready", ex.load_s))
    while True:
        msg = jobs_conn.recv()
        if msg is None:
            break
        if msg[0] == "records":
            ex.records = msg[1]
            ex.states.clear()
            ex.prefilled.clear()
            ex.torch.cuda.empty_cache()
            res_conn.send(("ok", None))
        elif msg[0] == "job":
            job = msg[1]
            r = ex.run_job(job)
            if job.kind in ("stage", "answer"):
                res_conn.send(("res", r))
            elif job.kind == "reset":
                res_conn.send(("ok", None))


class RemoteExecutor:
    """Same interface as VLMExecutor, with the model in its own process: the scheduler's Python never competes with
    the model's Python for one interpreter lock (in one process the stage took 187 ms instead of 115 ms and the
    10 ms scheduler slots overran). perf_counter is system-wide on Windows (QPC), so the child's start / end stamps
    are on the host's clock. CUDA IPC is unavailable on Windows: the committed payload is handed over as bytes."""

    def __init__(self, model: str = "qwen3vl8b-nf4", res: int = 448):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self._jobs_r, self._jobs_w = ctx.Pipe(duplex=False)
        self._res_r, self._res_w = ctx.Pipe(duplex=False)
        self.proc = ctx.Process(target=_child_main, args=(self._jobs_r, self._res_w, model, res), name="vlm-executor",
                                daemon=True)
        self.proc.start()
        kind, self.load_s = self._res_r.recv()
        assert kind == "ready"
        self._out: "queue.SimpleQueue[Result]" = queue.SimpleQueue()
        self._ack = threading.Event()
        self.done_flag = threading.Event()
        self._pending = 0
        self._lock = threading.Lock()
        self.states: set = set()            # tids whose KV cache lives in the child
        self._reader = threading.Thread(target=self._read, name="vlm-results", daemon=True)
        self._reader.start()

    def _read(self):
        while True:
            try:
                kind, obj = self._res_r.recv()
            except (EOFError, OSError):
                return
            if kind == "res":
                with self._lock:
                    self._pending -= 1
                self._out.put(obj)
                self.done_flag.set()
            else:
                self._ack.set()

    def _call(self, msg, timeout=60.0):
        self._ack.clear()
        self._jobs_w.send(msg)
        assert self._ack.wait(timeout), msg[0]

    def set_records(self, recs: Dict[int, dict]):
        self.wait_idle()
        self._call(("records", recs))
        self.states.clear()

    def reset(self):
        self.wait_idle()
        self._call(("job", Job("reset", -1)))
        self.states.clear()
        self.poll()

    def submit(self, job: Job):
        job.t_submit = time.perf_counter()
        if job.kind in ("stage", "answer"):
            with self._lock:
                self._pending += 1
        if job.kind == "stage":
            self.states.add(job.tid)
        elif job.kind in ("answer", "drop"):
            self.states.discard(job.tid)
        self._jobs_w.send(("job", job))

    def poll(self) -> List[Result]:
        out = []
        while True:
            try:
                out.append(self._out.get_nowait())
            except queue.Empty:
                break
        if out:
            self.done_flag.clear()
            if not self._out.empty():
                self.done_flag.set()
        return out

    def wait_idle(self, timeout: float = 30.0) -> bool:
        t_end = time.perf_counter() + timeout
        while self._pending > 0 and time.perf_counter() < t_end:
            time.sleep(0.002)
        return self._pending == 0

    def close(self):
        try:
            self._jobs_w.send(None)
        except Exception:
            pass
        self.proc.join(timeout=15)
        if self.proc.is_alive():
            self.proc.terminate()


def selftest(n: int = 3):
    """Executor vs E0 on a few test questions: the live mode-P path (stage per view in canonical order, then the
    answer) must reproduce the E0 table's 'all' configuration."""
    import csv
    import json
    from .workload import HF_ROOT, SPLITS, jpeg448
    ex = VLMExecutor()
    rows = {}
    with open(E0 / "results" / "utility_real_test.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["config"] == "all":
                rows[(r["question_id"], r["group_id"])] = r
    qs = [json.loads(l) for l in (SPLITS / "test.jsonl").open(encoding="utf-8")]
    qs = [q for q in qs if (q["question_id"], q["group_id"]) in rows][:n]
    recs = {i: dict(q, fanin=False) for i, q in enumerate(qs)}
    ex.set_records(recs)
    ok = 0
    for i, q in recs.items():
        for j, p in enumerate(q["views"]):
            ex.submit(Job("stage", i, j, f"UAV{j + 1}", jpeg448(HF_ROOT / p)))
        ex.submit(Job("answer", i, labels=[], idx=tuple(range(1, len(q["views"]) + 1))))
        ex.wait_idle(60)
        rs = ex.poll()
        a = [r for r in rs if r.kind == "answer"][0]
        e0 = rows[(q["question_id"], q["group_id"])]
        ok += a.pred == e0["pred"]
        print(f"q {q['question_id']}: live pred {a.pred} (correct {a.correct}) E0 pred {e0['pred']} (correct {e0['correct']}); "
              + ", ".join(f"{r.kind} {1e3 * (r.t_end - r.t_start):.0f} ms" for r in rs), flush=True)
    print(f"[selftest] {ok}/{len(recs)} predictions identical to E0")
    ex.close()


if __name__ == "__main__":
    selftest(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
