"""Record / replay of the control sequence the harness issues (RESERVE, GRANT, CANCEL with their
times), so that two transports can be driven with exactly the same grant sequence (open loop)."""
from __future__ import annotations

import json
from dataclasses import asdict
from typing import Iterator, List, Optional

from .api import Grant


class GrantRecorder:
    def __init__(self, path: Optional[str]):
        self.path = path
        self._f = open(path, "w", encoding="utf-8") if path else None

    def _w(self, rec: dict):
        if self._f is not None:
            self._f.write(json.dumps(rec, separators=(",", ":")) + "\n")

    def reserve(self, t: float, vid: int, task: int, source: int, size: int, hold: float):
        self._w({"t": round(t, 6), "a": "reserve", "vid": vid, "task": task, "source": source, "size": size, "hold": hold})

    def grant(self, t: float, grants: List[Grant]):
        self._w({"t": round(t, 6), "a": "grant",
                 "g": [[g.vid, g.source, int(g.nbytes), round(g.start_rel, 5), round(g.end_rel, 5), g.slot] for g in grants]})

    def cancel(self, t: float, vid: int, reason: str):
        self._w({"t": round(t, 6), "a": "cancel", "vid": vid, "reason": reason})

    def close(self):
        if self._f is not None:
            self._f.close()
            self._f = None


def read_log(path: str) -> List[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    out.sort(key=lambda r: r["t"])
    return out
