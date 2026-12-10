"""Low-frequency local wireless and client CPU observations."""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time


def read(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=.8)
        return p.stdout if p.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def fields(raw):
    out = {}
    for name, pattern in {
        'rssi_dbm': r'signal:\s*(-?[\d.]+)',
        'tx_phy_mbps': r'tx bitrate:\s*([\d.]+)',
        'rx_phy_mbps': r'rx bitrate:\s*([\d.]+)',
        'mac_retries': r'tx retries:\s*(\d+)',
        'mac_failed': r'tx failed:\s*(\d+)',
    }.items():
        m = re.search(pattern, raw or '')
        out[name] = float(m[1]) if m else None
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--interface', required=True)
    p.add_argument('--pid', type=int, required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    running = True
    def stop(*_):
        nonlocal running
        running = False
    signal.signal(signal.SIGTERM, stop)
    rows = []
    start = time.monotonic()
    while True:
        t = time.monotonic()
        station = read(['iw', 'dev', a.interface, 'station', 'dump'])
        link = read(['iw', 'dev', a.interface, 'link'])
        qdisc = read(['tc', '-s', '-j', 'qdisc', 'show', 'dev', a.interface])
        try:
            qs = json.loads(qdisc) if qdisc else None
        except ValueError:
            qs = None
        try:
            stat = Path(f'/proc/{a.pid}/stat').read_text().rsplit(')', 1)[1].split()
            cpu = (int(stat[11]) + int(stat[12])) / os.sysconf('SC_CLK_TCK')
        except (OSError, ValueError):
            cpu = None
        phy = {}
        for key in ('rate_ctl', 'bw_ctl', 'tx_bw_mode'):
            path = Path('/proc/net/rtl88x2ce')/a.interface/key
            if path.exists(): phy[key] = path.read_text().strip()
        rows.append(dict(t=t-start, wall_time=time.time(), **fields(station or link),
                         phy_control=phy,
                         client_cpu_s=cpu, qdiscs=qs, station_raw=station, link_raw=link,
                         read_duration_s=time.monotonic()-t))
        if not running:
            break
        until = t + 2.
        while running and time.monotonic() < until:
            time.sleep(.1)
    Path(a.out).write_text(json.dumps(rows), encoding='utf-8')


if __name__ == '__main__':
    main()
