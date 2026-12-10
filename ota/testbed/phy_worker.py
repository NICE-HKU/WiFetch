"""Replay frozen PHY segments on a client's monotonic clock."""
import argparse
import json
from pathlib import Path
import select
import signal
import sys
import time

from .phy_schedule import execute_segments


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--interface',required=True)
    p.add_argument('--schedule',required=True)
    a=p.parse_args()
    segments=json.loads(Path(a.schedule).read_text())
    base=Path('/proc/net/rtl88x2ce')/a.interface
    original_tx_bw=(base/'tx_bw_mode').read_text().splitlines()[0]
    running=True
    def stop(*_):
        nonlocal running
        running=False
    signal.signal(signal.SIGTERM,stop)
    def apply(rate):
        (base/'tx_bw_mode').write_text('01\n')
        (base/'bw_ctl').write_text('0\n')
        (base/'rate_ctl').write_text(f'{rate:02x} 0\n')
        return (base/'rate_ctl').read_text().strip()
    def wait(timeout):
        if not running:return True
        readable,_,_=select.select([sys.stdin],[],[],max(0.,timeout))
        return bool(readable and sys.stdin.readline().strip()!='GO')
    result=dict(actions=[],elapsed_s=0.,reason='not_started')
    try:
        print('READY',flush=True)
        if sys.stdin.readline().strip()!='GO':return
        result=execute_segments(segments,apply,time.monotonic,wait)
    finally:
        (base/'rate_ctl').write_text('ff 0\n')
        (base/'bw_ctl').write_text('255\n')
        (base/'tx_bw_mode').write_text(original_tx_bw+'\n')
        print(json.dumps(result),flush=True)


if __name__=='__main__':main()
