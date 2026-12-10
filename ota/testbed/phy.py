"""Apply, record and restore the measured per-device PHY schedules."""

from __future__ import annotations

import io

import json

import shlex

import time

from pathlib import Path

from .remote import CONFIG, ROOT, connect, command

from .shaping import sudo

from .phy_schedule import device_segments, execution_issues

def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2), encoding='utf-8')

def state(device, client=None):
    own = client is None
    c = client or connect(device)
    base = '/proc/net/rtl88x2ce/' + device['interface']
    try:
        return {key: command(c, f'cat {base}/{key}').strip()
                for key in ('rate_ctl', 'bw_ctl', 'tx_bw_mode')}
    finally:
        if own: c.close()

def set_rate(device, rate=255, bw=255, client=None):
    own = client is None
    c = client or connect(device)
    base = '/proc/net/rtl88x2ce/' + device['interface']
    try:
        txbw='01' if bw==0 else '21'
        script = (f'printf "%s\\n" {txbw} > {base}/tx_bw_mode; '
                  f'printf "%s\\n" {int(bw)} > {base}/bw_ctl; '
                  f'printf "%s\\n" "{int(rate):02x} 0" > {base}/rate_ctl')
        sudo(c, device, 'sh -c ' + shlex.quote(script))
        return state(device, c)
    finally:
        if own: c.close()

def restore_all():
    result={}
    for d in CONFIG['devices']:
        try: result[d['name']]=set_rate(d)
        except (OSError,RuntimeError) as exc: result[d['name']]={'error':str(exc)}
    return result

def start_timer(device, segments):
    c=connect(device)
    remote=device['root']+'/phy_schedule.json'
    with c.open_sftp() as s:
        s.putfo(io.BytesIO(json.dumps(segments).encode()),remote)
    credentials=json.loads((ROOT/'.credentials.json').read_text(encoding='utf-8'))
    cmd=(f"cd {shlex.quote(device['root'])} && sudo -S -p '' .venv/bin/python -u -m testbed.phy_worker "
         f"--interface {device['interface']} --schedule {shlex.quote(remote)}")
    stdin,stdout,stderr=c.exec_command(cmd)
    stdin.write(credentials[device['name']]+'\n');stdin.flush()
    if stdout.readline().strip()!='READY':
        error=stderr.read().decode();c.close()
        raise RuntimeError('PHY timer not ready: '+error)
    return c,stdin,stdout,stderr

class RadioRun:
    """Only the radio controller receives future PHY segments."""
    def __init__(self, profile, condition, output, trajectory, devices=None):
        self.profile,self.condition,self.output=profile,condition,Path(output)
        self.devices=devices or CONFIG['devices']
        self.segments=device_segments(profile,condition,trajectory['devices'],trajectory['horizon_s'])
        self.seed=trajectory['seed']
        self.timers=[];self.host_start=None;self.dispatch={};self.record=None

    def prepare(self):
        for d in self.devices:
            self.timers.append((d,start_timer(d,self.segments[d['name']])))

    def start(self,t0):
        self.host_start=t0
        for d,(_,stdin,_,_) in self.timers:
            self.dispatch[d['name']]=time.perf_counter()
            stdin.write('GO\n');stdin.flush()

    def stop(self):
        results,issues={},[]
        for d,(_,stdin,_,_) in self.timers:
            try:stdin.write('STOP\n');stdin.flush()
            except OSError as exc:issues.append(d['name']+': '+str(exc))
        for d,(c,_,stdout,stderr) in self.timers:
            try:
                raw=stdout.read().decode()
                if stdout.channel.recv_exit_status():raise RuntimeError(stderr.read().decode())
                result=json.loads(raw);results[d['name']]=result
                issues.extend(d['name']+': '+v for v in execution_issues(self.segments[d['name']],result))
            except (OSError,RuntimeError,ValueError) as exc:issues.append(d['name']+': '+str(exc))
            finally:c.close()
        restored=restore_all()
        for name,s in restored.items():
            if s.get('rate_ctl')!='RA' or s.get('bw_ctl')!='Auto' or not s.get('tx_bw_mode','').startswith('0x21'):
                issues.append(name+': restoration incomplete')
        self.record=dict(condition=self.condition,seed=self.seed,host_start=self.host_start,
            host_dispatch_monotonic=self.dispatch,segments=self.segments,devices=results,
            restored=restored,issues=issues,valid=not issues and len(results)==len(self.devices))
        save(self.output,self.record)
        return self.record
