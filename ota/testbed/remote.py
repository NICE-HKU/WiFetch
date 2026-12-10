"""Configure the Jetson clients and launch the recorded wireless workload."""

from __future__ import annotations

import concurrent.futures

import io

import json

import shlex

import tarfile

import time

from pathlib import Path

import paramiko

ROOT = Path(__file__).resolve().parents[1]

CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


def connect(device):
    secrets = json.loads((ROOT / ".credentials.json").read_text(encoding="utf-8"))
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(device["host"], username=device["user"], password=secrets[device["name"]],
                   timeout=15, banner_timeout=15, auth_timeout=15, look_for_keys=False, allow_agent=False)
    return client

def command(client, cmd, timeout=120):
    _, out, err = client.exec_command(cmd, timeout=timeout)
    stdout, stderr = out.read().decode(errors="replace"), err.read().decode(errors="replace")
    rc = out.channel.recv_exit_status()
    if rc:
        raise RuntimeError(f"remote exit {rc}: {cmd}\n{stdout}\n{stderr}")
    return stdout + stderr

def archive():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for folder in ("transport/common", "transport/t1", "testbed"):
            for path in (ROOT / folder).glob("*.py"):
                tar.add(path, arcname=path.relative_to(ROOT).as_posix())
        for name in ("transport/__init__.py", "transport/harness/__init__.py", "transport/harness/api.py"):
            tar.add(ROOT / name, arcname=name)
    return buf.getvalue()

def deploy_one(device, bundle, install=True):
    c = connect(device)
    root = device["root"]
    try:
        command(c, f"mkdir -p {shlex.quote(root)}")
        with c.open_sftp() as s:
            s.putfo(io.BytesIO(bundle), root + "/client.tar.gz")
        command(c, f"cd {shlex.quote(root)} && tar -xzf client.tar.gz && mkdir -p logs payloads")
        if install:
            script = f"""set -eu
cd {shlex.quote(root)}
if [ ! -x tools/uv ]; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$PWD/tools" UV_NO_MODIFY_PATH=1 sh
fi
export UV_PYTHON_INSTALL_DIR="$PWD/python"
export UV_CACHE_DIR="$PWD/.cache"
if [ ! -x .venv/bin/python ]; then
  tools/uv python install 3.12
  tools/uv venv --python 3.12 .venv
fi
tools/uv pip install --python .venv/bin/python numpy==2.5.4
.venv/bin/python -c 'import sys,numpy; print(sys.version, numpy.__version__)'
"""
            print(device["name"], command(c, "bash -s <<'OTA_SCRIPT'\n" + script + "\nOTA_SCRIPT", 600), flush=True)
        return device["name"]
    finally:
        c.close()

def deploy(install=True):
    bundle = archive()
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(deploy_one, d, bundle, install) for d in CONFIG["devices"]]
        for job in jobs:
            print("deployed", job.result(), flush=True)

def power_save_off():
    credentials=json.loads((ROOT/'.credentials.json').read_text(encoding='utf-8'))
    states={}
    for d in CONFIG['devices']:
        c=connect(d)
        try:
            stdin,out,err=c.exec_command('sudo -S -p "" iw dev '+d['interface']+' set power_save off')
            stdin.write(credentials[d['name']]+'\n');stdin.flush();stdin.channel.shutdown_write()
            stdout,stderr=out.read().decode(),err.read().decode()
            if out.channel.recv_exit_status():raise RuntimeError(d['name']+': '+stderr)
            state=command(c,'iw dev '+d['interface']+' get power_save').strip()
            if state!='Power save: off':raise RuntimeError(d['name']+': '+state)
            states[d['name']]=state
        finally:c.close()
    return states

class Clients:
    def __init__(self, port, run_dir, manifest=None, sources=None):
        self.port = port
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.manifest, self.sources = manifest, sources
        self.processes = []

    def _start_one(self, d):
        c = connect(d)
        root = d["root"]
        source_ids = d["sources"] if self.sources is None else [s for s in d["sources"] if s in self.sources]
        if not source_ids:
            c.close()
            return None
        manifest_arg = ""
        try:
            if self.manifest:
                entries = {vid: path for vid, (src, path) in self.manifest.items() if src in source_ids}
                files = {}
                local_manifest = {}
                for vid, path in entries.items():
                    path = Path(path)
                    local_manifest[str(vid)] = root + "/payloads/" + path.name
                    files[path.name] = path
                with c.open_sftp() as s:
                    for name, path in files.items():
                        remote = root + "/payloads/" + name
                        try:
                            size = s.stat(remote).st_size
                        except OSError:
                            size = -1
                        if size != path.stat().st_size:
                            s.put(str(path), remote)
                    s.putfo(io.BytesIO(json.dumps(local_manifest).encode()), root + "/manifest.json")
                manifest_arg = " --manifest manifest.json"
            tag = self.run_dir.name
            log = root + "/logs/" + tag + ".log"
            args = f".venv/bin/python -u -m transport.t1.client --sources {','.join(map(str, source_ids))} --host {CONFIG['host']}:{self.port} --port-base 0{manifest_arg}"
            pid = int(command(c, f"cd {shlex.quote(root)}; nohup {args} >{shlex.quote(log)} 2>&1 </dev/null & echo $!").strip())
            telemetry = log + '.wireless.json'
            monitor = (f'.venv/bin/python -m testbed.telemetry --interface {d["interface"]} '
                       f'--pid {pid} --out {shlex.quote(telemetry)}')
            monitor_pid = int(command(c, f"cd {shlex.quote(root)}; nohup {monitor} >{shlex.quote(log+'.telemetry.log')} 2>&1 </dev/null & echo $!").strip())
            return (d, c, pid, log, monitor_pid, telemetry)
        except BaseException:
            c.close()
            raise

    def start(self):
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            jobs = [pool.submit(self._start_one, d) for d in CONFIG["devices"]]
            errors = []
            for job in jobs:
                try:
                    p = job.result()
                    if p:
                        self.processes.append(p)
                except Exception as e:
                    errors.append(e)
            if errors:
                self.stop()
                raise errors[0]

    def stop(self):
        for d, c, pid, log, monitor_pid, telemetry in self.processes:
            try:
                command(c, f"kill -TERM {monitor_pid} 2>/dev/null || true")
                time.sleep(1.)
                command(c, f"kill -TERM {pid} 2>/dev/null || true")
                with c.open_sftp() as s:
                    s.get(log, str(self.run_dir / (d["name"] + ".log")))
                    try:
                        s.get(telemetry, str(self.run_dir / (d["name"] + '.wireless.json')))
                    except OSError:
                        (self.run_dir / (d['name']+'.telemetry_unavailable.txt')).write_text('Local sampler output unavailable.\n')
            finally:
                c.close()
        self.processes.clear()
