"""Run the device driver controls with the configured user."""

import json

from .remote import ROOT

def sudo(client, device, cmd):
    credentials = json.loads((ROOT / '.credentials.json').read_text(encoding='utf-8'))
    stdin, out, err = client.exec_command('sudo -S -p "" ' + cmd)
    stdin.write(credentials[device['name']] + '\n')
    stdin.flush()
    stdin.channel.shutdown_write()
    stdout, stderr = out.read().decode(), err.read().decode()
    if out.channel.recv_exit_status():
        raise RuntimeError(device['name'] + ': ' + stderr)
    return stdout
