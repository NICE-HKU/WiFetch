"""Seeded PHY segments and execution checks, independent of task scheduling."""
from __future__ import annotations

import random

RATES = {'ofdm6': 0x04, 'ofdm9': 0x05, 'ofdm12': 0x06,
         'vht0': 0x2c, 'vht1': 0x2d}
RADIOS = ('stable', 'single_dynamic', 'multi_dynamic')


def fixed_segments(rate, horizon):
    return [dict(start_s=0., duration_s=float(horizon), rate=int(rate))]


def random_segments(seed, device, horizon):
    rng = random.Random(f'wifetch-phy:{seed}:{device}')
    segments, start = [], 0.
    while start < horizon:
        rate = rng.choice(list(RATES.values()))
        duration = rng.uniform(1., 3.)
        segments.append(dict(start_s=start, duration_s=duration, rate=rate))
        start += duration
    return segments


def device_segments(profile, condition, trajectories, horizon):
    return {name: trajectories[name] if condition=='multi_dynamic' or
            (condition=='single_dynamic' and name=='agx') else fixed_segments(item['rate'], horizon)
            for name, item in profile['selection'].items()}


def select_fixed(rows):
    mean = sum(r['mean_mbps'] for r in rows)/len(rows)
    best = min(rows, key=lambda r: (abs(r['mean_mbps']-mean), r['mean_mbps'], r['rate']))
    return dict(label=best['label'], rate=best['rate'], bw=0,
                scan_mbps=best['mean_mbps'], five_rate_mean_mbps=mean)


def execute_segments(segments, apply, clock, wait):
    """wait(timeout) returns true on STOP; every reached segment is recorded."""
    start = clock()
    actions, previous = [], None
    reason = 'horizon'
    for index, segment in enumerate(segments):
        while clock()-start < segment['start_s']:
            if wait(min(.02, segment['start_s']-(clock()-start))):
                return dict(actions=actions, elapsed_s=clock()-start, reason='stop')
        changed = segment['rate'] != previous
        if changed:
            applied = apply(segment['rate'])
            previous = segment['rate']
        actions.append(dict(index=index, planned_s=segment['start_s'], t=clock()-start,
                            rate=segment['rate'], changed=changed, state=applied))
    horizon = segments[-1]['start_s']+segments[-1]['duration_s']
    while clock()-start < horizon:
        if wait(min(.02, horizon-(clock()-start))):
            reason = 'stop'; break
    return dict(actions=actions, elapsed_s=clock()-start, reason=reason)


def execution_issues(segments, result, max_late=.1):
    actions = result['actions']
    elapsed = result['elapsed_s']
    expected = [s for s in segments if s['start_s'] < elapsed]
    problems = []
    if result['reason'] != 'stop': problems.append('trajectory exhausted before STOP')
    if len(actions) != len(expected): problems.append('segment count differs')
    for index, (segment, action) in enumerate(zip(expected, actions)):
        if action['index'] != index or action['rate'] != segment['rate'] or action['planned_s'] != segment['start_s']:
            problems.append(f'segment {index}: plan differs')
        if not -.001 <= action['t']-segment['start_s'] <= max_late:
            problems.append(f'segment {index}: execution delay {action["t"]-segment["start_s"]:.6f}s')
        changed = index==0 or segment['rate'] != expected[index-1]['rate']
        if action['changed'] != changed: problems.append(f'segment {index}: change flag differs')
        if f'0x{segment["rate"]:02x} 0' not in action['state'].lower():
            problems.append(f'segment {index}: driver rate differs')
    return problems
