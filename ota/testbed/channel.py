"""Map driver settings to calibrated wireless service."""

from __future__ import annotations

import json

import os

from collections import defaultdict

import numpy as np

from sim.wrsim.channel import MarkovChannel

from .remote import CONFIG, ROOT

def apply_phy_model(inst, profile, condition):
    for d in CONFIG['devices']:
        item=profile['models'][condition][d['name']][str(inst.delta)]
        for source in d['sources']:
            inst.channels[source]=MarkovChannel(item['rates_Bps'],np.array(item['P']),inst.delta,d['name'])
            inst.paths[source]=np.zeros(inst.n_slots,dtype=int)
    inst.meta['radio_condition']=condition

def calibrated_channels(inst):
    from pathlib import Path
    profile=json.loads(Path(os.environ.get('OTA_CALIBRATION', ROOT/'results/calibration/profile.json')).read_text(encoding='utf-8'))
    for d in CONFIG['devices']:
        item=profile['devices'][d['name']][str(inst.delta)]
        for s in d['sources']:
            if s in inst.channels:
                inst.channels[s]=MarkovChannel(item['rates_Bps'],np.array(item['P']),inst.delta,d['name'])
                inst.paths[s]=np.zeros(inst.n_slots,dtype=int)
    inst.meta['channel']='measured_wifi'
    return profile

class ServiceFeedback:
    """Mature grant windows provide delivery feedback shared by one physical radio.

    Service is capped by the grant, so full delivery leaves the calibrated capacity
    unchanged. Incomplete delivery reduces the estimate; successful delivery recovers
    it toward the calibration. No-grant intervals are not outage observations.
    """
    def __init__(self, channels, settle=.15):
        self.channels,self.settle=channels,settle
        self.device={s:d['name'] for d in CONFIG['devices'] for s in d['sources']}
        self.sources={d['name']:d['sources'] for d in CONFIG['devices']}
        self.est={name:channels[src[0]].mean_rate() for name,src in self.sources.items() if src[0] in channels}
        self.index=0
        self.trace=[]

    def update(self,records,now):
        groups=defaultdict(list)
        while self.index<len(records):
            rec=records[self.index]
            if rec.g.t_sent+rec.g.end_rel+self.settle>now: break
            self.index+=1
            groups[self.device[rec.g.source]].append(rec)
        for name,recs in groups.items():
            windows=sorted((r.g.t_sent+r.g.start_rel,r.g.t_sent+r.g.end_rel) for r in recs)
            seconds=0.; end=-float('inf')
            for start,stop in windows:
                seconds+=max(0.,stop-max(start,end));end=max(end,stop)
            granted=sum(r.g.nbytes for r in recs)
            got=sum(min(r.unique_bytes,r.g.nbytes) for r in recs)
            if seconds<=0 or granted<=0: continue
            base=self.channels[self.sources[name][0]].mean_rate()
            ratio=got/granted
            target=base if ratio>=.95 else got/seconds
            self.est[name]=max(1.,.8*self.est[name]+.2*target)
            self.trace.append(dict(t=now,device=name,granted=granted,received=got,authorized_s=seconds,
                                   delivery_fraction=ratio,estimate_Bps=self.est[name]))

    def state(self,source):
        ch=self.channels[source]
        return int(np.abs(ch.rates-self.est[self.device[source]]).argmin())

class MeasuredChannelMixin:
    def init_feedback(self,settle=.15):
        self.feedback=ServiceFeedback(self.channels,settle)
        # Base implementation's per-view estimator is disabled; state_now below is causal.
        self.csi='calibrated'

    def state_now(self,source):
        if hasattr(self,'feedback'): return self.feedback.state(source)
        ch=self.channels[source]
        return int(np.abs(ch.rates-ch.mean_rate()).argmin())

    def _apply_events(self):
        super()._apply_events()
        if hasattr(self,'feedback'):
            self.feedback.update(self.transport.grant_records(),self.clock())
