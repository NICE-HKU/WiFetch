"""Delivery measurements on the host monotonic clock."""
import numpy as np


def percentiles(prefix, values):
    return {f'{prefix}_p{p}': float(np.percentile(values,p)) if values else None for p in (50,95,99)}


def delivery_summary(records, commits, controls):
    total = sum(r.g.nbytes for r in records)
    delivered = sum(min(r.unique_bytes,r.g.nbytes) for r in records)
    in_window = sum(min(r.authorized_unique_bytes,r.g.nbytes) for r in records)
    out = dict(granted_bytes=total,delivered_unique_bytes=delivered,
               delivery_fraction=delivered/total if total else None,
               authorized_window_fraction=in_window/total if total else None,
               delivery_bias_fraction=(sum(r.unique_bytes for r in records)-total)/total if total else None,
               excess_grant_bytes=sum(max(0,r.unique_bytes-r.g.nbytes) for r in records),
               absolute_grant_deviation_mean=float(np.mean([abs(r.unique_bytes/r.g.nbytes-1) for r in records if r.g.nbytes])) if records else None,
               incomplete_grant_fraction=sum(r.unique_bytes<r.g.nbytes for r in records)/max(1,len(records)))
    out.update(percentiles('descriptor_rtt_ms',[c['rtt_ms'] for c in controls if c['kind']=='DESC_ACK']))
    out.update(percentiles('cancel_rtt_ms',[c['rtt_ms'] for c in controls if c['kind']=='CANCEL_ACK']))
    out.update(percentiles('view_completion_ms',[(c['t_visible']-c['t_reserved'])*1000 for c in commits if c.get('t_reserved') is not None]))
    stalls=[]
    for source in sorted({r.g.source for r in records}):
        active=set();progress=set()
        for r in records:
            if r.g.source!=source:continue
            start=r.g.t_sent+r.g.start_rel
            end=r.g.t_sent+r.g.end_rel
            if r.unique_bytes>=r.g.nbytes and r.t_last_byte is not None:
                end=min(end,r.t_last_byte)
            active.update(range(int(start*100),int(end*100)+1))
            progress.update(r.progress_bins)
        run=0;last=None
        for b in sorted(active):
            if b in progress or (last is not None and b!=last+1):
                if run>=10:stalls.append(run/100)
                run=0
            if b not in progress:run+=1
            last=b
        if run>=10:stalls.append(run/100)
    out.update(stall_count=len(stalls),stall_total_s=sum(stalls),stall_max_s=max(stalls,default=0.),
               stall_threshold_s=.1,stall_resolution_s=.01)
    return out
