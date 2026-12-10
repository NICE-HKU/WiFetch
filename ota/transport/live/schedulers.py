"""Index-only WiFetch and the progressive scheduling baselines used in live inference."""
from __future__ import annotations

from sim.wrsim.baselines import EXEC_MODE, make_baseline
from sim.wrsim.wifetch import WiFetch, WiFetchConfig

METHODS = {"WiFetch": "WiFetch", "bundle-SRPT": "TCA-prog",
           "Airtime-SRPT": "SRPT-airtime",
           "Smith-ordered bundle-SRPT": "TCA-prog (value-aware)",
           "Value-aware SEDF-SAF": "SEDF-SAF (value-aware)"}
SHARED_GPU = dict(gpu_mode="shared", gpu_reserve=True)


def make_scheduler(method: str, inst, cfg, seed: int, record_epochs: bool = True):
    if method in ("WiFetch", "WiFetch-noGPUprice"):
        nu = method == "WiFetch"
        kw = dict(exec_mode="progressive", H=cfg.rollout_H, lam0=inst.meta.get("lam0", 0.0),
                  lam_floor_optional=inst.meta.get("lam_floor", 0.0), overload_rule=cfg.overload_rule,
                  mu0=inst.meta.get("mu0", 0.0), gpu_price=nu, nu0=inst.meta.get("nu0", 0.0) if nu else 0.0,
                  nu_floor_optional=inst.meta.get("nu0", 0.0) if nu else 0.0, joint_rollouts=False,
                  record_epochs=record_epochs)
        return WiFetch(WiFetchConfig(seed=seed, name=method, **kw)), "progressive"
    if method in METHODS:
        name = METHODS[method]
        options = dict(H=cfg.rollout_H, record_epochs=record_epochs) if name.startswith("SEDF-SAF") else {}
        sch = make_baseline(name, view_select="solo", seed=seed, **options)
        if hasattr(sch, "record_epochs"):
            sch.record_epochs = record_epochs
        return sch, EXEC_MODE.get(name, "progressive")
    raise ValueError(method)
