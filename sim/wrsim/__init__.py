"""wrsim: a lightweight event-driven simulator for wireless remote writes into GPU
memory with progressive (in-order pipelined) execution, plus the slotted engine
and the WiFetch scheduler of Algorithm 1 (Section 4.5).

Model (paper Section 3): one preemptive airtime resource shared by all writes
(Assumption 1, airtime linearity), every view is one bounded write that commits
when its last byte lands, and the GPU processes the views of a task in commit
order (Assumption 3), the j-th committed view taking g_{k,j} and the answer
step h_k after the last used view.

Two execution back-ends share the task model:
  * `simulator.py`  event-driven, continuous time (E1-E3: sequencing only);
  * `engine.py`     slotted, with memory slots, admission/termination, prices
                    (E4-E5: `wifetch.py`, `baselines.py`, `exact.py`).
"""

from .model import View, Task, Instance
from .rates import RateProcess, ConstantRate, PiecewiseRate, markov_rate, two_state_markov
from .policies import (
    Policy, FIFO, StormStyle, SRPTAirtime, EDFWrite, BundleSRPT, SEDFSAF, FixedLabelEDF,
    POLICIES,
)
from .simulator import Simulator, RunResult, TaskResult, simulate
from .pipeline import answer_times, staged_deadlines, demand_test, prefix_outcome
from .utility import Utility, AnswerStep
from .channel import MarkovChannel, SoloTables, heterogeneous_ctmc
from .engine import Engine, SlotInstance, RunMetrics, Scheduler
from .wifetch import WiFetch, WiFetchConfig
from .baselines import SimpleScheduler, make_baseline, EXEC_MODE
from .workload import SynthConfig, make_synth_instance
from .exact import TaskDP, lagrangian_bound, offline_optimum, DPPricedScheduler, make_small_instance

__all__ = [
    "View", "Task", "Instance",
    "RateProcess", "ConstantRate", "PiecewiseRate", "markov_rate", "two_state_markov",
    "Policy", "FIFO", "StormStyle", "SRPTAirtime", "EDFWrite", "BundleSRPT", "SEDFSAF",
    "FixedLabelEDF", "POLICIES",
    "Simulator", "RunResult", "TaskResult", "simulate",
    "answer_times", "staged_deadlines", "demand_test", "prefix_outcome",
    "Utility", "AnswerStep", "MarkovChannel", "SoloTables", "heterogeneous_ctmc",
    "Engine", "SlotInstance", "RunMetrics", "Scheduler", "WiFetch", "WiFetchConfig",
    "SimpleScheduler", "make_baseline", "EXEC_MODE", "SynthConfig", "make_synth_instance",
    "TaskDP", "lagrangian_bound", "offline_optimum", "DPPricedScheduler", "make_small_instance",
]
