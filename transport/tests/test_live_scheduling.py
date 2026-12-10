"""Application comparisons use the same input realization at each memory budget."""
import numpy as np
import pytest

from transport.live.schedulers import METHODS, make_scheduler
from transport.live.workload import make_instance


@pytest.mark.parametrize("small,large", [("App256_20", "App8000_20"), ("App256_12", "App8000_12")])
def test_matched_application_inputs(small, large):
    first, cfg = make_instance(small, 1, 3)
    second, _ = make_instance(large, 1, 3)
    assert (first.mbar, second.mbar) == (256e6, 8000e6)

    def arrivals(instance):
        return [(task.meta["id"], task.arrival, task.deadline, task.meta["value"],
                 [(v.source, v.size) for v in task.views]) for task in instance.tasks]

    assert arrivals(first) == arrivals(second)
    assert first.paths.keys() == second.paths.keys()
    assert all(np.array_equal(path, second.paths[source]) for source, path in first.paths.items())
    assert list(METHODS) == ["WiFetch", "bundle-SRPT", "Airtime-SRPT", "Smith-ordered bundle-SRPT", "Value-aware SEDF-SAF"]
    for method in METHODS:
        _, mode = make_scheduler(method, first, cfg, 1)
        assert mode == "progressive"
