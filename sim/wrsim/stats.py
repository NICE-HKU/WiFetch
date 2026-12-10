"""Mean and 95% confidence intervals over random instances."""
from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np

Z95 = 1.959963984540054


def mean_ci(values: Sequence[float]) -> Tuple[float, float]:
    """(mean, half-width of the 95% normal CI). Instances are i.i.d., n >= 200."""
    x = np.asarray(list(values), dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return math.nan, math.nan
    if n == 1:
        return float(x[0]), 0.0
    return float(x.mean()), float(Z95 * x.std(ddof=1) / math.sqrt(n))
