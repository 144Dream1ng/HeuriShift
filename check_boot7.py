"""Independent numerical verifier for a two-sided 95% bootstrap-t interval.

Each resample is processed explicitly, row by row, with the standard library's
statistics module. NumPy supplies only input validation, the index draws, and
the linear quantiles.
"""

import math
import statistics

import numpy as np

SEED = 740000
RESAMPLES = 10000
MIN_VALID = 9900


def verify(d):
    """Return (valid_count, low, high) for one component.

    d is an ordered 1D sequence of finite paired mean differences. Order
    matters because the seeded resampling indices refer to positions in d.

    Both endpoints are None if the observed standard error is zero or if fewer
    than MIN_VALID resamples are non-constant. Raises ValueError if d is empty,
    not one-dimensional, or contains non-finite values.
    """
    array = np.asarray(d, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError("d must be one-dimensional")
    if array.size == 0:
        raise ValueError("d must not be empty")
    if not np.isfinite(array).all():
        raise ValueError("d must contain only finite values")

    values = array.tolist()
    n = len(values)
    if n == 1:
        # Every resample is constant, and the ddof=1 deviation is undefined.
        return 0, None, None

    root_n = math.sqrt(n)
    observed_mean = statistics.fmean(values)
    observed_se = statistics.stdev(values) / root_n

    indices = np.random.default_rng(SEED).integers(0, n, size=(RESAMPLES, n))

    t_values = []
    for row in indices:
        sample = [values[i] for i in row.tolist()]
        if min(sample) == max(sample):
            continue
        sample_se = statistics.stdev(sample) / root_n
        if sample_se == 0.0:
            # Guard against underflow for extremely small spreads.
            continue
        t_values.append((statistics.fmean(sample) - observed_mean) / sample_se)

    valid_count = len(t_values)
    if observed_se == 0.0 or valid_count < MIN_VALID:
        return valid_count, None, None

    t_upper = float(np.quantile(t_values, 0.975, method="linear"))
    t_lower = float(np.quantile(t_values, 0.025, method="linear"))

    # Inversion swaps the tails: the upper t quantile gives the lower endpoint.
    low = observed_mean - t_upper * observed_se
    high = observed_mean - t_lower * observed_se
    return valid_count, low, high
