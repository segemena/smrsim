"""Shared bounded output grid for the adaptive integration helpers."""

import numpy as np
from numpy.typing import NDArray


def output_grid(t_end: float, dt_out: float) -> NDArray[np.float64]:
    """Uniform requested samples in [0, t_end], snapping a roundoff-close endpoint.

    Both arguments are finite positive seconds. A genuinely off-grid final time is
    not added; segmented integration may still use it internally to seed a restart.
    """
    if not np.isfinite(t_end) or t_end <= 0:
        raise ValueError("t_end must be finite and positive")
    if not np.isfinite(dt_out) or dt_out <= 0:
        raise ValueError("dt_out must be finite and positive")
    count = t_end / dt_out
    n = int(np.floor(count + 8 * np.finfo(float).eps * max(1.0, count)))
    return np.minimum(np.arange(n + 1, dtype=float) * dt_out, t_end)
