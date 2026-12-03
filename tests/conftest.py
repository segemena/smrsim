"""Shared fixtures and helpers for the smrsim test-suite."""

import os

# One BLAS thread (review 2026-09-09 R5 / W4): the closed-loop bit-identity tests compare two
# BDF trajectories with `np.array_equal`, and a multithreaded OpenBLAS / MKL is not
# bit-deterministic across runs (one failure in three under load in the Cowork container).
# Must precede the first numpy import; the CI workflow sets the same variables job-wide.
# The linear algebra here is 20-70 states, where one thread is also the fastest.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from smrsim import (
    CORE_DISSERTATION_A1,
    CORE_MATLAB_2016,
    PRESSURIZER_DISSERTATION_C1,
    PRESSURIZER_MATLAB_2016,
    Pressurizer,
    ReactorCore,
)


@pytest.fixture(params=["A1", "MATLAB_2016"])
def core(request):
    return ReactorCore(CORE_DISSERTATION_A1 if request.param == "A1" else CORE_MATLAB_2016)


@pytest.fixture(params=["C1", "MATLAB_2016"])
def pressurizer(request):
    return Pressurizer(
        PRESSURIZER_DISSERTATION_C1 if request.param == "C1" else PRESSURIZER_MATLAB_2016
    )


@pytest.fixture
def pressurizer_full():
    return Pressurizer(PRESSURIZER_DISSERTATION_C1)


def rhs_is_zero(model, x, u, rel=1e-9):
    """True when every RHS component is below rel * max(|state|, 1) per second."""
    r = np.asarray(model.rhs(0.0, x, u))
    scale = np.maximum(np.abs(np.asarray(x, float)), 1.0)
    return bool(np.all(np.abs(r) <= rel * scale))
