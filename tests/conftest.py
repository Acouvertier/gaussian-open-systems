"""
Shared fixtures and helpers for the gaussian_systems test suite.

Conventions used throughout (match the library):
    - phase-space ordering (x_1, ..., x_n, p_1, ..., p_n)
    - vacuum covariance V = I/2  (hbar = 1),  [R_i, R_j] = i * Omega_ij
    - mode indices are 1-based tuples, e.g. (1, 2)
    - fidelity is the squared (Uhlmann) fidelity: |<psi|phi>|^2 for pure states
"""
import numpy as np
import pytest

from gaussian_systems.initial_state import GaussianCVState

# Tolerances ------------------------------------------------------------------
ATOL = 1e-10       # exact algebraic identities (symplecticity, round trips, closed forms)
ATOL_PURE = 1e-7   # pure-state fidelities lose digits because det(V + i*Omega/2) ~ 0
ATOL_ODE = 1e-8    # comparisons against scipy.integrate.solve_ivp


# Helpers ---------------------------------------------------------------------
def as_tuple(state):
    """(mean_vector, covariance_matrix) pair, the input format of the metric functions."""
    return (state.mean_vector, state.covariance_matrix)


def random_gaussian_state(n, rng):
    """
    Generic mixed n-mode Gaussian state built only from library operations.

    Random thermal occupations, then a random squeeze and displacement on every
    mode, then random beamsplitter and two-mode squeezing on neighbouring pairs.
    Physical by construction.
    """
    state = GaussianCVState.thermal(n, rng.uniform(0.0, 1.0, n))
    for k in range(1, n + 1):
        state.single_mode_squeeze((rng.uniform(0.0, 0.8), rng.uniform(0.0, 2 * np.pi)), k)
        state.single_mode_displacement(complex(*rng.normal(0.0, 1.0, 2)), k)
    for i in range(1, n):
        state.two_mode_mix((rng.uniform(0.0, np.pi), rng.uniform(0.0, 2 * np.pi)), (i, i + 1))
        state.two_mode_squeeze((rng.uniform(0.0, 0.5), rng.uniform(0.0, 2 * np.pi)), (i, i + 1))
    return state


# Fixtures --------------------------------------------------------------------
@pytest.fixture
def rng():
    """Seeded generator so random tests are reproducible."""
    return np.random.default_rng(1234)


@pytest.fixture(params=[1, 2, 3, 4], ids=lambda n: f"n={n}")
def n_modes(request):
    """Run a test once per mode count. n = 3, 4 exercise the general n-mode code paths."""
    return request.param


@pytest.fixture
def vacuum(n_modes):
    return GaussianCVState.vacuum(n_modes)


@pytest.fixture
def random_state(n_modes, rng):
    return random_gaussian_state(n_modes, rng)


@pytest.fixture
def tmsv():
    """Two-mode squeezed vacuum with r = 0.6, phase 0. Returns (r, state)."""
    r = 0.6
    return r, GaussianCVState.vacuum(2).two_mode_squeeze((r, 0.0), (1, 2))
