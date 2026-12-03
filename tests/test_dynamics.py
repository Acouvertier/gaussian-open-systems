"""Time evolution: closed-form dynamics, steady states, and an independent ODE cross-check."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from gaussian_systems.initial_state import GaussianCVState
from gaussian_systems.systems import GaussianCVSystem
from gaussian_systems.conventions import is_physical_covariance_matrix
from conftest import ATOL, ATOL_ODE, random_gaussian_state

TODO = "not implemented yet"


def test_t_equals_zero_returns_initial_state(random_state):
    """Any system; evolve to t_eval = [0.0]: mean and covariance equal the input."""
    pytest.skip(TODO)


def test_free_rotation_of_coherent_state():
    """
    free_evolution(1, [w]), coherent alpha: mean(t) = R(-w t) mean(0), i.e.
        x(t) = x0 cos wt + p0 sin wt,   p(t) = p0 cos wt - x0 sin wt.
    Covariance stays I/2.
    """
    pytest.skip(TODO)


def test_amplitude_damping_of_coherent_state():
    """
    multi_annihilation_dissipator((1,), gamma) on coherent alpha:
        ||mean(t)|| = ||mean(0)|| e^{-gamma t / 2}, and V(t) == I/2 for all t (stays coherent).
    """
    pytest.skip(TODO)


@pytest.mark.parametrize("nbar", [0.0, 0.7])
def test_thermal_dissipator_relaxes_to_thermal_steady_state(nbar):
    """
    Start from a squeezed state; after t >> 1/gamma: V -> (nbar + 1/2) I and
    purity -> 1/(2 nbar + 1).
    """
    pytest.skip(TODO)


def test_collective_damping_leaves_antisymmetric_mode_dark():
    """
    multi_annihilation_dissipator((1, 2), gamma) couples only to (a1 + a2)/sqrt(2).
    Displace the antisymmetric mode: alpha on mode 1, -alpha on mode 2.
    The mean must stay constant for all t (dark state).
    """
    pytest.skip(TODO)


def test_evolution_matches_lyapunov_ode(rng):
    """
    Random 2-mode system (couplings + dissipators), random state.
    Integrate dV/dt = A V + V A^T + D with solve_ivp (rtol 1e-10, atol 1e-12),
    compare with evolve_state at the final time to ATOL_ODE. Same for dm/dt = A m.
    """
    pytest.skip(TODO)


def test_evolution_preserves_physicality(rng):
    """Random 3-mode dissipative system over 50 time points: every V is physical and symmetric."""
    pytest.skip(TODO)


def test_input_state_is_not_modified():
    """evolve_state does not change the GaussianCVState passed in."""
    pytest.skip(TODO)


def test_mismatched_state_and_system_raise():
    """2-mode system with a 3-mode state raises ValueError."""
    pytest.skip(TODO)


@pytest.mark.parametrize(
    "t_eval",
    [np.array([]), np.array([1.0, 0.5]), np.array([-1.0, 0.0])],
    ids=["empty", "decreasing", "negative"],
)
def test_invalid_time_grids_raise(t_eval):
    """Each raises ValueError."""
    pytest.skip(TODO)
