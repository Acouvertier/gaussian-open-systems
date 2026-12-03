"""GaussianSolution: trajectory container and time-trace helpers."""
import numpy as np
import pytest

from gaussian_systems.initial_state import GaussianCVState
from gaussian_systems.systems import GaussianCVSystem
from gaussian_systems import metrics as M
from conftest import ATOL

TODO = "not implemented yet"


@pytest.fixture
def solution():
    """A short damped 2-mode TMSV trajectory to reuse below."""
    state = GaussianCVState.vacuum(2).two_mode_squeeze((0.5, 0.0), (1, 2))
    system = GaussianCVSystem.free_evolution(2).multi_annihilation_dissipator((1,), 0.3)
    return system.evolve_state(state, np.linspace(0.0, 3.0, 7))


def test_trace_lengths_match_time_grid(solution):
    """Every *_time_trace and the stored means/covariances have len(t_eval) entries."""
    pytest.skip(TODO)


def test_entanglement_trace_matches_direct_metric(solution):
    """entanglement_time_trace()[k] == compute_logarithmic_negativity(covariance_matrices[k])."""
    pytest.skip(TODO)


def test_entanglement_decays_monotonically_under_loss(solution):
    """Local loss on a TMSV: E_N(t) is non-increasing."""
    pytest.skip(TODO)


def test_purity_and_entropy_traces_are_consistent(solution):
    """entropy == -ln(purity) at every time, for the full state and for subsystem (1,)."""
    pytest.skip(TODO)


def test_fidelity_to_initial_state_starts_at_one(solution):
    """fidelity_time_trace_fixed(initial_state)[0] == 1 (full state and subsystem (1,))."""
    pytest.skip(TODO)
