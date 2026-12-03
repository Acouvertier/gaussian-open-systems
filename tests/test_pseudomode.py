"""Single-pole Ornstein-Uhlenbeck pseudomode embedding."""
import numpy as np
import pytest

from gaussian_systems.initial_state import GaussianCVState
from gaussian_systems.systems import GaussianCVSystem, single_pole_ou_embedding
from gaussian_systems.conventions import covariance_subsystem, mean_subsystem
from conftest import ATOL

TODO = "not implemented yet"


def test_embedding_adds_one_mode():
    """2-mode state/system -> embedded state.n == system.n == 3."""
    pytest.skip(TODO)


def test_embedded_state_restricts_to_original_state(random_state):
    """Subsystem (1..n) of the embedded state equals the original mean and covariance."""
    pytest.skip(TODO)


def test_pseudomode_starts_thermal_and_uncorrelated():
    """Mode n+1 block == (nbar + 1/2) I; all correlations with modes 1..n are 0."""
    pytest.skip(TODO)


def test_pseudomode_damping_rate_is_twice_memory_rate():
    """
    The pseudomode's own Lindblad term has rate 2*lambda, so with no coupling
    (decay_rate = 0) its amplitude decays as e^{-lambda t}.
    """
    pytest.skip(TODO)


def test_markov_limit_reproduces_direct_damping():
    """
    Annihilation coupling with decay_rate Gamma and memory_rate lambda >> Gamma:
    the reduced system dynamics approach multi_annihilation_dissipator((1,), Gamma).
    Compare a coherent-state mean (alpha = 1, Gamma = 0.3, t = 1 and 3) with the
    direct Markov evolution. The error scales as 1/lambda: about 3e-3 at lambda = 50
    and 8e-4 at lambda = 200, so assert err < 0.2 / lambda for both, and that the
    lambda = 200 error is smaller.
    """
    pytest.skip(TODO)


@pytest.mark.parametrize("coupling", ["position", "momentum", "annihilation"])
def test_each_coupling_type_builds_a_physical_evolution(coupling):
    """Embedding + evolve_state runs and every covariance stays physical."""
    pytest.skip(TODO)


def test_coupling_types_length_must_match_subsystem():
    """subsystem=(1, 2) with coupling_types=('position',) raises ValueError."""
    pytest.skip(TODO)


def test_unknown_coupling_type_raises():
    """coupling_types=('number',) raises ValueError."""
    pytest.skip(TODO)
