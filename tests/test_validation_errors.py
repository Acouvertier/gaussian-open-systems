"""Input validation: bad inputs must fail loudly with the right exception type."""
import numpy as np
import pytest

from gaussian_systems import conventions as C
from gaussian_systems.initial_state import GaussianCVState
from gaussian_systems.systems import GaussianCVSystem

TODO = "not implemented yet"

# Pattern: one parametrized test per exception type, each case a (callable, id).
# Example case:  (lambda: C.index_list(2, (0,)), "mode index 0")


@pytest.mark.parametrize(
    "call",
    [
        # (lambda: C.index_list(2, (0,))),                 # 1-based: index 0 is invalid
        # (lambda: C.index_list(2, (3,))),                 # index > n
        # (lambda: GaussianCVState.thermal(1, np.array([-0.1]))),   # negative nbar
        # (lambda: GaussianCVSystem.free_evolution(1).multi_annihilation_dissipator((1,), -1.0)),
        # (lambda: C.rotation_matrix(np.inf)),
        # add more ...
    ],
)
def test_invalid_values_raise_valueerror(call):
    """Each call raises ValueError."""
    pytest.skip(TODO)


@pytest.mark.parametrize(
    "call",
    [
        # (lambda: C.index_list(2, [1])),                  # list instead of tuple
        # (lambda: GaussianCVSystem.free_evolution(1).position_coupling((1, "a"), 1.0)),
        # (lambda: GaussianCVSystem.free_evolution(2).evolve_state(GaussianCVState.vacuum(2), [0.0, 1.0])),  # list t_eval
        # add more ...
    ],
)
def test_invalid_types_raise_typeerror(call):
    """Each call raises TypeError."""
    pytest.skip(TODO)


def test_unphysical_covariance_rejected_by_metrics():
    """compute_logarithmic_negativity / state_purity on 0.3 * I raise ValueError."""
    pytest.skip(TODO)


def test_unknown_decay_type_rejected():
    """A decay element ('z', 1, 0.1) passed to the Lindblad compiler raises ValueError."""
    pytest.skip(TODO)
