"""Entanglement, purity, entropy and fidelity against closed-form results."""
import warnings

import numpy as np
import pytest

from gaussian_systems import metrics as M
from gaussian_systems.initial_state import GaussianCVState
from gaussian_systems.conventions import mean_subsystem, covariance_subsystem
from conftest import ATOL, ATOL_PURE, as_tuple, random_gaussian_state

TODO = "not implemented yet"


# --- Logarithmic negativity ---------------------------------------------------
def test_log_negativity_of_tmsv_is_2r(tmsv):
    """E_N(TMSV(r)) == 2r."""
    pytest.skip(TODO)


def test_log_negativity_is_zero_for_product_states():
    """Vacuum, thermal, and locally squeezed product states all give exactly 0."""
    pytest.skip(TODO)


def test_log_negativity_invariant_under_local_unitaries(tmsv):
    """Squeeze/rotate mode 1 and mode 2 separately: E_N unchanged."""
    pytest.skip(TODO)


def test_log_negativity_of_subsystem_pair():
    """In a 3-mode state with TMSV on (1, 3) and mode 2 thermal: E_N(1,3) == 2r, E_N(1,2) == 0."""
    pytest.skip(TODO)


# --- Purity and entropy -------------------------------------------------------
def test_purity_of_pure_states_is_one(rng):
    """Any sequence of unitaries on vacuum(n): purity == 1."""
    pytest.skip(TODO)


def test_purity_of_thermal_mode():
    """Single thermal mode: purity == 1/(2 nbar + 1)."""
    pytest.skip(TODO)


def test_reduced_purity_and_entropy_of_tmsv(tmsv):
    """Reduced state of one mode: purity == 1/cosh 2r, Renyi-2 entropy == ln cosh 2r."""
    pytest.skip(TODO)


def test_renyi_entropy_is_additive_on_product_states():
    """S2(product of thermal modes) == sum of single-mode S2."""
    pytest.skip(TODO)


# --- Fidelity: closed forms ---------------------------------------------------
def test_fidelity_of_state_with_itself_is_one(random_state):
    """F(s, s) == 1 for n = 1..4 (hits the 1-mode, 2-mode and general n-mode formulas)."""
    pytest.skip(TODO)


def test_fidelity_is_symmetric_and_bounded(rng, n_modes):
    """For two random states: F(a, b) == F(b, a) and 0 <= F <= 1."""
    pytest.skip(TODO)


def test_coherent_vs_vacuum_fidelity():
    """F(|alpha>, |0>) == exp(-|alpha|^2)."""
    pytest.skip(TODO)


@pytest.mark.parametrize("n1, n2", [(0.5, 1.2), (0.0, 0.3)])
def test_thermal_thermal_fidelity(n1, n2):
    """F = 1 / (sqrt((n1+1)(n2+1)) - sqrt(n1 n2))^2."""
    pytest.skip(TODO)


def test_squeezed_vacuum_vs_vacuum_fidelity():
    """F(S(r)|0>, |0>) == 1/cosh r. Pure states: use ATOL_PURE."""
    pytest.skip(TODO)


def test_tmsv_vs_vacuum_fidelity(tmsv):
    """F(TMSV(r), |00>) == 1/cosh^2 r, from both two_mode_ and n_mode_gaussian_fidelity."""
    pytest.skip(TODO)


# --- Fidelity: cross-checks ---------------------------------------------------
@pytest.mark.parametrize("n", [1, 2])
def test_general_n_mode_formula_matches_specialised_formulas(n, rng):
    """n_mode_gaussian_fidelity == one_/two_mode_gaussian_fidelity on random states."""
    pytest.skip(TODO)


def test_fidelity_factorises_over_product_states(rng):
    """
    3-mode states that are (2-mode) x (1-mode) products:
    F(a12 x a3, b12 x b3) == F(a12, b12) * F(a3, b3).
    """
    pytest.skip(TODO)


def test_fidelity_invariant_under_joint_unitary(rng):
    """Apply the same unitary sequence to both states: F unchanged."""
    pytest.skip(TODO)


def test_fidelity_returns_real_float_without_warnings():
    """
    Vacuum vs squeezed vacuum (pure, the det = 0 edge case): result is a real
    float (not complex dtype) and no RuntimeWarning is raised (warnings.catch_warnings
    + simplefilter('error'), or rely on the pytest filterwarnings=error setting).
    """
    pytest.skip(TODO)
