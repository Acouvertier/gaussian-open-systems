"""State construction, Gaussian unitaries, and the in-place mutation model."""
import numpy as np
import pytest

from gaussian_systems import initial_state as I
from gaussian_systems.initial_state import GaussianCVState
from gaussian_systems.conventions import symplectic_matrix, is_physical_covariance_matrix
from conftest import ATOL, as_tuple

TODO = "not implemented yet"


# --- Constructors -------------------------------------------------------------
def test_vacuum_has_zero_mean_and_half_identity_covariance(n_modes):
    """mean == 0 (length 2n), V == I_{2n} / 2."""
    pytest.skip(TODO)


def test_thermal_covariance_is_nbar_plus_half_on_both_quadratures():
    """thermal(2, [0.3, 1.2]) -> V == diag(0.8, 1.7, 0.8, 1.7)."""
    pytest.skip(TODO)


def test_thermal_with_too_few_nbars_warns_and_pads_with_zero():
    """thermal(3, [0.5]) emits a UserWarning (pytest.warns); modes 2, 3 are vacuum."""
    pytest.skip(TODO)


# --- Symplectic matrices ------------------------------------------------------
@pytest.mark.parametrize(
    "builder, n",
    [
        (lambda: I.single_mode_squeeze_matrix(0.7, 1.1), 1),
        (lambda: I.two_mode_mixing_matrix(0.7, 1.1), 2),
        (lambda: I.two_mode_squeezing_matrix(0.7, 1.1), 2),
    ],
    ids=["1-mode squeeze", "beamsplitter", "2-mode squeeze"],
)
def test_gaussian_unitaries_are_symplectic(builder, n):
    """S @ Omega @ S.T == Omega to ATOL."""
    pytest.skip(TODO)


# --- Action on states ---------------------------------------------------------
def test_displacement_shifts_mean_by_sqrt2_re_and_im_and_leaves_covariance():
    """alpha = 0.7 + 0.3j on mode 1 of vacuum(1): mean == sqrt(2) * (0.7, 0.3), V unchanged."""
    pytest.skip(TODO)


@pytest.mark.parametrize("angle, squeezed_index", [(0.0, 0), (np.pi, 1)], ids=["x", "p"])
def test_single_mode_squeeze_of_vacuum(angle, squeezed_index):
    """
    Squeezing vacuum with magnitude r: one quadrature variance e^{-2r}/2, the other e^{2r}/2.
    angle 0 squeezes x (index 0); angle pi squeezes p (index 1). Off-diagonals vanish.
    """
    pytest.skip(TODO)


def test_two_mode_squeezed_vacuum_covariance_structure(tmsv):
    """
    With phase 0, in (x1, x2, p1, p2) ordering:
        x-block = 1/2 [[cosh 2r,  sinh 2r], [ sinh 2r, cosh 2r]]
        p-block = 1/2 [[cosh 2r, -sinh 2r], [-sinh 2r, cosh 2r]]
        x-p cross block = 0
    """
    pytest.skip(TODO)


def test_beamsplitter_conserves_total_mean_photon_number():
    """For a displaced 2-mode state, ||mean||^2 and trace(V) are unchanged by two_mode_mix."""
    pytest.skip(TODO)


def test_unitaries_preserve_physicality_and_purity(rng):
    """Apply a random sequence of unitaries to vacuum(3): V stays physical and det(2V) stays 1."""
    pytest.skip(TODO)


def test_two_mode_operations_reject_identical_modes():
    """two_mode_squeeze(..., (1, 1)) and two_mode_mix(..., (2, 2)) raise ValueError."""
    pytest.skip(TODO)


# --- Mutation model -----------------------------------------------------------
def test_transformations_mutate_in_place_and_return_self():
    """s.single_mode_squeeze(...) is s; s.covariance_matrix changed."""
    pytest.skip(TODO)


def test_properties_return_copies():
    """Writing to s.covariance_matrix (the returned array) does not change the state."""
    pytest.skip(TODO)


def test_copy_state_is_independent():
    """Mutating the copy leaves the original untouched."""
    pytest.skip(TODO)


def test_single_mode_thermal_reset_replaces_mode_and_kills_correlations(tmsv):
    """
    Reset mode 2 of the TMSV to nbar = 0.4: mode-2 block == 0.9 * I, and every
    covariance entry coupling mode 1 to mode 2 is 0. Mode 1's block is unchanged.
    """
    pytest.skip(TODO)


def test_state_to_vector_length(n_modes):
    """len(state.state_to_vector()) == 2n + 4n^2."""
    pytest.skip(TODO)
