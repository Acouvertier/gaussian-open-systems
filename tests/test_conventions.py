"""Phase-space conventions: index maps, symplectic form, packing, subsystems, physicality."""
import numpy as np
import pytest

from gaussian_systems import conventions as C
from conftest import ATOL

TODO = "not implemented yet"


# --- EXAMPLE: a finished test to copy the pattern from ------------------------
@pytest.mark.parametrize(
    "n, indices, expected",
    [
        (1, (1,), [0, 1]),
        (3, (2, 3), [1, 2, 4, 5]),
        (3, (3, 1), [2, 0, 5, 3]),   # input order is preserved, not sorted
    ],
)
def test_index_list_maps_modes_to_x_then_p_positions(n, indices, expected):
    np.testing.assert_array_equal(C.index_list(n, indices), expected)
# -----------------------------------------------------------------------------


def test_symplectic_matrix_is_antisymmetric_and_squares_to_minus_identity(n_modes):
    """Omega.T == -Omega and Omega @ Omega == -I for every n."""
    pytest.skip(TODO)


def test_rotation_matrix_is_orthogonal_with_unit_determinant():
    """R(theta) R(theta).T == I and det R == 1 for a few theta values (parametrize)."""
    pytest.skip(TODO)


def test_symmetrize_matrix_returns_hermitian_part():
    """For a random complex A: result == (A + A^dagger)/2, and applying it twice changes nothing."""
    pytest.skip(TODO)


def test_compress_then_extract_round_trips(random_state):
    """extract_mean_covariance(compress_mean_covariance(m, V)) returns m and V to ATOL."""
    pytest.skip(TODO)


def test_extract_rejects_lengths_not_of_form_2n_plus_4n2():
    """A vector of length 7 (not 2n + 4n^2 for any n) raises ValueError."""
    pytest.skip(TODO)


def test_covariance_subsystem_of_product_state_is_the_local_block():
    """
    Build a 3-mode product state (different thermal occupation per mode).
    covariance_subsystem(V, (2,)) must equal diag(nbar_2 + 1/2, nbar_2 + 1/2).
    """
    pytest.skip(TODO)


def test_subsystem_ordering_follows_requested_indices():
    """covariance_subsystem(V, (2, 1)) is covariance_subsystem(V, (1, 2)) with modes swapped."""
    pytest.skip(TODO)


@pytest.mark.parametrize(
    "scale, expected",
    [(0.5, True), (1.0, True), (0.3, False)],
    ids=["vacuum", "thermal", "violates-uncertainty"],
)
def test_is_physical_covariance_matrix(scale, expected):
    """scale * I (2x2): physical iff scale >= 1/2. Also check it returns a plain bool."""
    pytest.skip(TODO)


def test_require_physical_covariance_raises_for_unphysical_matrix():
    """0.3 * I raises ValueError; 0.5 * I returns None."""
    pytest.skip(TODO)
