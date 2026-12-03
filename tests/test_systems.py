"""System construction: Hamiltonian terms, Lindblad Gram matrices, drift and diffusion."""
import numpy as np
import pytest

from gaussian_systems.systems import GaussianCVSystem
from conftest import ATOL

TODO = "not implemented yet"

# Hamiltonian convention: H_op = (1/2) R^T H R, so H = diag(w, w) gives w (x^2 + p^2)/2.


def test_free_evolution_hamiltonian_is_diag_of_frequencies():
    """free_evolution(2, [1.0, 1.3]) -> H == diag(1.0, 1.3, 1.0, 1.3); Lindblad == 0."""
    pytest.skip(TODO)


def test_free_evolution_pads_missing_frequencies_with_zero_and_warns():
    """free_evolution(3, [1.0]) warns (UserWarning) and gives zeros for modes 2, 3."""
    pytest.skip(TODO)


def test_beamsplitter_coupling_matrix_entries():
    """
    beamsplitter_coupling((1, 2), g) on 2 modes: H[x1, x2] = H[x2, x1] = g and
    H[p1, p2] = H[p2, p1] = g, nothing else nonzero. (x1, x2, p1, p2) = indices (0, 1, 2, 3).
    """
    pytest.skip(TODO)


def test_squeezer_coupling_has_opposite_sign_in_p_block():
    """squeezer_coupling((1, 2), g): H[x1, x2] = +g, H[p1, p2] = -g."""
    pytest.skip(TODO)


def test_position_difference_coupling_equals_g_x1_minus_x2_squared():
    """
    H_op = g (x1 - x2)^2  =>  x-block of H == 2g [[1, -1], [-1, 1]], p-block == 0.
    """
    pytest.skip(TODO)


def test_hamiltonian_stays_symmetric_after_many_terms():
    """Chain several couplings (including position_i_momentum_j); H == H.T."""
    pytest.skip(TODO)


def test_lindblad_matrix_is_hermitian_psd():
    """After any mix of dissipators: M == M^dagger and eigvalsh(M) >= -ATOL."""
    pytest.skip(TODO)


@pytest.mark.parametrize("gamma", [0.1, 1.0])
def test_amplitude_damping_drift_and_diffusion(gamma):
    """
    One mode, multi_annihilation_dissipator((1,), gamma), no Hamiltonian:
        A == -gamma/2 * I,   D == gamma/2 * I.
    """
    pytest.skip(TODO)


def test_thermal_dissipator_diffusion():
    """multi_thermal_dissipator((1,), gamma, N): A == -gamma/2 * I, D == gamma (2N + 1)/2 * I."""
    pytest.skip(TODO)


def test_position_dissipator_only_diffuses_momentum():
    """multi_position_dissipator((1,), gamma): A == 0 (no Hamiltonian), D == diag(0, gamma)."""
    pytest.skip(TODO)


def test_free_drift_generates_rotation():
    """free_evolution(1, [w]): A == [[0, w], [-w, 0]]  (dx/dt = w p, dp/dt = -w x)."""
    pytest.skip(TODO)


def test_gaussian_channel_shapes(n_modes):
    """gaussian_channel() returns A of shape (2n, 2n) and the augmented generator (4n^2+1, 4n^2+1)."""
    pytest.skip(TODO)


def test_copy_system_is_independent():
    """Adding a coupling to the copy leaves the original's matrices unchanged."""
    pytest.skip(TODO)


def test_builders_accept_integer_and_real_input_matrices():
    """GaussianCVSystem(int H, real-valued M) then add a coupling and a dissipator: no error."""
    pytest.skip(TODO)
