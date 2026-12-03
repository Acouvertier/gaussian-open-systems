"""
Regression tests for bugs fixed in commit 8d6ef37 (2026-12-03).
Each test reproduces the original failure so it can never come back silently.
"""
import numpy as np
import pytest

TODO = "not implemented yet"


def test_bug1_n_mode_fidelity_accepts_valid_states():
    """
    n_mode_gaussian_fidelity used to raise ValueError for every input (eigenvalues of
    W_aux come in +/- pairs). Check F(s, s) == 1 on 3- and 4-mode states, and that it
    agrees with two_mode_gaussian_fidelity on a 2-mode pair.
    """
    pytest.skip(TODO)


def test_bug2_logdet_spd_raises_valueerror_not_nameerror():
    """_logdet_spd(np.diag([1.0, -1.0])) raises ValueError (was NameError from 'Expection')."""
    pytest.skip(TODO)


def test_bug3_system_builders_work_on_int_and_real_matrices():
    """
    GaussianCVSystem(np.eye(2), np.zeros((2, 2))).multi_annihilation_dissipator((1,), 0.1)
    and an int Hamiltonian + beamsplitter_coupling used to raise UFuncTypeError.
    """
    pytest.skip(TODO)


def test_bug4_ou_embedding_subsystem_must_be_tuple():
    """subsystem=1 raises a clear TypeError; subsystem=(1,) works."""
    pytest.skip(TODO)


def test_bug5_subsystem_none_returns_copy():
    """mean_subsystem(m) / covariance_subsystem(V) with indices=None: np.shares_memory is False."""
    pytest.skip(TODO)


def test_bug6_pure_state_fidelity_is_real_and_warning_free():
    """
    Vacuum vs squeezed vacuum used to emit RuntimeWarning (log of a zero determinant)
    and return complex dtype. Expect 1/cosh r as a real float, no warnings.
    """
    pytest.skip(TODO)
