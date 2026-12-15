"""Il risolutore generale det(D(q) - w^2 I) = 0 deve riprodurre le formule analitiche."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs"))

from physics import chain1d  # noqa: E402
from physics.dynamics import (  # noqa: E402
    diatomic_chain, dynamical_matrix, displacements, fcc_nn, monatomic_chain, solve,
)

PI = np.pi
K_GRID = np.linspace(-PI, PI, 201)[1:-1]


# --------------------------------------------------------------------- 1D
@pytest.mark.parametrize("gamma,M,a", [(1, 1, 1), (2.5, 3.0, 0.7)])
def test_monatomic_matches_analytic(gamma, M, a):
    k = K_GRID / a
    om, _ = solve(monatomic_chain(gamma, M, a), k[:, None])
    assert np.allclose(om[:, 0], chain1d.omega_mono(k, gamma, M, a), atol=1e-12)


@pytest.mark.parametrize("K,M,m", [(1.0, 2.0, 1.0), (1.7, 5.0, 1.3), (1.0, 1.0, 1.0)])
def test_diatomic_matches_analytic(K, M, m):
    # confronto su omega^2 (cio' che det(D - w^2 I) = 0 calcola): vicino a Gamma l'autovalore
    # ha errore assoluto ~1e-16 e la radice lo amplifica a ~1e-8 su omega
    om, _ = solve(diatomic_chain(K, M, m), K_GRID[:, None])
    ac, op = chain1d.omega_diatomic(K_GRID, K, M, m)
    assert np.allclose(om[:, 0] ** 2, ac ** 2, atol=1e-12)
    assert np.allclose(om[:, 1] ** 2, op ** 2, atol=1e-12)


def test_diatomic_eigenvectors_give_analytic_alpha():
    K, M, m = 1.0, 3.0, 1.0
    cr = diatomic_chain(K, M, m)
    k = np.array([0.3, 1.1, 2.0])
    om, vecs = solve(cr, k[:, None])
    for s in range(2):
        u = np.array([displacements(cr, vecs[i, :, s])[:, 0] for i in range(len(k))])
        ratio = u[:, 1] / u[:, 0]                      # u_m / u_M, fase globale cancellata
        ref = chain1d.amplitudes_diatomic(k, om[:, s], K, M, m)
        assert np.allclose(ratio.imag, 0, atol=1e-12)
        assert np.allclose(ratio.real, ref[:, 1] / ref[:, 0], atol=1e-10)


def test_optic_gamma_center_of_mass_at_rest():
    cr = diatomic_chain(1.0, 3.0, 1.0)
    _, vecs = solve(cr, [[0.0]])
    u = displacements(cr, vecs[0, :, 1])[:, 0]
    assert abs(cr.masses @ u) < 1e-12


# --------------------------------------------------------- proprieta' generali
@pytest.mark.parametrize("make", [monatomic_chain, diatomic_chain, fcc_nn])
def test_hermitian_and_branch_count(make):
    cr = make()
    q = np.random.default_rng(0).normal(size=(20, cr.dim))
    Dm = dynamical_matrix(cr, q)
    assert Dm.shape == (20, cr.n_branches, cr.n_branches)
    assert np.allclose(Dm, np.conj(np.swapaxes(Dm, -1, -2)), atol=1e-12)


@pytest.mark.parametrize("make", [monatomic_chain, diatomic_chain, fcc_nn])
def test_acoustic_sum_rule(make):
    # in Gamma esattamente d frequenze nulle (rami acustici), le altre positive
    cr = make()
    om, _ = solve(cr, np.zeros((1, cr.dim)))
    assert np.allclose(om[0, :cr.dim], 0, atol=1e-7)
    assert np.all(om[0, cr.dim:] > 1e-6)


@pytest.mark.parametrize("make", [monatomic_chain, diatomic_chain, fcc_nn])
def test_periodic_in_reciprocal_lattice(make):
    cr = make()
    rng = np.random.default_rng(1)
    q = rng.normal(size=(10, cr.dim))
    G = rng.integers(-2, 3, size=cr.dim) @ cr.reciprocal()
    assert np.allclose(solve(cr, q)[0], solve(cr, q + G)[0], atol=1e-10)


def test_time_reversal_symmetry():
    cr = fcc_nn()
    q = np.random.default_rng(2).normal(size=(10, 3))
    assert np.allclose(solve(cr, q)[0], solve(cr, -q)[0], atol=1e-10)


# ------------------------------------------------------- fcc: valori analitici
def test_fcc_nearest_neighbour_X_point():
    # q = X = (2pi/a)(1,0,0): w_L^2 = 8k/M, i due TA degeneri con w_T^2 = 4k/M
    k, M, a = 1.3, 2.0, 1.0
    om, _ = solve(fcc_nn(k, M, a), [[2 * PI / a, 0, 0]])
    assert np.allclose(np.sort(om[0] ** 2), [4 * k / M, 4 * k / M, 8 * k / M])


def test_fcc_transverse_degenerate_along_gamma_X():
    # lungo Gamma-X i due rami trasversali coincidono
    xs = np.linspace(0.05, 1, 10)[:, None] * np.array([2 * PI, 0, 0])
    om, _ = solve(fcc_nn(), xs)
    assert np.allclose(om[:, 0], om[:, 1], atol=1e-10)
    assert np.all(om[:, 2] > om[:, 1])


def test_fcc_long_wavelength_sound_velocities():
    # fcc NN centrale, lungo [100] (sviluppo di 1 - cos(q.R) sugli 8/4 vicini con R_x != 0):
    # v_L = a sqrt(k/(2M)),  v_T = (a/2) sqrt(k/M)
    k, M, a = 1.0, 1.0, 1.0
    qq = 1e-4
    om, _ = solve(fcc_nn(k, M, a), [[qq, 0, 0]])
    assert np.allclose(om[0] / qq, [0.5 * a * np.sqrt(k / M)] * 2 + [a * np.sqrt(k / (2 * M))], rtol=1e-6)
