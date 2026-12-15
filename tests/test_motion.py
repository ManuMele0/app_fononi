"""Fase 6: il moto animato e' davvero un modo normale (soddisfa le equazioni del moto)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs"))

from physics import dynamics as d, motion  # noqa: E402


def _forces(crystal, pos, alpha, U, q):
    """Forza sull'atomo j calcolata DIRETTAMENTE dalle molle: F_j = -sum Phi u(r_j + d).
    u in una posizione qualunque si ottiene dall'onda piana dell'atomo beta che ci sta."""
    e = None
    F = np.zeros_like(U)
    for p in range(len(crystal.alpha)):
        a, b, dv, phi = crystal.alpha[p], crystal.beta[p], crystal.dvec[p], crystal.phi[p]
        sel = alpha == a
        # u del vicino: U_beta(0) * exp(i q . (r_j + d)); U_beta(0) = e_beta / sqrt(M_beta) * exp(i q . tau_beta)
        Ub = U_base[b] * np.exp(1j * ((pos[sel] + dv - crystal.positions[b]) @ q))[:, None]
        F[sel] -= Ub @ phi.T
    return F


@pytest.mark.parametrize("make", [d.diatomic_chain, d.honeycomb_springs, d.kagome_springs,
                                  d.diamond_springs, d.hcp_springs])
def test_mode_obeys_newton(make):
    global U_base
    cr = make()
    rng = np.random.default_rng(7)
    q = rng.uniform(-1, 1, size=cr.dim) @ cr.reciprocal() * 0.4
    om, vecs = d.solve(cr, q[None, :])
    box = motion.box_for(cr, 60)
    pos, alpha = motion.lattice_block(cr, box)
    for b in range(cr.n_branches):
        vec = vecs[0][:, b]
        e = vec.reshape(cr.n_atoms, cr.dim) / np.sqrt(cr.masses)[:, None]
        U_base = e * np.exp(1j * (cr.positions @ q))[:, None]
        U = motion.mode_amplitudes(cr, pos, alpha, q, vec)
        F = _forces(cr, pos, alpha, U, q)
        # Newton: M u'' = F  con u'' = -omega^2 u
        assert np.allclose(F, -om[0, b] ** 2 * cr.masses[alpha][:, None] * U, atol=1e-9)


def test_block_counts_and_inside():
    cr = d.diamond_springs()
    box = motion.box_for(cr, 150, unit=[1, 1, 1])                 # cubi convenzionali interi (a = 1)
    assert np.allclose(box, np.round(box))
    pos, alpha = motion.lattice_block(cr, box)
    assert len(pos) == 8 * round(box[0]) ** 3                      # 8 atomi per cubo del diamante
    assert np.all(pos >= -1e-9) and np.all(pos < box)
    assert np.sum(alpha == 0) == np.sum(alpha == 1)


def test_acoustic_long_wavelength_moves_rigidly():
    cr = d.diamond_springs()
    q = np.array([1e-4, 0, 0])
    om, vecs = d.solve(cr, q[None, :])
    pos, alpha = motion.lattice_block(cr, motion.box_for(cr, 40))
    U = motion.mode_amplitudes(cr, pos, alpha, q, vecs[0][:, 0])
    assert np.allclose(U, U[0], atol=1e-3 * np.abs(U).max())          # tutti gli atomi insieme


def test_optic_gamma_centre_of_mass_at_rest():
    cr = d.diatomic_chain(K=1.0, M=3.0, m=1.0)
    om, vecs = d.solve(cr, np.zeros((1, 1)))
    pos, alpha = motion.lattice_block(cr, motion.box_for(cr, 20))
    U = motion.mode_amplitudes(cr, pos, alpha, np.zeros(1), vecs[0][:, 1])
    assert abs(np.sum(cr.masses[alpha][:, None] * U)) < 1e-9          # sum M u = 0


def test_q_and_q_plus_G_same_motion():
    cr = d.honeycomb_springs()
    q = np.array([0.7, 0.3])
    G = cr.reciprocal()[0]
    pos, alpha = motion.lattice_block(cr, motion.box_for(cr, 50))
    o1, v1 = d.solve(cr, q[None, :])
    o2, v2 = d.solve(cr, (q + G)[None, :])
    U1 = motion.mode_amplitudes(cr, pos, alpha, q, v1[0][:, 3])
    U2 = motion.mode_amplitudes(cr, pos, alpha, q + G, v2[0][:, 3])
    ph = np.vdot(U1.ravel(), U2.ravel()) / np.vdot(U1.ravel(), U1.ravel())   # fase globale arbitraria
    assert np.isclose(abs(ph), 1, atol=1e-9) and np.allclose(U2, ph * U1, atol=1e-9)


def test_normalise_and_bonds():
    cr = d.square_springs()
    pos, alpha = motion.lattice_block(cr, [4, 3])
    bonds, dmin = motion.nearest_bonds(pos)
    assert np.isclose(dmin, 1.0) and len(bonds) == 4 * 2 + 3 * 3       # 17 legami in una griglia 4x3
    U = motion.normalise(np.ones((len(pos), 2)) * (2 + 1j), 0.3)
    assert np.isclose(np.abs(U).max(), 0.3)
