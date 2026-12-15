"""Verifiche delle formule 1D contro risultati noti."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs"))

from physics.chain1d import (  # noqa: E402
    amplitudes_diatomic, omega_diatomic, omega_mono, sound_velocity_diatomic,
    sound_velocity_mono, vg_diatomic, vg_mono,
)

PI = np.pi
K_GRID = np.linspace(-PI, PI, 401)[1:-1]  # a = 1, interno alla prima BZ


# ------------------------------------------------------------- monoatomica
@pytest.mark.parametrize("gamma,M,a", [(1, 1, 1), (3.0, 2.0, 0.5), (10.0, 27.0, 4.05)])
def test_mono_periodic_in_reciprocal_vector(gamma, M, a):
    k = K_GRID / a
    assert np.allclose(omega_mono(k, gamma, M, a), omega_mono(k + 2 * PI / a, gamma, M, a))


def test_mono_zone_edge_maximum_is_twice_single_oscillator():
    # per k = pi/a omega = 2 sqrt(gamma/M)
    assert np.isclose(omega_mono(PI, 4.0, 1.0), 2 * np.sqrt(4.0))


def test_mono_long_wavelength_is_linear_with_sound_velocity():
    k = 1e-4
    assert np.isclose(omega_mono(k, 2.0, 3.0, 1.5) / k, sound_velocity_mono(2.0, 3.0, 1.5), rtol=1e-8)


def test_mono_group_velocity_analytic_matches_numeric():
    h = 1e-6
    num = (omega_mono(K_GRID + h) - omega_mono(K_GRID - h)) / (2 * h)
    ok = np.abs(K_GRID) > 1e-3  # escluso k=0 dove |sin| ha la cuspide
    assert np.allclose(vg_mono(K_GRID)[ok], num[ok], atol=1e-7)


def test_mono_group_velocity_zero_at_zone_edge():
    # onda stazionaria: v_g = 0 per k = pi/a
    assert abs(vg_mono(PI)) < 1e-12


# --------------------------------------------------------------- biatomica
def test_diatomic_zone_center():
    K, M, m = 1.0, 3.0, 1.0
    ac, op = omega_diatomic(0.0, K, M, m)
    assert ac == 0.0
    assert np.isclose(op ** 2, 2 * K * (m + M) / (m * M))      # punto A


def test_diatomic_zone_edge_values_and_gap():
    K, M, m = 1.0, 3.0, 1.0
    ac, op = omega_diatomic(PI, K, M, m)
    assert np.isclose(ac ** 2, 2 * K / M)                        # punto C
    assert np.isclose(op ** 2, 2 * K / m)                        # punto B
    assert op - ac > 0                                           # gap


def test_diatomic_branches_ordered_and_periodic():
    ac, op = omega_diatomic(K_GRID, 1.0, 2.0, 1.0)
    assert np.all(op > ac)
    ac2, op2 = omega_diatomic(K_GRID + 2 * PI, 1.0, 2.0, 1.0)
    assert np.allclose(ac, ac2) and np.allclose(op, op2)


def test_diatomic_sound_velocity():
    K, M, m, a = 2.0, 5.0, 1.5, 1.2
    k = 1e-5
    ac, _ = omega_diatomic(k, K, M, m, a)
    assert np.isclose(ac / k, sound_velocity_diatomic(K, M, m, a), rtol=1e-6)


def test_diatomic_equal_masses_folds_to_monatomic():
    # M = m: catena monoatomica di passo a/2, ripiegata nella BZ della cella di periodo a
    K, M, a = 1.0, 1.0, 1.0
    ac, op = omega_diatomic(K_GRID, K, M, M, a)
    assert np.allclose(ac, omega_mono(K_GRID, K, M, a / 2))
    assert np.allclose(op, omega_mono(K_GRID + 2 * PI / a, K, M, a / 2))


def test_diatomic_group_velocity():
    K, M, m = 1.0, 2.0, 1.0
    vac, vop = vg_diatomic(np.array([1e-4, PI]), K, M, m)
    assert np.isclose(vac[0], sound_velocity_diatomic(K, M, m), rtol=1e-6)
    assert abs(vac[1]) < 1e-6 and abs(vop[1]) < 1e-6           # bordo: stazionarie
    assert abs(vg_diatomic(0.0, K, M, m)[1]) < 1e-6             # ottico in k=0: piatto


# --------------------------------------------------- ampiezze
def test_acoustic_k0_atoms_move_in_phase():
    K, M, m = 1.0, 3.0, 1.0
    k = 1e-6
    ac, _ = omega_diatomic(k, K, M, m)
    uM, um = amplitudes_diatomic(k, ac, K, M, m)
    assert np.isclose(um / uM, 1.0, atol=1e-6)                   # alpha ~ 1


def test_optic_k0_out_of_phase_center_of_mass_at_rest():
    K, M, m = 1.0, 3.0, 1.0
    _, op = omega_diatomic(0.0, K, M, m)
    uM, um = amplitudes_diatomic(0.0, op, K, M, m)
    assert np.isclose(um / uM, -M / m)                           # alpha = -M/m
    assert np.isclose(M * uM + m * um, 0.0)                      # R_cm = 0


def test_zone_edge_only_one_mass_moves():
    K, M, m = 1.0, 3.0, 1.0
    ac, op = omega_diatomic(PI, K, M, m)
    uM, um = amplitudes_diatomic(PI, ac, K, M, m)
    assert np.isclose(abs(uM), 1.0) and abs(um) < 1e-9           # C: oscilla M
    uM, um = amplitudes_diatomic(PI, op, K, M, m)
    assert abs(uM) < 1e-9 and np.isclose(abs(um), 1.0)           # B: oscilla m


def test_amplitudes_satisfy_equations_of_motion_everywhere():
    # (1) w^2 M u_M = 2K (u_M - u_m cos(ka/2)) ; (2) w^2 m u_m = 2K (u_m - u_M cos(ka/2))
    K, M, m = 1.3, 2.5, 1.0
    for w in omega_diatomic(K_GRID, K, M, m):
        u = amplitudes_diatomic(K_GRID, w, K, M, m)
        c = np.cos(K_GRID / 2)
        r1 = w ** 2 * M * u[:, 0] - 2 * K * (u[:, 0] - u[:, 1] * c)
        r2 = w ** 2 * m * u[:, 1] - 2 * K * (u[:, 1] - u[:, 0] * c)
        assert np.allclose(r1, 0, atol=1e-9) and np.allclose(r2, 0, atol=1e-9)
