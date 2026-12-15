"""Fase 3: i rami collegati seguono l'autovettore, non l'ordine in frequenza."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs"))

from physics.branches import connect, connect_path, longitudinal_fraction, name_branches  # noqa: E402
from physics.dynamics import diamond_springs, diatomic_chain, fcc_nn, solve  # noqa: E402
from physics.paths import FCC_PATH, FCC_POINTS, build_path, chain_path  # noqa: E402


def _sorted_solution(D):
    w2, v = np.linalg.eigh(D)
    return np.sqrt(np.abs(w2)), v


def test_synthetic_crossing_is_followed():
    # due modi indipendenti con frequenze che si incrociano a t = 0.5, ruotati da una
    # matrice unitaria fissa: l'ordinamento scambia i rami, il collegamento no
    t = np.linspace(0.1, 0.9, 81)
    U = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))[0]
    w_true = np.stack([1 + t, 2 - t, 3 + 0 * t], axis=1)
    D = np.einsum("ij,nj,kj->nik", U, w_true ** 2, U)
    om, v = _sorted_solution(D)
    oc, _, _ = connect(om, v)
    assert not np.allclose(om[:, 0], w_true[:, 0])           # ordinato: sbaglia dopo l'incrocio
    assert np.allclose(oc, w_true, atol=1e-10)               # collegato: segue i rami veri


def test_connected_is_permutation_of_sorted():
    cr = diamond_springs()
    p = build_path(FCC_POINTS, FCC_PATH)
    om, v = solve(cr, p["q"])
    oc, _, _ = connect_path(cr, p, om, v)
    assert np.allclose(np.sort(oc, axis=1), om)


@pytest.mark.parametrize("make", [fcc_nn, diamond_springs])
def test_connected_branches_are_smooth(make):
    # una connessione sbagliata crea uno spigolo: la derivata seconda discreta esplode
    cr = make()
    p = build_path(FCC_POINTS, FCC_PATH)
    om, v = solve(cr, p["q"])
    oc, _, _ = connect_path(cr, p, om, v)
    for i0, i1 in p["segments"]:
        seg_c, seg_s = oc[i0:i1 + 1], om[i0:i1 + 1]
        kink_c = np.abs(np.diff(seg_c, 2, axis=0)).max()
        kink_s = np.abs(np.diff(seg_s, 2, axis=0)).max()
        assert kink_c <= kink_s + 1e-12
        assert kink_c < 2e-3


def test_fcc_kgamma_has_real_crossing():
    # su K-Gamma dell'fcc i rami si incrociano: l'ordinamento ha spigoli, il collegamento no
    cr = fcc_nn()
    p = build_path(FCC_POINTS, FCC_PATH)
    om, v = solve(cr, p["q"])
    oc, _, names = connect_path(cr, p, om, v)
    s = FCC_PATH.index("K")
    i0, i1 = p["segments"][s]
    assert np.abs(np.diff(om[i0:i1 + 1], 2, axis=0)).max() > 10 * np.abs(np.diff(oc[i0:i1 + 1], 2, axis=0)).max()


def test_names_fcc_gamma_x():
    cr = fcc_nn()
    p = build_path(FCC_POINTS, FCC_PATH)
    om, v = solve(cr, p["q"])
    oc, vc, names = connect_path(cr, p, om, v)
    assert sorted(names[0]) == ["LA", "TA1", "TA2"]
    i0, i1 = p["segments"][0]
    la = names[0].index("LA")
    q = p["q"][i0 + 5]
    assert longitudinal_fraction(vc[i0 + 5][:, la], q, 1, 3) > 0.999   # LA: moto parallelo a q
    assert np.all(oc[i0 + 1:i1 + 1, la] >= oc[i0 + 1:i1 + 1].max(axis=1) - 1e-12)


def test_names_diamond_has_three_acoustic_three_optic():
    cr = diamond_springs()
    p = build_path(FCC_POINTS, FCC_PATH)
    om, v = solve(cr, p["q"])
    _, _, names = connect_path(cr, p, om, v)
    for nm in names:
        assert sorted(nm) == ["LA", "LO", "TA1", "TA2", "TO1", "TO2"]


def test_names_1d_chain():
    cr = diatomic_chain()
    p = chain_path()
    om, v = solve(cr, p["q"])
    _, _, names = connect_path(cr, p, om, v)
    assert names == [["acustico", "ottico"]]


def test_name_branches_acoustic_are_lowest():
    cr = diamond_springs()
    q = np.array([[0.05, 0.02, 0.01]])
    om, v = solve(cr, q)
    nm = name_branches(om[0], v[0], q[0], 2, 3)
    acoustic = [nm[i] for i in np.argsort(om[0])[:3]]
    assert sorted(acoustic) == ["LA", "TA1", "TA2"]
