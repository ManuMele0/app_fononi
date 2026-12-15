"""Modelli a molle 2D e 3D: stabilita', numero di rami, ripiegamento con M = m."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs"))

from physics import bz, dynamics as d  # noqa: E402
from physics.branches import connect_path  # noqa: E402
from physics.paths import (BCC_PATH, BCC_POINTS, FCC_PATH, FCC_POINTS, HCP_PATH, HEX_PATH,  # noqa: E402
                           HEX_POINTS, RECT_PATH, SC_PATH, SC_POINTS, SQUARE_PATH, SQUARE_POINTS,
                           build_path, hcp_points, rect_points)

MODELS = [
    ("quadrato", lambda r: d.square_springs(), SQUARE_POINTS, SQUARE_PATH, 2),
    ("triangolare", lambda r: d.triangular_springs(), HEX_POINTS, HEX_PATH, 2),
    ("rettangolare", lambda r: d.rectangular_springs(), rect_points(1.4), RECT_PATH, 2),
    ("scacchiera", lambda r: d.checkerboard_springs(M=r), SQUARE_POINTS, SQUARE_PATH, 4),
    ("nido d'ape", lambda r: d.honeycomb_springs(M=r, m=1.0), HEX_POINTS, HEX_PATH, 4),
    ("kagome", lambda r: d.kagome_springs(), HEX_POINTS, HEX_PATH, 6),
    ("cubico", lambda r: d.sc_springs(), SC_POINTS, SC_PATH, 3),
    ("bcc", lambda r: d.bcc_springs(), BCC_POINTS, BCC_PATH, 3),
    ("fcc", lambda r: d.fcc_nn(), FCC_POINTS, FCC_PATH, 3),
    ("CsCl", lambda r: d.cscl_springs(M=r), SC_POINTS, SC_PATH, 6),
    ("diamante", lambda r: d.diamond_springs(M=r, m=1.0), FCC_POINTS, FCC_PATH, 6),
    ("hcp", lambda r: d.hcp_springs(), hcp_points(np.sqrt(8 / 3)), HCP_PATH, 6),
]


@pytest.mark.parametrize("name,make,points,path,nb", MODELS, ids=[m[0] for m in MODELS])
@pytest.mark.parametrize("ratio", [1.0, 3.0])
def test_stable_everywhere(name, make, points, path, nb, ratio):
    cr = make(ratio)
    rng = np.random.default_rng(2)
    q = rng.uniform(-1, 1, size=(300, cr.dim)) @ cr.reciprocal()     # q casuali in tutta la zona
    om, _ = d.solve(cr, q)
    assert om.shape[1] == nb == cr.dim * cr.n_atoms
    assert om.min() > -1e-6                                           # nessuna frequenza immaginaria
    om0, _ = d.solve(cr, np.zeros((1, cr.dim)))
    assert np.allclose(om0[0, :cr.dim], 0, atol=1e-6)                 # d rami acustici a 0 in Gamma


@pytest.mark.parametrize("name,make,points,path,nb", MODELS, ids=[m[0] for m in MODELS])
def test_points_and_names(name, make, points, path, nb):
    cr = make(2.0)
    rec = cr.reciprocal()
    for k, v in points.items():
        assert bz.on_bz_boundary(2 * np.pi * np.array(v, float), rec) == (k != "Γ"), k
    p = build_path(points, path)
    om, vecs = d.solve(cr, p["q"])
    _, _, names = connect_path(cr, p, om, vecs)
    for nm in names:
        assert len(set(nm)) == nb                                     # nomi tutti diversi
        assert sum(n.endswith(("A", "A1", "A2")) or "A" in n[:2] for n in nm) >= cr.dim


def _union(*arrays):
    return np.sort(np.concatenate(arrays, axis=1), axis=1)


def test_checkerboard_equal_masses_folds_square():
    # M = m: scacchiera di lato a = reticolo quadrato di passo a/sqrt(2) ruotato, cella doppia.
    # Le frequenze in q sono quelle del reticolo piccolo in q e in q + G', con G' = (2pi/a)(1, 0).
    cb = d.checkerboard_springs(k1=1.0, k2=0.3, M=1.0, m=1.0)
    small = d.spring_crystal(np.array([[0.5, 0.5], [0.5, -0.5]]), [[0, 0]], [1.0],
                             [(1 / np.sqrt(2), 1.0, 0.0), (1.0, 0.3, 0.0)])
    q = np.random.default_rng(3).uniform(-3, 3, size=(40, 2))
    G = np.array([2 * np.pi, 0.0])
    om_cb, _ = d.solve(cb, q)
    assert np.allclose(om_cb, _union(d.solve(small, q)[0], d.solve(small, q + G)[0]), atol=1e-9)


def test_cscl_equal_masses_folds_bcc():
    # M = m: CsCl = bcc con cella cubica doppia; G' = (2pi/a)(1, 0, 0) non e' un vettore del bcc
    cs = d.cscl_springs(k1=1.0, k2=0.5, M=1.0, m=1.0)
    bcc = d.bcc_springs(k1=1.0, k2=0.5)
    q = np.random.default_rng(4).uniform(-3, 3, size=(40, 3))
    G = np.array([2 * np.pi, 0.0, 0.0])
    assert np.allclose(d.solve(cs, q)[0], _union(d.solve(bcc, q)[0], d.solve(bcc, q + G)[0]), atol=1e-9)


@pytest.mark.parametrize("make,points,path,nac", [
    (lambda r: d.honeycomb_springs(M=r, m=1.0), HEX_POINTS, HEX_PATH, 2),
    (lambda r: d.diamond_springs(M=r, m=1.0), FCC_POINTS, FCC_PATH, 3),
    (lambda r: d.checkerboard_springs(M=r, m=1.0), SQUARE_POINTS, SQUARE_PATH, 2),
    (lambda r: d.cscl_springs(M=r, m=1.0), SC_POINTS, SC_PATH, 3),
], ids=["nido d'ape", "diamante", "scacchiera", "CsCl"])
def test_mass_difference_opens_gap(make, points, path, nac):
    # come nella catena biatomica: con M = m nessun gap, con M = 3m un gap tra acustici e ottici
    p = build_path(points, path)
    q = np.vstack([p["q"], np.random.default_rng(5).uniform(-1, 1, (200, p["q"].shape[1])) @ make(1).reciprocal()])

    def gap(r):
        om, _ = d.solve(make(r), q)
        return om[:, nac:].min() - om[:, :nac].max()
    assert gap(1.0) < 1e-9
    assert gap(3.0) > 0.1


def test_honeycomb_degeneracy_at_K_lifted():
    K = 2 * np.pi * np.array([[1 / 3, 1 / np.sqrt(3)]])
    same = np.sort(d.solve(d.honeycomb_springs(M=1.0, m=1.0), K)[0][0])
    diff = np.sort(d.solve(d.honeycomb_springs(M=2.0, m=1.0), K)[0][0])
    assert np.min(np.diff(same)) < 1e-9          # M = m: due rami si toccano in K (come nel grafene)
    assert np.min(np.diff(diff)) > 1e-2          # M != m: la degenerazione si rompe


def test_kagome_has_nearly_flat_band():
    cr = d.kagome_springs()
    p = build_path(HEX_POINTS, HEX_PATH)
    om, _ = d.solve(cr, p["q"])
    widths = om.max(axis=0) - om.min(axis=0)
    assert widths.min() < 0.15 * om.max()                             # una banda quasi piatta


def test_rectangular_is_anisotropic():
    cr = d.rectangular_springs()
    h = 1e-3
    om_x, _ = d.solve(cr, np.array([[h, 0.0]]))
    om_y, _ = d.solve(cr, np.array([[0.0, h]]))
    assert not np.isclose(om_x[0, 1] / h, om_y[0, 1] / h, rtol=0.05)  # v_LA diversa lungo x e y
