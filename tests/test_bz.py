"""Fase 4: prima zona di Brillouin come cella di Wigner-Seitz del reticolo reciproco."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs"))

from physics import bz, dynamics  # noqa: E402
from physics.paths import (BCC_POINTS, FCC_POINTS, HEX_POINTS, SQUARE_POINTS,  # noqa: E402
                           build_path, chain_path)

BCC = 0.5 * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], dtype=float)
SC = np.eye(3)


def recip(lat):
    return 2 * np.pi * np.linalg.inv(lat).T


def test_reciprocal_definition():
    # a_i . b_j = 2 pi delta_ij
    for lat in (dynamics.FCC_PRIMITIVE, BCC, dynamics.HEX_PRIMITIVE, np.eye(2)):
        assert np.allclose(lat @ recip(lat).T, 2 * np.pi * np.eye(len(lat)))


def test_1d_segment():
    assert np.allclose(bz.wigner_seitz_1d(recip(np.eye(1))), [-np.pi, np.pi])


@pytest.mark.parametrize("lat,n_vert", [(np.eye(2), 4), (dynamics.HEX_PRIMITIVE, 6)])
def test_2d_polygon(lat, n_vert):
    b = recip(lat)
    poly = bz.wigner_seitz_2d(b)
    assert len(poly) == n_vert
    # area BZ = (2 pi)^2 / area della cella reale
    assert np.isclose(bz.polygon_area(poly), (2 * np.pi) ** 2 / abs(np.linalg.det(lat)))
    # tutti i vertici alla stessa distanza da Gamma (poligono regolare)
    r = np.linalg.norm(poly, axis=1)
    assert np.allclose(r, r[0])


@pytest.mark.parametrize("lat,nv,nf,shape", [
    (dynamics.FCC_PRIMITIVE, 24, 14, {6: 8, 4: 6}),   # ottaedro troncato
    (BCC, 14, 12, {4: 12}),                             # dodecaedro rombico
    (SC, 8, 6, {4: 6}),                                 # cubo
])
def test_3d_polyhedron(lat, nv, nf, shape):
    b = recip(lat)
    poly = bz.wigner_seitz_3d(b)
    assert len(poly["vertices"]) == nv and len(poly["faces"]) == nf
    sizes = [len(f) for f in poly["faces"]]
    assert {k: sizes.count(k) for k in set(sizes)} == shape
    # Eulero: V - E + F = 2
    assert nv - len(poly["edges"]) + nf == 2
    assert np.isclose(bz.polyhedron_volume(poly), (2 * np.pi) ** 3 / abs(np.linalg.det(lat)))


@pytest.mark.parametrize("lat,points", [
    (dynamics.FCC_PRIMITIVE, FCC_POINTS), (BCC, BCC_POINTS),
    (np.eye(2), SQUARE_POINTS), (dynamics.HEX_PRIMITIVE, HEX_POINTS),
])
def test_high_symmetry_points_on_boundary(lat, points):
    b = recip(lat)
    for name, p in points.items():
        q = 2 * np.pi * np.array(p, dtype=float)
        assert bz.inside_bz(q, b), name
        assert bz.on_bz_boundary(q, b) == (name != "Γ"), name


def test_fcc_x_and_l_are_face_centres():
    # X centro di una faccia quadrata, L centro di una faccia esagonale
    poly = bz.wigner_seitz_3d(recip(dynamics.FCC_PRIMITIVE))
    centres = {len(f): [] for f in poly["faces"]}
    for f in poly["faces"]:
        centres[len(f)].append(poly["vertices"][f].mean(axis=0) / (2 * np.pi))
    assert any(np.allclose(c, FCC_POINTS["X"]) for c in centres[4])
    assert any(np.allclose(c, FCC_POINTS["L"]) for c in centres[6])
    assert any(np.allclose(v / (2 * np.pi), FCC_POINTS["W"]) for v in poly["vertices"])


def test_fold_to_bz():
    b = recip(dynamics.FCC_PRIMITIVE)
    rng = np.random.default_rng(1)
    for q in rng.normal(scale=15, size=(50, 3)):
        f = bz.fold_to_bz(q, b)
        assert bz.inside_bz(f, b)
        n = np.linalg.solve(b.T, q - f)          # q - f deve essere un G
        assert np.allclose(n, np.round(n), atol=1e-9)


def test_folded_q_has_same_frequencies():
    # q e q - G sono lo stesso modo: stessa frequenza (periodicita' in k)
    cr = dynamics.diamond_springs()
    q = np.array([[7.1, -3.3, 2.2]])
    f = bz.fold_to_bz(q[0], cr.reciprocal())[None, :]
    assert np.allclose(dynamics.solve(cr, q)[0], dynamics.solve(cr, f)[0])


def test_2d_models_are_stable():
    for cr, pts, path in [(dynamics.square_springs(), SQUARE_POINTS, ["Γ", "X", "M", "Γ"]),
                          (dynamics.honeycomb_springs(), HEX_POINTS, ["Γ", "M", "K", "Γ"])]:
        p = build_path(pts, path)
        om, _ = dynamics.solve(cr, p["q"])
        assert om.min() > -1e-6                     # nessuna frequenza immaginaria
        assert om.shape[1] == 2 * cr.n_atoms        # d * n rami


def test_chain_path_spans_bz():
    p = chain_path()
    assert np.isclose(p["q"][0, 0], -np.pi) and np.isclose(p["q"][-1, 0], np.pi)
