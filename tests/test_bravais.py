"""Reticoli di Bravais 3D aggiuntivi: geometria della zona, percorso e stabilita' delle molle."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs"))

from physics import bravais, bz, dynamics  # noqa: E402
from physics.paths import build_path  # noqa: E402

KEYS = list(bravais.SPECS)


@pytest.mark.parametrize("key", KEYS)
def test_high_symmetry_points_on_zone_boundary(key):
    """Convenzione di Setyawan-Curtarolo applicata bene: ogni punto (tranne Gamma) sta sul bordo della
    zona di Wigner-Seitz costruita indipendentemente dal reticolo reciproco."""
    lat, pts, path, _ = bravais.lattice_and_path(key)
    rec = bravais.make(key).reciprocal()
    for name, p in pts.items():
        if name != "Γ":
            assert bz.on_bz_boundary(2 * np.pi * p, rec, tol=1e-6), name
    assert set(path) <= set(pts)


@pytest.mark.parametrize("key", KEYS)
def test_zone_volume(key):
    lat = bravais.lattice_and_path(key)[0]
    rec = bravais.make(key).reciprocal()
    vol = bz.polyhedron_volume(bz.wigner_seitz_3d(rec))
    assert np.isclose(vol, (2 * np.pi) ** 3 / abs(np.linalg.det(lat)), rtol=1e-6)


@pytest.mark.parametrize("key", KEYS)
def test_springs_stable_and_acoustic(key):
    cr = bravais.make(key)
    om0, _ = dynamics.solve(cr, np.zeros((1, 3)))
    assert np.allclose(om0, 0, atol=1e-6)                       # 3 rami acustici, 0 in Gamma
    q = np.random.default_rng(1).normal(size=(200, 3)) * 3
    om, _ = dynamics.solve(cr, q)
    assert np.all(om > 1e-3)                                    # nessun modo instabile o nullo fuori da Gamma
    G = cr.reciprocal()
    om_g, _ = dynamics.solve(cr, q + G[0] - 2 * G[2])
    assert np.allclose(om, om_g, atol=1e-9)                     # periodicita' nel reticolo reciproco


def test_anisotropy_tetragonal():
    """Cubo allungato lungo z: suono piu' lento lungo z che lungo x."""
    cr = bravais.make("tet")
    eps = 1e-3
    vx = dynamics.solve(cr, np.array([[eps, 0, 0]]))[0].max() / eps
    vz = dynamics.solve(cr, np.array([[0, 0, eps]]))[0].max() / eps
    assert vz < vx


def test_rhombohedral_limits():
    """alpha = 90 gradi: il romboedro e' un cubo (stesso volume e stessi vettori)."""
    lat, *_ = bravais.SPECS["rhl"][2](90.0)
    G = np.asarray(lat) @ np.asarray(lat).T
    assert np.allclose(G, np.eye(3), atol=1e-12)
    lat60, *_ = bravais.SPECS["rhl"][2](60.0)
    from physics.dynamics import FCC_PRIMITIVE
    s = np.sqrt(2)                                              # fcc con lato cubico a sqrt(2): primi vicini a distanza 1
    assert np.allclose(np.sort(np.linalg.eigvalsh(np.asarray(lat60) @ np.asarray(lat60).T)),
                       np.sort(np.linalg.eigvalsh((s * FCC_PRIMITIVE) @ (s * FCC_PRIMITIVE).T)))


@pytest.mark.parametrize("key", KEYS)
def test_path_builds(key):
    _, pts, path, _ = bravais.lattice_and_path(key)
    P = build_path(pts, path)
    assert len(P["segments"]) == len(path) - 1
