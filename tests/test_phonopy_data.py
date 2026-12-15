"""Fase 5: i JSON convertiti da phonopy riproducono le frequenze di phonopy.

Il test usa phonopy e i dati grezzi in data/raw: se mancano (es. su un altro PC) viene saltato.
I controlli sul solo JSON (sempre eseguiti) verificano la fisica di base.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs"))
sys.path.insert(0, str(ROOT / "tools"))

from physics import bz  # noqa: E402
from physics.dynamics import crystal_from_json, solve  # noqa: E402

KEYS = ["Ar", "Si", "Cr", "Ti"]


def load(key):
    return json.loads((ROOT / "docs" / "data" / f"{key}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("key", KEYS)
def test_matches_phonopy(key):
    pytest.importorskip("phonopy")
    if not (ROOT / "data" / "raw" / key).exists():
        pytest.skip("dati grezzi assenti")
    import phonopy_to_json as conv
    ph = conv.MATERIALS[key]["load"]()
    ph.produce_force_constants()
    ph.symmetrize_force_constants()
    data = load(key)
    cr = crystal_from_json(data)
    rng = np.random.default_rng(0)
    q_frac = np.vstack([rng.uniform(-0.5, 0.5, size=(20, 3)), [[0.5, 0, 0], [0.5, 0.5, 0.5], [0.1, 0, 0]]])
    q_cart = 2 * np.pi * q_frac @ np.linalg.inv(cr.lattice).T     # q_frac: coordinate ridotte (senza 2pi)
    ours, _ = solve(cr, q_cart)
    ours *= data["freq_factor"]
    ph.run_qpoints(q_frac)
    ref = ph.qpoints.frequencies
    assert np.allclose(ours, ref, atol=1e-6), np.abs(ours - ref).max()


@pytest.mark.parametrize("key", KEYS)
def test_acoustic_zero_at_gamma(key):
    data = load(key)
    om, _ = solve(crystal_from_json(data), np.zeros((1, 3)))
    om = om[0] * data["freq_factor"]
    assert np.allclose(om[:3], 0, atol=1e-3)          # 3 acustici a 0 (regola di somma)
    if len(om) > 3:
        assert om[3:].min() > 1.0                     # ottici a frequenza finita (THz)


@pytest.mark.parametrize("key", KEYS)
def test_stable_and_points_on_boundary(key):
    data = load(key)
    cr = crystal_from_json(data)
    rec = cr.reciprocal()
    q = np.array([v for v in data["points"].values()])
    om, _ = solve(cr, q)
    assert om.min() * data["freq_factor"] > -0.05     # nessuna frequenza immaginaria apprezzabile
    for name, v in data["points"].items():
        assert bz.on_bz_boundary(np.array(v), rec) == (name != "Γ"), name


def test_known_values():
    # valori di riferimento (THz): Si ottico in Gamma ~15.5, Ar massimo ~2 THz
    si = load("Si")
    om, _ = solve(crystal_from_json(si), np.zeros((1, 3)))
    assert 14.5 < om[0, -1] * si["freq_factor"] < 16.5
    ar = load("Ar")
    om, _ = solve(crystal_from_json(ar), np.array([ar["points"]["X"]]))
    assert 1.0 < om[0, -1] * ar["freq_factor"] < 3.0
