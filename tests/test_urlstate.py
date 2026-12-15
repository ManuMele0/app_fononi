"""Fase 7: stato condiviso, link e navigazione."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs"))

from app.urlstate import DEFAULT, decode, encode, nearest_point, step_branch  # noqa: E402

MATS = {"Si", "Ar", "di", "honey"}


def test_roundtrip():
    st = dict(m="honey", q=0.4321, b="TA1", r=3.0, uses_r=True, ext=False)
    back = decode(encode(st), MATS)
    assert back["m"] == "honey" and back["b"] == "TA1" and back["r"] == 3.0
    assert abs(back["q"] - 0.432) < 1e-9


def test_invalid_values_fall_back():
    st = decode("#m=NaCl&q=7&b=<script>&r=abc", MATS)
    assert st["m"] == DEFAULT["m"]                 # materiale sconosciuto (o ionico!) ignorato
    assert st["q"] == 1.0                          # q limitato a [0, 1]
    assert st["b"] == ""                           # nome di ramo non valido scartato
    assert st["r"] == DEFAULT["r"]


def test_empty_fragment():
    assert decode("", MATS)["m"] == DEFAULT["m"]


def test_extended_flag():
    assert decode(encode(dict(m="di", q=0.9, b="ottico", ext=True)), MATS)["ext"] is True


def test_nearest_point():
    pts = [(0, 0), (10, 0), (20, 0)]
    assert nearest_point(pts, 11, 2, 5) == 1
    assert nearest_point(pts, 50, 50, 5) is None


def test_step_branch_by_frequency():
    om = [2.0, 0.5, 1.0, np.nan]
    assert step_branch(om, 1, +1) == 2
    assert step_branch(om, 2, +1) == 0
    assert step_branch(om, 0, +1) == 0              # gia' il piu' alto
    assert step_branch(om, 1, -1) == 1              # gia' il piu' basso
    assert step_branch(om, 3, +1) == 1              # ramo assente: si riparte dal piu' basso
