"""Moto degli atomi nello spazio reale per un singolo modo normale (q, ramo).

Fisica (soluzione a onda piana delle equazioni del moto):
    u_{l,alpha}(t) = A * Re[ e_alpha(q) / sqrt(M_alpha) * exp(i (q . r_{l,alpha} - omega t)) ]
dove r_{l,alpha} = R_l + tau_alpha e' la posizione di equilibrio dell'atomo alpha nella cella l.
La fase usa la posizione dell'atomo (non solo della cella) perche' la nostra D(q) e' scritta con
la stessa convenzione: cosi' e(q) e' esattamente l'ampiezza relativa degli atomi della base.

L'ampiezza A e' arbitraria (un modo normale e' definito a meno di un fattore): nella vista viene
scelta "esagerata", cioe' una frazione visibile della distanza tra primi vicini.
"""
from itertools import product

import numpy as np


def lattice_block(crystal, box):
    """Atomi del cristallo dentro una scatola cartesiana [0, L_1) x ... (box = lati L_k).

    Ritorna (pos (N, d), alpha (N,)): posizioni di equilibrio e indice dell'atomo della base.
    Si enumerano i vettori R = n . a abbastanza grandi da coprire la scatola e si tengono gli
    atomi che ci cadono dentro: la scatola e' allineata agli assi anche per reticoli obliqui.
    """
    lat, tau = crystal.lattice, crystal.positions
    d = crystal.dim
    box = np.asarray(box, float)
    corners = np.array(list(product(*[(0.0, L) for L in box])))
    frac = corners @ np.linalg.inv(lat)                       # angoli della scatola in coordinate reticolari
    lo = np.floor(frac.min(axis=0)) - 1
    hi = np.ceil(frac.max(axis=0)) + 1
    grids = np.meshgrid(*[np.arange(lo[k], hi[k] + 1) for k in range(d)], indexing="ij")
    R = np.stack([g.ravel() for g in grids], axis=1) @ lat
    pos = (R[:, None, :] + tau[None, :, :]).reshape(-1, d)
    alpha = np.tile(np.arange(len(tau)), len(R))
    eps = 1e-9 * box.max()
    inside = np.all((pos >= -eps) & (pos < box - eps), axis=1)
    return pos[inside], alpha[inside]


def box_for(crystal, n_target, aspect=None, unit=None):
    """Lati della scatola per avere circa n_target atomi. aspect (2D): larghezza/altezza.
    unit: lati della cella convenzionale (es. il cubo di lato a): la scatola ne diventa un multiplo
    intero, cosi' si vedono celle complete e la base non e' tagliata in modo sbilanciato."""
    d = crystal.dim
    vol_per_atom = abs(np.linalg.det(crystal.lattice)) / crystal.n_atoms
    total = n_target * vol_per_atom
    if d == 1:
        return _snap(np.array([total]), unit)
    if d == 2:
        ar = aspect or 1.0
        h = np.sqrt(total / ar)
        return _snap(np.array([ar * h, h]), unit)
    s = total ** (1 / 3)
    return _snap(np.array([s, s, s]), unit)


def _snap(box, unit):
    if unit is None:
        return box
    unit = np.asarray(unit, float)
    return np.maximum(1, np.round(box / unit)) * unit


def mode_amplitudes(crystal, pos, alpha, q, vec):
    """Ampiezze complesse U_j (N, d) di ogni atomo: e_alpha / sqrt(M_alpha) * exp(i q . r_j)."""
    e = np.asarray(vec).reshape(crystal.n_atoms, crystal.dim) / np.sqrt(crystal.masses)[:, None]
    return e[alpha] * np.exp(1j * (pos @ np.asarray(q, float)))[:, None]


def normalise(U, length):
    """Scala U in modo che lo spostamento massimo sia `length` (ampiezza "esagerata" ma controllata)."""
    m = np.abs(U).max()
    return U * (length / m) if m > 0 else U


def displaced(pos, U, phase):
    """Posizioni all'istante con fase omega*t = phase."""
    return pos + np.real(U * np.exp(-1j * phase))


def nearest_bonds(pos, tol=0.02):
    """Coppie (i, j) di primi vicini: distanza minima entro una tolleranza relativa."""
    diff = pos[:, None, :] - pos[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dist, np.inf)
    dmin = dist.min()
    i, j = np.where(np.triu(dist <= dmin * (1 + tol)))
    return np.stack([i, j], axis=1), float(dmin)
