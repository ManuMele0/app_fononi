"""Collegamento dei rami lungo un percorso e loro nomi (LA, TA, LO, TO).

Perche'
-------
`numpy.linalg.eigh` restituisce le frequenze ordinate in modo crescente. Dove due rami si
incrociano (es. LA e TA tra X e K nell'alluminio) l'ordinamento scambia i rami:
la linea "piu' bassa" passa da un ramo all'altro. Nel grafico il colore salterebbe da una
curva all'altra, e il colore deve seguire l'entita' (il ramo), non la sua posizione.

Come
----
Un ramo e' riconoscibile dal suo autovettore (la "forma" del moto), che cambia con continuita'
lungo il percorso. Al passo i -> i+1 assegno a ogni ramo la colonna con la massima
sovrapposizione |<e_ramo(i)|e_j(i+1)>|^2, scegliendo la permutazione che massimizza la somma.

Degenerazioni: dove due frequenze coincidono (TA1 = TA2 lungo Gamma-X) gli autovettori sono
arbitrari nel sottospazio degenere. Per non perdere l'identita' del ramo uso come riferimento
la proiezione del vecchio autovettore su quel sottospazio, finche' la degenerazione non si
risolve: all'uscita la sovrapposizione sceglie di nuovo il ramo giusto.
"""
from itertools import permutations

import numpy as np

DEGEN_TOL = 1e-6   # relativa alla frequenza massima


def _best_assignment(overlap):
    """Permutazione perm (ramo b -> colonna perm[b]) che massimizza sum overlap[b, perm[b]]."""
    nb = overlap.shape[0]
    if nb <= 7:
        perms = np.array(list(permutations(range(nb))))
        scores = overlap[np.arange(nb), perms].sum(axis=1)
        return perms[int(np.argmax(scores))]
    # molti rami: scelta golosa (greedy) sulle sovrapposizioni maggiori
    perm = -np.ones(nb, dtype=int)
    used = set()
    for flat in np.argsort(-overlap, axis=None):
        b, j = divmod(int(flat), nb)
        if perm[b] < 0 and j not in used:
            perm[b] = j
            used.add(j)
    return perm


def _clusters(w, tol):
    """Gruppi di indici con frequenze uguali entro tol (w ordinato)."""
    groups, cur = [], [0]
    for j in range(1, len(w)):
        if abs(w[j] - w[j - 1]) < tol:
            cur.append(j)
        else:
            groups.append(cur)
            cur = [j]
    groups.append(cur)
    return groups


def connect(omega, vecs):
    """Riordina (omega, vecs) di un percorso continuo in modo che la colonna b sia sempre
    lo stesso ramo. omega: (Nq, B) ordinati; vecs: (Nq, B, B) colonne = autovettori.
    Ritorna (omega_c, vecs_c, perms) con perms[i][b] = indice originale (ordinato) al punto i."""
    nq, nb = omega.shape
    tol = DEGEN_TOL * max(float(np.max(np.abs(omega))), 1e-12)
    om_c = np.empty_like(omega)
    v_c = np.empty_like(vecs)
    perms = np.empty((nq, nb), dtype=int)
    om_c[0], v_c[0], perms[0] = omega[0], vecs[0], np.arange(nb)
    ref = vecs[0].copy()
    start = 1
    if nq > 1 and any(len(g) > 1 for g in _clusters(omega[0], tol)):
        # primo punto degenere (es. Gamma: 3 acustici a omega = 0): i suoi autovettori sono
        # arbitrari, quindi parto dal punto successivo. Le frequenze degeneri sono uguali,
        # quindi l'ordine del primo punto non cambia il grafico.
        om_c[1], v_c[1], perms[1] = omega[1], vecs[1], np.arange(nb)
        ref = vecs[1].copy()
        start = 2
    for i in range(start, nq):
        V, w = vecs[i], omega[i]
        overlap = np.abs(np.conj(ref).T @ V) ** 2
        perm = _best_assignment(overlap)
        perms[i] = perm
        om_c[i] = w[perm]
        v_c[i] = V[:, perm]
        # aggiorna i riferimenti
        cluster_of = {}
        for g in _clusters(w, tol):
            for j in g:
                cluster_of[j] = g
        new_ref = V[:, perm].copy()
        for b in range(nb):
            g = cluster_of[perm[b]]
            if len(g) > 1:                      # degenere: proietta il vecchio riferimento
                P = V[:, g] @ np.conj(V[:, g]).T
                r = P @ ref[:, b]
                nrm = np.linalg.norm(r)
                if nrm > 1e-8:
                    new_ref[:, b] = r / nrm
        ref = new_ref
    return om_c, v_c, perms


def connect_path(crystal, path, omega, vecs):
    """Collega i rami su tutto il percorso e assegna i nomi segmento per segmento.

    - segmento che parte o arriva in Gamma: nomi calcolati vicino a Gamma (dove LA/TA/LO/TO
      sono ben definiti), lungo la direzione del segmento;
    - segmento lontano da Gamma (es. X-W): eredita i nomi dal segmento precedente,
      confrontando gli autovettori nel punto di giunzione (che e' lo stesso q).
    Ritorna (omega_c, vecs_c, names) con names[s] = lista di nomi per colonna nel segmento s.
    """
    om_c, v_c = omega.copy(), vecs.copy()
    names = []
    q = path["q"]
    gamma_labels = {"Γ"}
    tick_names = [t[1] for t in path["ticks"]]
    for s, (i0, i1) in enumerate(path["segments"]):
        o, v, _ = connect(omega[i0:i1 + 1], vecs[i0:i1 + 1])
        start_is_gamma = tick_names[s] in gamma_labels or np.allclose(q[i0], 0)
        end_is_gamma = tick_names[min(s + 1, len(tick_names) - 1)] in gamma_labels or np.allclose(q[i1], 0)
        if start_is_gamma:
            nm = name_branches(o[1], v[1], q[i0 + 1] - q[i0], crystal.n_atoms, crystal.dim)
        elif end_is_gamma or not names:
            j = len(o) - 2
            nm = name_branches(o[j], v[j], q[i0 + j] - q[i1], crystal.n_atoms, crystal.dim)
        else:
            prev_v, prev_names = v_c[i0], names[-1]          # giunzione: ultimo punto del segmento precedente
            perm = _best_assignment(np.abs(np.conj(prev_v).T @ v[0]) ** 2)
            nm = [None] * len(prev_names)
            for b, j in enumerate(perm):
                nm[j] = prev_names[b]
        om_c[i0:i1 + 1], v_c[i0:i1 + 1] = o, v
        names.append(nm)
    return om_c, v_c, names


def longitudinal_fraction(vec, qdir, n_atoms, dim):
    """Quota del moto parallela a q: sum_alpha |qhat . e_alpha|^2 (1 = longitudinale, 0 = trasversale)."""
    e = np.asarray(vec).reshape(n_atoms, dim)
    qhat = np.asarray(qdir, dtype=float) / np.linalg.norm(qdir)
    return float(np.sum(np.abs(e @ qhat) ** 2))


def name_branches(omega_near, vecs_near, qdir, n_atoms, dim):
    """Nomi dei rami a partire da un punto vicino a Gamma (q piccolo ma non nullo).

    - acustici: i `dim` rami con frequenza piu' bassa (vanno a 0 in Gamma);
    - longitudinale (L) se il moto e' parallelo a q, trasversale (T) altrimenti;
    - in 1D c'e' solo moto longitudinale: 'acustico' e 'ottico'.
    Ritorna una lista di nomi nell'ordine delle colonne.
    """
    nb = len(omega_near)
    order = np.argsort(omega_near)
    names = [None] * nb
    if dim == 1:
        for rank, b in enumerate(order):
            names[b] = "acustico" if rank == 0 else ("ottico" if nb == 2 else f"ottico {rank}")
        return names
    acoustic, optic = order[:dim], order[dim:]
    for group, kind in ((acoustic, "A"), (optic, "O")):
        frac = [longitudinal_fraction(vecs_near[:, b], qdir, n_atoms, dim) for b in group]
        n_long = len(group) // dim          # un ramo longitudinale ogni `dim` rami
        long_idx = set(np.argsort(frac)[::-1][:n_long])
        t = l = 0
        for j, b in enumerate(group):        # gruppo gia' in ordine di frequenza
            if j in long_idx:
                l += 1
                names[b] = f"L{kind}" if n_long == 1 else f"L{kind}{l}"
            else:
                t += 1
                names[b] = f"T{kind}{t}" if (len(group) - n_long) > 1 else f"T{kind}"
    return names
