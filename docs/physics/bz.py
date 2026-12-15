"""Prima zona di Brillouin come cella di Wigner-Seitz del reticolo reciproco.

Definizione: la prima BZ e' la regione dello spazio reciproco piu' vicina
all'origine Gamma che a qualunque altro punto G del reticolo reciproco. Ogni G definisce
il piano bisettore q.G = |G|^2/2; la BZ e' l'intersezione dei semispazi q.G <= |G|^2/2.
E' la costruzione grafica classica: si tracciano i piani bisettori dei segmenti Gamma-G.

- 1D: segmento [-b/2, b/2]
- 2D: poligono, ottenuto tagliando un quadrato grande con i semipiani (Sutherland-Hodgman)
- 3D: poliedro: vertici = intersezioni di terne di piani che rispettano tutti i vincoli;
      facce = vertici che giacciono sullo stesso piano, ordinati in senso antiorario.
"""
from itertools import combinations, product

import numpy as np

TOL = 1e-9


def reciprocal_points(recip, nmax=2):
    """Punti G = sum n_i b_i (escluso 0) con |n_i| <= nmax."""
    d = recip.shape[0]
    ns = np.array([n for n in product(range(-nmax, nmax + 1), repeat=d) if any(n)])
    return ns @ recip


def relevant_vectors(recip):
    """G i cui piani bisettori sono davvero facce della BZ ("Voronoi-relevant").

    Per un tale G il punto medio G/2 sta sulla faccia (la cella e' simmetrica rispetto a
    x -> G - x): quindi G/2 deve rispettare tutti gli altri vincoli, con uguaglianza solo
    per G stesso.
    """
    G = reciprocal_points(recip)
    G = G[np.argsort(np.linalg.norm(G, axis=1))]
    h = 0.5 * np.einsum("ij,ij->i", G, G)
    keep = []
    scale = h.max()
    for i, g in enumerate(G):
        slack = G @ (g / 2) - h                  # <= 0 se g/2 e' dentro il semispazio di ogni G'
        slack[i] = -1.0
        if np.all(slack < -TOL * scale):
            keep.append(i)
    return G[keep]


def wigner_seitz_1d(recip):
    b = abs(float(recip[0, 0]))
    return np.array([-b / 2, b / 2])


def _clip(poly, n, c):
    """Taglia il poligono con il semipiano n.x <= c."""
    out = []
    for i in range(len(poly)):
        p, q = poly[i], poly[(i + 1) % len(poly)]
        fp, fq = n @ p - c, n @ q - c
        if fp <= TOL:
            out.append(p)
        if (fp < -TOL and fq > TOL) or (fp > TOL and fq < -TOL):
            t = fp / (fp - fq)
            out.append(p + t * (q - p))
    return np.array(out)


def wigner_seitz_2d(recip):
    """Vertici del poligono (antiorario)."""
    G = relevant_vectors(recip)
    L = 2 * np.linalg.norm(G, axis=1).max()
    poly = np.array([[-L, -L], [L, -L], [L, L], [-L, L]], dtype=float)
    for g in G:
        poly = _clip(poly, g, 0.5 * g @ g)
    # rimuove vertici doppi
    keep = [0] + [i for i in range(1, len(poly)) if np.linalg.norm(poly[i] - poly[i - 1]) > 1e-7]
    poly = poly[keep]
    if np.linalg.norm(poly[0] - poly[-1]) < 1e-7:
        poly = poly[:-1]
    return poly


def wigner_seitz_3d(recip):
    """Ritorna dict(vertices (V,3), faces [lista di indici antiorari visti da fuori],
    normals (F,3) = G della faccia, edges [(i,j)])."""
    G = relevant_vectors(recip)
    h = 0.5 * np.einsum("ij,ij->i", G, G)
    scale = h.max()
    verts = []
    for i, j, k in combinations(range(len(G)), 3):
        A = G[[i, j, k]]
        if abs(np.linalg.det(A)) < 1e-10 * scale ** 1.5:
            continue
        v = np.linalg.solve(A, h[[i, j, k]])
        if np.all(G @ v - h <= TOL * scale * 10):
            if not any(np.linalg.norm(v - w) < 1e-7 * np.sqrt(scale) for w in verts):
                verts.append(v)
    verts = np.array(verts)
    faces, normals = [], []
    for g, hh in zip(G, h):
        on = np.where(np.abs(verts @ g - hh) < 1e-7 * scale)[0]
        if len(on) < 3:
            continue
        n = g / np.linalg.norm(g)
        c = verts[on].mean(axis=0)
        e1 = verts[on[0]] - c
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        ang = np.arctan2((verts[on] - c) @ e2, (verts[on] - c) @ e1)
        faces.append([int(x) for x in on[np.argsort(ang)]])
        normals.append(n)
    edges = set()
    for f in faces:
        for a, b in zip(f, f[1:] + f[:1]):
            edges.add((min(a, b), max(a, b)))
    return dict(vertices=verts, faces=faces, normals=np.array(normals), edges=sorted(edges))


def polygon_area(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def polyhedron_volume(bz):
    """Somma di piramidi con vertice in Gamma: V = sum (1/3) * area_faccia * distanza."""
    V = 0.0
    verts = bz["vertices"]
    for f, n in zip(bz["faces"], bz["normals"]):
        P = verts[f]
        c = P.mean(axis=0)
        area = 0.5 * np.linalg.norm(sum(np.cross(P[i] - c, P[(i + 1) % len(P)] - c) for i in range(len(P))))
        V += area * abs(c @ n) / 3
    return V


def inside_bz(q, recip, tol=1e-7):
    """True se q e' nella BZ (bordo incluso): nessun G e' piu' vicino di Gamma."""
    G = relevant_vectors(recip)
    return bool(np.all(G @ q - 0.5 * np.einsum("ij,ij->i", G, G) <= tol * np.max(G @ G.T)))


def on_bz_boundary(q, recip, tol=1e-7):
    G = relevant_vectors(recip)
    slack = G @ q - 0.5 * np.einsum("ij,ij->i", G, G)
    sc = np.max(np.einsum("ij,ij->i", G, G))
    return bool(np.all(slack <= tol * sc) and np.any(np.abs(slack) <= tol * sc))


def fold_to_bz(q, recip):
    """Riporta q nella prima BZ sottraendo il G piu' vicino (q e q-G sono lo stesso modo)."""
    q = np.asarray(q, dtype=float)
    # 1) coordinate frazionarie arrotondate: q finisce nella cella primitiva vicino a Gamma
    q = q - np.round(np.linalg.solve(recip.T, q)) @ recip
    # 2) poi il G piu' vicino tra i vicini: q finisce nella cella di Wigner-Seitz
    G = np.vstack([np.zeros(recip.shape[0]), reciprocal_points(recip, 2)])
    return q - G[np.argmin(np.linalg.norm(q - G, axis=1))]
