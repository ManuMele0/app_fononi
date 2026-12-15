"""Percorsi tra punti di alta simmetria nella zona di Brillouin.

Coordinate dei punti in unita' di 2*pi/a, cartesiane (a = passo reticolare; per l'fcc e il
bcc a = lato del cubo convenzionale). Che i punti stiano davvero sul bordo della BZ costruita
con Wigner-Seitz e' verificato nei test.
"""
import numpy as np

# punti dell'fcc in unita' di 2*pi/a (a = lato del cubo convenzionale)
FCC_POINTS = {
    "Γ": (0.0, 0.0, 0.0),
    "X": (1.0, 0.0, 0.0),
    "W": (1.0, 0.5, 0.0),
    "K": (0.75, 0.75, 0.0),
    "L": (0.5, 0.5, 0.5),
}
FCC_PATH = ["Γ", "X", "W", "K", "Γ", "L"]

BCC_POINTS = {"Γ": (0, 0, 0), "H": (0, 1, 0), "N": (0.5, 0.5, 0), "P": (0.5, 0.5, 0.5)}
BCC_PATH = ["Γ", "H", "N", "Γ", "P", "H"]

# quadrato: X = centro del lato, M = vertice
SQUARE_POINTS = {"Γ": (0, 0), "X": (0.5, 0), "M": (0.5, 0.5)}
SQUARE_PATH = ["Γ", "X", "M", "Γ"]

# esagonale con a1 = (1, 0), a2 = (1/2, sqrt(3)/2): M = centro del lato, K = vertice
HEX_POINTS = {"Γ": (0, 0), "M": (0, 1 / np.sqrt(3)), "K": (1 / 3, 1 / np.sqrt(3))}
HEX_PATH = ["Γ", "M", "K", "Γ"]

# cubico semplice: X centro faccia, M centro spigolo, R vertice del cubo
SC_POINTS = {"Γ": (0, 0, 0), "X": (0.5, 0, 0), "M": (0.5, 0.5, 0), "R": (0.5, 0.5, 0.5)}
SC_PATH = ["Γ", "X", "M", "Γ", "R", "X"]


def rect_points(b_over_a):
    """Rettangolo a x b: X lungo x, Y lungo y, S vertice."""
    y = 0.5 / b_over_a
    return {"Γ": (0, 0), "X": (0.5, 0), "S": (0.5, y), "Y": (0, y)}


RECT_PATH = ["Γ", "X", "S", "Y", "Γ"]


def hcp_points(c_over_a):
    """Esagonale 3D (hcp) con a1 = (a,0,0), a2 = (-a/2, a sqrt3/2, 0), c lungo z."""
    t = 0.5 / c_over_a
    M, K = (0.5, 0.5 / np.sqrt(3), 0.0), (1 / 3, 1 / np.sqrt(3), 0.0)
    return {"Γ": (0, 0, 0), "M": M, "K": K, "A": (0, 0, t), "L": (M[0], M[1], t), "H": (K[0], K[1], t)}


HCP_PATH = ["Γ", "M", "K", "Γ", "A", "L", "H", "A"]


def build_path(points, labels, a=1.0, n_per_unit=120):
    """Campiona i segmenti tra i punti nominati.

    points: dict nome -> coordinate in unita' di 2pi/a.
    Ritorna dict con
      q:        (Nq, d) vettori cartesiani,
      x:        (Nq,) ascissa = lunghezza percorsa (per il grafico),
      ticks:    [(x, nome)] posizione dei punti di alta simmetria,
      segments: [(i_start, i_end)] indici (inclusi) di ogni segmento.
    I punti di giunzione sono ripetuti in entrambi i segmenti: cosi' ogni segmento e'
    continuo e il collegamento dei rami lavora segmento per segmento.
    """
    scale = 2 * np.pi / a
    qs, xs, segs, ticks = [], [], [], [(0.0, labels[0])]
    x0 = 0.0
    for A, B in zip(labels[:-1], labels[1:]):
        qa, qb = np.array(points[A]) * scale, np.array(points[B]) * scale
        length = np.linalg.norm(qb - qa)
        n = max(int(np.ceil(length / scale * n_per_unit)), 8)
        t = np.linspace(0, 1, n + 1)
        start = sum(len(s) for s in qs)
        qs.append(qa + t[:, None] * (qb - qa))
        xs.append(x0 + t * length)
        segs.append((start, start + n))
        x0 += length
        ticks.append((x0, B))
    return dict(q=np.vstack(qs), x=np.concatenate(xs), ticks=ticks, segments=segs)


def chain_path(a=1.0, n=401):
    """Catena 1D: k da -pi/a a pi/a, un solo segmento passante per Gamma."""
    k = np.linspace(-np.pi / a, np.pi / a, n)
    return dict(q=k[:, None], x=k, ticks=[(-np.pi / a, "−π/a"), (0.0, "Γ"), (np.pi / a, "π/a")],
                segments=[(0, n - 1)])
