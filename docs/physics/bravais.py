"""Reticoli di Bravais 3D con un atomo per cella e molle generiche (modelli didattici).

I 14 reticoli di Bravais 3D si dividono in 7 sistemi cristallini. Nell'app ci sono gia' i tre
cubici (sc, bcc, fcc); qui si aggiungono gli altri sistemi:
    tetragonale P e I, ortorombico P, C, I, F, esagonale P, romboedrico R, monoclino P, triclino P.

Vettori primitivi e punti di alta simmetria seguono la convenzione standard di
W. Setyawan, S. Curtarolo, Comput. Mater. Sci. 49, 299 (2010): i punti sono dati in coordinate
frazionarie dei vettori reciproci b_i e convertiti qui in coordinate cartesiane (unita' 2pi/a).
I test verificano che ogni punto (tranne Gamma) stia davvero sul bordo della zona di Brillouin
costruita con Wigner-Seitz: un errore di convenzione lo farebbe cadere dentro o fuori.

Molle: ogni atomo e' collegato a tutti i vicini entro una distanza che include i tre vettori
primitivi (cosi' le molle "tengono insieme" tutto il reticolo e nessun modo ha omega = 0 fuori
da Gamma), con rigidita' che cala con la distanza k(r) = k1 (d_min / r)^4, piu' una piccola
componente trasversale (resistenza al taglio). Nei reticoli allungati il suono e' quindi piu'
lento lungo l'asse lungo, come nei cristalli anisotropi veri.
"""
import numpy as np

from physics.dynamics import spring_crystal

s3 = np.sqrt(3.0)


def _tet(c=1.4):
    lat = np.diag([1.0, 1.0, c])
    f = {"Γ": (0, 0, 0), "X": (0, .5, 0), "M": (.5, .5, 0), "Z": (0, 0, .5), "R": (0, .5, .5),
         "A": (.5, .5, .5)}
    return lat, f, ["Γ", "X", "M", "Γ", "Z", "R", "A", "Z"], [1.0, 1.0, c]


def _bct(c=0.8):                                         # BCT1: c < a
    lat = 0.5 * np.array([[-1, 1, c], [1, -1, c], [1, 1, -c]])
    e = (1 + c * c) / 4
    f = {"Γ": (0, 0, 0), "X": (0, 0, .5), "M": (-.5, .5, .5), "Z": (e, e, -e), "P": (.25, .25, .25),
         "N": (0, .5, 0), "Z1": (-e, 1 - e, e)}
    return lat, f, ["Γ", "X", "M", "Γ", "Z", "P", "N", "Z1", "M"], [1.0, 1.0, c]


def _orc(b=1.3, c=1.6):
    lat = np.diag([1.0, b, c])
    f = {"Γ": (0, 0, 0), "X": (.5, 0, 0), "S": (.5, .5, 0), "Y": (0, .5, 0), "Z": (0, 0, .5),
         "U": (.5, 0, .5), "R": (.5, .5, .5), "T": (0, .5, .5)}
    return lat, f, ["Γ", "X", "S", "Y", "Γ", "Z", "U", "R", "T", "Z"], [1.0, b, c]


def _orcc(b=1.5, c=1.2):
    lat = np.array([[.5, -b / 2, 0], [.5, b / 2, 0], [0, 0, c]])
    z = (1 + 1 / b ** 2) / 4
    f = {"Γ": (0, 0, 0), "X": (z, z, 0), "S": (0, .5, 0), "R": (0, .5, .5), "A": (z, z, .5),
         "Z": (0, 0, .5), "Y": (-.5, .5, 0), "X1": (-z, 1 - z, 0), "A1": (-z, 1 - z, .5),
         "T": (-.5, .5, .5)}
    return lat, f, ["Γ", "X", "S", "R", "A", "Z", "Γ", "Y", "X1", "A1", "T", "Y"], [1.0, b, c]


def _orci(b=1.3, c=1.6):
    lat = 0.5 * np.array([[-1, b, c], [1, -b, c], [1, b, -c]])
    z, e = (1 + 1 / c ** 2) / 4, (1 + b ** 2 / c ** 2) / 4
    d, m = (b ** 2 - 1) / (4 * c ** 2), (1 + b ** 2) / (4 * c ** 2)
    f = {"Γ": (0, 0, 0), "X": (-z, z, z), "L": (-m, m, .5 - d), "T": (0, 0, .5), "W": (.25, .25, .25),
         "R": (0, .5, 0), "X1": (z, 1 - z, -z), "Z": (.5, .5, -.5), "Y": (e, -e, e), "S": (.5, 0, 0)}
    return lat, f, ["Γ", "X", "L", "T", "W", "R", "X1", "Z", "Γ", "Y", "S", "W"], [1.0, b, c]


def _orcf(b=1.4, c=1.7):                                 # ORCF1: 1/a^2 > 1/b^2 + 1/c^2
    lat = 0.5 * np.array([[0, b, c], [1, 0, c], [1, b, 0]])
    z = (1 + 1 / b ** 2 - 1 / c ** 2) / 4
    e = (1 + 1 / b ** 2 + 1 / c ** 2) / 4
    f = {"Γ": (0, 0, 0), "Y": (.5, 0, .5), "T": (1, .5, .5), "Z": (.5, .5, 0), "X": (0, e, e),
         "A1": (.5, .5 - z, 1 - z), "L": (.5, .5, .5)}
    return lat, f, ["Γ", "Y", "T", "Z", "Γ", "X", "A1", "Y"], [1.0, b, c]


def _hex(c=1.2):
    lat = np.array([[.5, -s3 / 2, 0], [.5, s3 / 2, 0], [0, 0, c]])
    f = {"Γ": (0, 0, 0), "M": (.5, 0, 0), "K": (1 / 3, 1 / 3, 0), "A": (0, 0, .5), "L": (.5, 0, .5),
         "H": (1 / 3, 1 / 3, .5)}
    return lat, f, ["Γ", "M", "K", "Γ", "A", "L", "H", "A"], [1.0, s3, c]


def _rhl(alpha_deg=70.0):                                # RHL1: alpha < 90 gradi
    al = np.radians(alpha_deg)
    ca, c2, s2 = np.cos(al), np.cos(al / 2), np.sin(al / 2)
    lat = np.array([[c2, -s2, 0], [c2, s2, 0], [ca / c2, 0, np.sqrt(1 - ca ** 2 / c2 ** 2)]])
    e = (1 + 4 * ca) / (2 + 4 * ca)
    n = 0.75 - e / 2
    f = {"Γ": (0, 0, 0), "L": (.5, 0, 0), "B1": (.5, 1 - e, e - 1), "Z": (.5, .5, .5),
         "P1": (1 - n, 1 - n, 1 - e), "F": (.5, .5, 0), "Q": (1 - n, n, 0), "X": (n, 0, -n),
         "P": (e, n, n), "B": (e, .5, 1 - e)}
    return lat, f, ["B1", "L", "Γ", "Z", "P1", "F", "Q"], None


def _mcl(b=1.2, c=1.4, alpha_deg=70.0):                 # monoclino P: a, b <= c, alpha < 90 gradi
    al = np.radians(alpha_deg)
    lat = np.array([[1.0, 0, 0], [0, b, 0], [0, c * np.cos(al), c * np.sin(al)]])
    e = (1 - b * np.cos(al) / c) / (2 * np.sin(al) ** 2)
    n = 0.5 - e * c * np.cos(al) / b
    f = {"Γ": (0, 0, 0), "Y": (0, 0, .5), "H": (0, e, 1 - n), "C": (0, .5, .5), "E": (.5, .5, .5),
         "M1": (.5, 1 - e, n), "A": (.5, .5, 0), "X": (0, .5, 0), "H1": (0, 1 - e, n), "Z": (.5, 0, 0),
         "D": (.5, 0, .5)}
    return lat, f, ["Γ", "Y", "H", "C", "E", "M1", "A", "X", "H1"], None


def _tri():
    """Triclino: nessun angolo retto e lati diversi (la simmetria minima: solo l'inversione)."""
    a, b, c = 1.0, 1.15, 1.3
    al, be, ga = np.radians([80.0, 75.0, 85.0])
    cx = c * np.cos(be)
    cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    lat = np.array([[a, 0, 0], [b * np.cos(ga), b * np.sin(ga), 0], [cx, cy, np.sqrt(c * c - cx * cx - cy * cy)]])
    f = {"Γ": (0, 0, 0), "X": (.5, 0, 0), "Y": (0, .5, 0), "Z": (0, 0, .5)}
    return lat, f, ["X", "Γ", "Y", "Γ", "Z"], None


# chiave -> (nome per il menu, descrizione, costruttore, testo sulla zona di Brillouin)
SPECS = {
    "tet": ("Tetragonale P, 1 atomo", "tetragonale semplice (c = 1,4 a): un cubo allungato lungo z, "
            "quindi il suono è più lento lungo Γ–Z che lungo Γ–X", _tet,
            "prisma a base quadrata: X e M sulla base, Z al centro della faccia superiore, R e A sul bordo"),
    "bct": ("Tetragonale I (corpo centrato), 1 atomo", "tetragonale a corpo centrato (c = 0,8 a): "
            "un bcc schiacciato lungo z", _bct,
            "ottaedro troncato deformato: perde la simmetria cubica, e i punti Z e Z₁ si separano"),
    "orc": ("Ortorombico P, 1 atomo", "ortorombico semplice (a : b : c = 1 : 1,3 : 1,6): tre lati diversi "
            "ad angolo retto, quindi tre velocità del suono diverse lungo x, y, z", _orc,
            "parallelepipedo rettangolo: X, Y, Z al centro delle facce, S, U, T sugli spigoli, R nei vertici"),
    "orcc": ("Ortorombico C (basi centrate), 1 atomo", "ortorombico a basi centrate (b = 1,5 a, c = 1,2 a): "
             "un atomo in più al centro delle facce xy", _orcc,
             "prisma a base esagonale non regolare: S e Y sui lati, X e X₁ sui vertici della base"),
    "orci": ("Ortorombico I (corpo centrato), 1 atomo", "ortorombico a corpo centrato (a : b : c = "
             "1 : 1,3 : 1,6)", _orci,
             "poliedro con 14 facce di forma diversa: è il 'cugino' a bassa simmetria del dodecaedro rombico"),
    "orcf": ("Ortorombico F (facce centrate), 1 atomo", "ortorombico a facce centrate (a : b : c = "
             "1 : 1,4 : 1,7): un fcc deformato", _orcf,
             "ottaedro troncato deformato: le facce non sono più quadrati ed esagoni regolari"),
    "hexp": ("Esagonale P, 1 atomo", "esagonale semplice (c = 1,2 a), un atomo per cella (a differenza "
             "dell'hcp, che ne ha due): nessun ramo ottico", _hex,
             "prisma esagonale: M al centro delle facce laterali, K sugli spigoli, A, L, H sopra"),
    "rhl": ("Romboedrico R, 1 atomo", "romboedrico (cubo deformato lungo la diagonale, α = 70°). "
            "Con α = 60° sarebbe l'fcc, con α = 90° il cubico semplice", _rhl,
            "poliedro con un asse di ordine 3 (verso Z): F, L e Z al centro delle facce"),
    "mcl": ("Monoclino P, 1 atomo", "monoclino semplice (a : b : c = 1 : 1,2 : 1,4, α = 70°): "
            "un solo angolo non retto", _mcl,
            "prisma obliquo: rimane un solo asse di ordine 2"),
    "tric": ("Triclino P, 1 atomo", "triclino (lati 1 : 1,15 : 1,3, angoli 80°, 75°, 85°): nessuna "
            "simmetria oltre all'inversione, quindi i tre rami acustici hanno velocità diverse in ogni "
            "direzione", _tri,
            "poliedro senza simmetrie (solo l'inversione): X, Y, Z = metà dei vettori reciproci b₁, b₂, b₃"),
}


def lattice_and_path(key):
    """Ritorna (lattice (3,3) con a = 1, punti {nome: coord. cartesiane in unita' 2pi/a}, percorso,
    cella convenzionale ortogonale per la vista reale o None)."""
    lat, frac, path, conv = SPECS[key][2]()
    lat = np.asarray(lat, float)
    to_cart = np.linalg.inv(lat).T                       # righe = b_i / 2pi
    points = {n: np.asarray(v, float) @ to_cart for n, v in frac.items()}
    return lat, points, path, conv


def bravais_springs(lat, k1=1.0, kt_ratio=0.15, M=1.0, power=4):
    """Molle verso tutti i vicini entro la distanza dei tre vettori primitivi (vedi docstring)."""
    lat = np.asarray(lat, float)
    rc = 1.02 * np.linalg.norm(lat, axis=1).max()
    n = 3
    g = np.arange(-n, n + 1)
    R = np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1).reshape(-1, 3) @ lat
    r = np.linalg.norm(R, axis=1)
    r = np.unique(np.round(r[(r > 1e-9) & (r <= rc)], 9))
    dmin = r[0]
    shells = [(ri, k1 * (dmin / ri) ** power, kt_ratio * k1 * (dmin / ri) ** power) for ri in r]
    return spring_crystal(lat, [[0, 0, 0]], [M], shells, tol=1e-7)


def make(key):
    return bravais_springs(lattice_and_path(key)[0])
