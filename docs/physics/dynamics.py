"""Dinamica reticolare generale nell'approssimazione armonica.

Formalismo
----------
Un cristallo e' descritto da
- vettori di reticolo a_1..a_d (righe di `lattice`, d = 1, 2 o 3),
- base: posizioni tau_alpha (cartesiane) e masse M_alpha degli n atomi per cella,
- costanti di forza Phi: per ogni coppia (alpha nella cella 0, beta nella cella R)
  un blocco d x d tale che  M_alpha s''_alpha,i = - sum Phi_ij s_beta,j.

Con l'ansatz s = u / sqrt(M) e^{i(q.r - wt)} le equazioni del moto diventano
    w^2 u = D(q) u,
    D_{alpha i, beta j}(q) = sum_R Phi_ij(alpha, beta, R) / sqrt(M_alpha M_beta) e^{i q.(R + tau_beta - tau_alpha)}
e le frequenze sono le radici degli autovalori: det(D(q) - w^2 I) = 0, con d*n rami.

Fase usata: posizioni atomiche (R + tau), (x_n^0 = na/2 per la catena
biatomica). Cosi' gli autovettori danno direttamente l'ampiezza relativa alpha delle formule 1D.

Le costanti di forza sono memorizzate come lista di coppie ("pairs"): e' la forma in cui
convertiremo anche i dati di phonopy nella Fase 5, quindi il solutore non cambiera'.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Crystal:
    lattice: np.ndarray      # (d, d) righe = vettori di reticolo
    positions: np.ndarray    # (n, d) posizioni cartesiane della base
    masses: np.ndarray       # (n,)
    # costanti di forza come coppie
    alpha: np.ndarray        # (P,) indice atomo nella cella 0
    beta: np.ndarray         # (P,) indice atomo nella cella R
    dvec: np.ndarray         # (P, d) R + tau_beta - tau_alpha
    phi: np.ndarray          # (P, d, d) blocchi delle costanti di forza

    @property
    def dim(self):
        return self.lattice.shape[0]

    @property
    def n_atoms(self):
        return len(self.masses)

    @property
    def n_branches(self):
        return self.dim * self.n_atoms

    def reciprocal(self):
        """b_i con a_i . b_j = 2 pi delta_ij (righe)."""
        return 2 * np.pi * np.linalg.inv(self.lattice).T


def spring_crystal(lattice, positions, masses, shells, tol=1e-6):
    """Costruisce un Crystal con molle di Born-von Karman.

    shells: lista di (distanza, k_longitudinale, k_trasversale). Ogni coppia di atomi a
    quella distanza e' collegata da una molla con costante k_L lungo il legame e k_T
    perpendicolare. Il potenziale della molla e'
        1/2 k_L (rhat.(s_b - s_a))^2 + 1/2 k_T |(I - rhat rhat)(s_b - s_a)|^2
    da cui il blocco fuori diagonale Phi_ab = -(k_L rhat rhat + k_T (I - rhat rhat)) e il
    termine di autointerazione Phi_aa(0) = -sum degli altri: e' la regola di somma
    acustica sum Phi = 0, che garantisce w = 0 in Gamma per i rami acustici.
    """
    lattice = np.atleast_2d(np.asarray(lattice, dtype=float))
    positions = np.asarray(positions, dtype=float).reshape(-1, lattice.shape[0])
    masses = np.asarray(masses, dtype=float)
    d, n = lattice.shape[0], len(masses)
    rmax = max(s[0] for s in shells) + tol
    # numero di immagini necessarie per coprire rmax
    heights = 1.0 / np.linalg.norm(np.linalg.inv(lattice), axis=0)
    nmax = np.ceil(rmax / heights).astype(int) + 1
    grids = np.meshgrid(*[np.arange(-m, m + 1) for m in nmax], indexing="ij")
    cells = np.stack([g.ravel() for g in grids], axis=1) @ lattice   # (C, d)

    eye = np.eye(d)
    A, B, D, P = [], [], [], []
    self_blocks = np.zeros((n, d, d))
    for a in range(n):
        for b in range(n):
            vecs = cells + positions[b] - positions[a]
            dist = np.linalg.norm(vecs, axis=1)
            for r0, kl, kt in shells:
                for v in vecs[np.abs(dist - r0) < tol]:
                    rr = np.outer(v, v) / (v @ v)
                    blk = kl * rr + kt * (eye - rr)
                    A.append(a); B.append(b); D.append(v); P.append(-blk)
                    self_blocks[a] += blk
    for a in range(n):
        A.append(a); B.append(a); D.append(np.zeros(d)); P.append(self_blocks[a])
    return Crystal(lattice, positions, masses, np.array(A), np.array(B),
                   np.array(D).reshape(-1, d), np.array(P).reshape(-1, d, d))


def dynamical_matrix(crystal, q):
    """D(q) per uno o piu' vettori q (cartesiani). Ritorna (..., d*n, d*n) complessa."""
    c = crystal
    q = np.asarray(q, dtype=float).reshape(-1, c.dim)
    d, n = c.dim, c.n_atoms
    phase = np.exp(1j * q @ c.dvec.T)                                # (Nq, P)
    w = 1.0 / np.sqrt(c.masses[c.alpha] * c.masses[c.beta])         # (P,)
    blocks = phase[:, :, None, None] * (w[:, None, None] * c.phi)   # (Nq, P, d, d)
    Dm = np.zeros((len(q), n, d, n, d), dtype=complex)
    # accumula ogni coppia nel suo blocco (alpha, beta); np.add.at gestisce indici ripetuti
    np.add.at(Dm.transpose(0, 1, 3, 2, 4), (slice(None), c.alpha, c.beta), blocks)
    return Dm.reshape(len(q), n * d, n * d)


def solve(crystal, q):
    """Frequenze e autovettori per ogni q.

    Ritorna
      omega: (Nq, d*n) ordinate in modo crescente; autovalori negativi (instabilita')
             sono restituiti come -sqrt(|w^2|), convenzione usuale;
      vecs:  (Nq, d*n, d*n) autovettori normalizzati (colonne), componenti (alpha, i).
    """
    Dm = dynamical_matrix(crystal, q)
    Dm = 0.5 * (Dm + np.conj(np.swapaxes(Dm, -1, -2)))   # rimuove asimmetrie da arrotondamento
    w2, vecs = np.linalg.eigh(Dm)
    omega = np.sign(w2) * np.sqrt(np.abs(w2))
    return omega, vecs


def displacements(crystal, vec):
    """Ampiezze reali-spaziali u_alpha = e_alpha / sqrt(M_alpha) di un autovettore. (n, d) complesse."""
    e = np.asarray(vec).reshape(crystal.n_atoms, crystal.dim)
    return e / np.sqrt(crystal.masses)[:, None]


# ---------------------------------------------------------------- modelli pronti
def monatomic_chain(gamma=1.0, M=1.0, a=1.0):
    return spring_crystal([[a]], [[0.0]], [M], [(a, gamma, 0.0)])


def diatomic_chain(K=1.0, M=2.0, m=1.0, a=1.0):
    """Periodo a, M in 0 e m in a/2, molle K tra primi vicini (distanza a/2)."""
    return spring_crystal([[a]], [[0.0], [a / 2]], [M, m], [(a / 2, K, 0.0)])


FCC_PRIMITIVE = 0.5 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float)


def fcc_nn(k=1.0, M=1.0, a=1.0, k2=0.0):
    """fcc (cella primitiva, 1 atomo) con molle centrali tra i 12 primi vicini
    (e, se k2 > 0, tra i 6 secondi vicini)."""
    shells = [(a / np.sqrt(2), k, 0.0)] + ([(a, k2, 0.0)] if k2 else [])
    return spring_crystal(a * FCC_PRIMITIVE, [[0, 0, 0]], [M], shells)


def diamond_springs(kl=1.0, kt=0.25, k2=0.3, M=1.0, a=1.0, m=None):
    """Diamante: reticolo fcc con base di 2 atomi in 0 (massa M) e (1/4,1/4,1/4)a (massa m).
    Con m = M e' il diamante; con m != M ha la struttura della zincoblenda (qui SOLO molle, senza
    cariche: nessuno splitting LO-TO). Molle ai 4 primi vicini (k_L, k_T) e ai 12 secondi (k2)."""
    pos = [[0, 0, 0], [0.25 * a, 0.25 * a, 0.25 * a]]
    shells = [(np.sqrt(3) / 4 * a, kl, kt), (a / np.sqrt(2), k2, 0.0)]
    return spring_crystal(a * FCC_PRIMITIVE, pos, [M, M if m is None else m], shells)


def square_springs(k1=1.0, k2=0.5, M=1.0, a=1.0):
    """Reticolo quadrato 2D (moto nel piano), 1 atomo: molle centrali ai 4 primi vicini (k1)
    e ai 4 secondi vicini sulla diagonale (k2, senza le quali il ramo TA lungo Gamma-X e' nullo)."""
    return spring_crystal(a * np.eye(2), [[0, 0]], [M], [(a, k1, 0.0), (a * np.sqrt(2), k2, 0.0)])


HEX_PRIMITIVE = np.array([[1.0, 0.0], [0.5, np.sqrt(3) / 2]])


def honeycomb_springs(kl=1.0, kt=0.3, k2=0.2, M=1.0, a=1.0, m=None):
    """Reticolo esagonale 2D con base di 2 atomi (nido d'ape): con m = M come il grafene nel
    piano, con m != M come il nitruro di boro esagonale (qui solo molle, senza cariche).
    Molle ai 3 primi vicini a distanza a/sqrt(3) (k_L, k_T) e ai 6 secondi vicini a distanza a (k2)."""
    pos = [[0.0, 0.0], [0.5 * a, a / (2 * np.sqrt(3))]]
    shells = [(a / np.sqrt(3), kl, kt), (a, k2, 0.0)]
    return spring_crystal(a * HEX_PRIMITIVE, pos, [M, M if m is None else m], shells)


def triangular_springs(k1=1.0, k2=0.0, M=1.0, a=1.0):
    """Reticolo triangolare 2D (esagonale, 1 atomo): 6 primi vicini a distanza a. Anche con sole
    molle centrali e' rigido (i triangoli non si deformano): non servono secondi vicini."""
    shells = [(a, k1, 0.0)] + ([(a * np.sqrt(3), k2, 0.0)] if k2 else [])
    return spring_crystal(a * HEX_PRIMITIVE, [[0, 0]], [M], shells)


def rectangular_springs(kx=1.0, ky=0.4, kd=0.3, M=1.0, a=1.0, b=1.4):
    """Reticolo rettangolare 2D (a != b): molle diverse lungo x (k_x) e lungo y (k_y) piu' le
    diagonali (k_d). Cristallo anisotropo: la velocita' del suono dipende dalla direzione."""
    lat = np.array([[a, 0.0], [0.0, b]])
    shells = [(a, kx, 0.0), (b, ky, 0.0), (np.hypot(a, b), kd, 0.0)]
    return spring_crystal(lat, [[0, 0]], [M], shells)


def checkerboard_springs(k1=1.0, k2=0.3, M=1.0, m=1.0, a=1.0):
    """Quadrato centrato 2D (scacchiera), 2 atomi: M in (0,0) e m al centro del quadrato.
    Molle tra atomi diversi (primi vicini, a/sqrt(2)) e tra atomi uguali (lato a). Con M = m e' un
    reticolo quadrato di passo a/sqrt(2) ruotato di 45 gradi: la cella e' doppia e i rami si ripiegano
    (stesso fenomeno della catena biatomica con M = m)."""
    shells = [(a / np.sqrt(2), k1, 0.0), (a, k2, 0.0)]
    return spring_crystal(a * np.eye(2), [[0, 0], [a / 2, a / 2]], [M, m], shells)


def kagome_springs(k1=1.0, k2=0.25, M=1.0, a=1.0):
    """Kagome 2D: reticolo esagonale con 3 atomi agli angoli di triangoli che condividono i
    vertici. Con sole molle tra primi vicini ha modi "molli" a frequenza (quasi) nulla: con
    k2 piccolo resta una banda ottica quasi piatta, tipica di questo reticolo."""
    lat = a * HEX_PRIMITIVE
    pos = [[0, 0], 0.5 * lat[0], 0.5 * lat[1]]
    shells = [(a / 2, k1, 0.0), (a * np.sqrt(3) / 2, k2, 0.0)]
    return spring_crystal(lat, pos, [M, M, M], shells)


def sc_springs(k1=1.0, k2=0.4, M=1.0, a=1.0):
    """Cubico semplice, 1 atomo: 6 primi vicini (k1) e 12 secondi vicini (k2). Con le sole molle
    centrali tra primi vicini il cubo non resiste al taglio (TA nulli lungo Gamma-X)."""
    return spring_crystal(a * np.eye(3), [[0, 0, 0]], [M], [(a, k1, 0.0), (a * np.sqrt(2), k2, 0.0)])


BCC_PRIMITIVE = 0.5 * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], dtype=float)


def bcc_springs(k1=1.0, k2=0.5, M=1.0, a=1.0):
    """bcc, 1 atomo: 8 primi vicini a distanza a*sqrt(3)/2 (k1) e 6 secondi vicini a distanza a (k2)."""
    return spring_crystal(a * BCC_PRIMITIVE, [[0, 0, 0]], [M],
                          [(a * np.sqrt(3) / 2, k1, 0.0), (a, k2, 0.0)])


def cscl_springs(k1=1.0, k2=0.5, M=1.0, m=1.0, a=1.0):
    """Struttura CsCl (solo molle): cubo semplice con 2 atomi, M nei vertici e m al centro.
    Molle M-m tra primi vicini (a*sqrt(3)/2) e tra atomi uguali sul lato a. Con M = m diventa un
    bcc descritto con una cella cubica doppia: i rami si ripiegano nella BZ cubica, piu' piccola."""
    return spring_crystal(a * np.eye(3), [[0, 0, 0], [a / 2, a / 2, a / 2]], [M, m],
                          [(a * np.sqrt(3) / 2, k1, 0.0), (a, k2, 0.0)])


def hcp_springs(k1=1.0, kt=0.1, M=1.0, a=1.0, c_over_a=np.sqrt(8 / 3)):
    """hcp, 2 atomi uguali: 12 primi vicini a distanza a (6 nel piano, 6 nei piani sopra e sotto).
    Rapporto c/a ideale sqrt(8/3), come per sfere rigide impacchettate."""
    c = c_over_a * a
    lat = np.array([[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, c]])
    frac = np.array([[1 / 3, 2 / 3, 1 / 4], [2 / 3, 1 / 3, 3 / 4]])
    return spring_crystal(lat, frac @ lat, [M, M], [(a, k1, kt)])


def crystal_from_json(data):
    """Cristallo dai dati convertiti da phonopy (tools/phonopy_to_json.py): stesse coppie
    (alpha, beta, d, Phi) dei modelli a molle, ma con costanti di forza da calcoli DFT."""
    return Crystal(lattice=np.array(data["lattice"], float), positions=np.array(data["positions"], float),
                   masses=np.array(data["masses"], float), alpha=np.array(data["alpha"], int),
                   beta=np.array(data["beta"], int), dvec=np.array(data["dvec"], float),
                   phi=np.array(data["phi"], float))
