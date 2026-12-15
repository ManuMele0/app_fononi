"""Catene 1D: soluzioni analitiche.

Notazione:
- catena monoatomica: massa M, costante di forza gamma, passo a
      omega(k) = 2 sqrt(gamma/M) |sin(ka/2)|                       (4.10)
- catena biatomica: masse M (pesante) e m, molla K, periodo a (vicini a a/2)
      omega^2_(-/+) = K(m+M)/(mM) -/+ K sqrt[((m+M)/(mM))^2 - 4 sin^2(ka/2)/(mM)]
  con ampiezza relativa alpha = u_m / u_M:
      alpha = 2K cos(ka/2) / (2K - omega^2 m) = (2K - omega^2 M) / (2K cos(ka/2))

Queste formule sono il riferimento esatto con cui verificheremo il risolutore
generale det(D(q) - omega^2 I) = 0 della Fase 2.

Tutte le funzioni accettano scalari o array numpy di k.
"""
import numpy as np


# ---------------------------------------------------------------- monoatomica
def omega_mono(k, gamma=1.0, M=1.0, a=1.0):
    """Relazione di dispersione (4.10)."""
    k = np.asarray(k, dtype=float)
    return 2.0 * np.sqrt(gamma / M) * np.abs(np.sin(k * a / 2.0))


def vg_mono(k, gamma=1.0, M=1.0, a=1.0):
    """Velocita' di gruppo d(omega)/dk, analitica.

    Derivata di 2 sqrt(g/M)|sin(ka/2)|: a sqrt(g/M) cos(ka/2) sign(sin(ka/2)).
    Vale +-v_s per k -> 0 e 0 al bordo della BZ (onda stazionaria).
    """
    k = np.asarray(k, dtype=float)
    s = np.sin(k * a / 2.0)
    return a * np.sqrt(gamma / M) * np.cos(k * a / 2.0) * np.sign(s)


def sound_velocity_mono(gamma=1.0, M=1.0, a=1.0):
    """v = sqrt(gamma/M) a  (4.11)."""
    return np.sqrt(gamma / M) * a


# ----------------------------------------------------------------- biatomica
def omega_diatomic(k, K=1.0, M=2.0, m=1.0, a=1.0):
    """Ritorna (omega_acustico, omega_ottico) per ogni k."""
    k = np.asarray(k, dtype=float)
    s = K * (m + M) / (m * M)
    c = 4.0 * K ** 2 * np.sin(k * a / 2.0) ** 2 / (m * M)       # = omega_-^2 * omega_+^2
    r = np.sqrt(s ** 2 - c)
    w2_opt = s + r
    # omega_-^2 = s - r perde cifre per k -> 0 (cancellazione): uso il prodotto delle radici
    w2_ac = c / w2_opt
    return np.sqrt(w2_ac), np.sqrt(w2_opt)


def vg_diatomic(k, K=1.0, M=2.0, m=1.0, a=1.0, h=None):
    """Velocita' di gruppo dei due rami per differenze centrali.

    La formula analitica ha forme 0/0 in k=0 (ramo acustico) e al bordo
    quando M=m; le differenze centrali sono stabili ovunque e, con passo
    h = 1e-6 * (pi/a), hanno errore ~1e-12: piu' che sufficiente.
    """
    k = np.asarray(k, dtype=float)
    h = h if h is not None else 1e-6 * np.pi / a
    ap, op = omega_diatomic(k + h, K, M, m, a)
    am, om = omega_diatomic(k - h, K, M, m, a)
    return (ap - am) / (2 * h), (op - om) / (2 * h)


def sound_velocity_diatomic(K=1.0, M=2.0, m=1.0, a=1.0):
    """v_s = a sqrt(K / (2(m+M)))."""
    return a * np.sqrt(K / (2.0 * (m + M)))


def amplitudes_diatomic(k, omega, K=1.0, M=2.0, m=1.0, a=1.0):
    """Ampiezze normalizzate (u_M, u_m) del modo (k, omega).

    Le due espressioni equivalenti di alpha hanno denominatori che si annullano
    in punti diversi (bordo della BZ). Scrivo ciascuna come vettore non
    normalizzato e tengo quella di norma maggiore: cosi' il risultato e'
    definito anche dove alpha -> 0 o alpha -> infinito.
    Ritorna un array (..., 2) reale: segno opposto = moto in controfase.
    """
    k = np.asarray(k, dtype=float)
    omega = np.asarray(omega, dtype=float)
    c = np.cos(k * a / 2.0)
    w2 = omega ** 2
    v1 = np.stack([2 * K * c, 2 * K - w2 * M], axis=-1)        # dalla eq. (1)
    v2 = np.stack([2 * K - w2 * m, 2 * K * c], axis=-1)        # dalla eq. (2)
    n1 = np.linalg.norm(v1, axis=-1, keepdims=True)
    n2 = np.linalg.norm(v2, axis=-1, keepdims=True)
    v = np.where(n1 >= n2, v1 / n1, v2 / n2)
    # convenzione: u_M >= 0 (se u_M = 0, u_m > 0)
    sign = np.where(np.abs(v[..., :1]) > 1e-12, np.sign(v[..., :1]), np.sign(v[..., 1:]))
    return v * sign
