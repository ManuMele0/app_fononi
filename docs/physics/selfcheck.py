"""Controllo dell'ambiente (Fase 0).

Verifica che numpy sia disponibile e che la diagonalizzazione di una matrice
hermitiana complessa funzioni: e' l'operazione su cui si basera' tutto il
calcolo di det(D(q) - w^2 I) = 0 nelle fasi successive.
"""
import sys

import numpy as np


def environment_report():
    """Ritorna (ok, righe_di_testo)."""
    lines = [f"Python {sys.version.split()[0]}", f"numpy {np.__version__}"]

    # Matrice hermitiana 2x2 con autovalori noti: 1 e 3.
    h = np.array([[2.0, 1j], [-1j, 2.0]])
    w = np.linalg.eigvalsh(h)
    ok = bool(np.allclose(w, [1.0, 3.0]))
    lines.append(f"eigvalsh hermitiana: {'OK' if ok else 'ERRORE'} {w.round(6).tolist()}")
    return ok, lines
