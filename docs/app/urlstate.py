"""Stato condiviso dell'app e sua codifica nell'indirizzo (link condivisibile).

Lo stato e' minimo: materiale, posizione di q lungo il percorso (frazione 0..1, cosi' non dipende
dal numero di punti), nome del ramo, rapporto M/m e zona estesa. Tutte le viste leggono e
scrivono questo stato: dispersione, zona di Brillouin e spazio reale restano sempre d'accordo.

Esempio di indirizzo:  .../#m=Si&q=0.250&b=LA
Modulo senza dipendenze dal browser: si testa con pytest.
"""
from urllib.parse import parse_qsl, quote, urlencode

DEFAULT = dict(m="Si", q=0.25, b="", r=2.0, ext=False)


def encode(state):
    """dict di stato -> frammento '#...' (solo i campi utili)."""
    items = {"m": state["m"], "q": f"{state['q']:.3f}"}
    if state.get("b"):
        items["b"] = state["b"]
    if state.get("r") is not None and state.get("uses_r"):
        items["r"] = f"{state['r']:.1f}"
    if state.get("ext"):
        items["ext"] = "1"
    return "#" + urlencode(items, quote_via=quote, safe="")


def decode(fragment, valid_materials):
    """'#...' -> dict di stato; valori mancanti o non validi tornano ai predefiniti."""
    st = dict(DEFAULT)
    raw = dict(parse_qsl(fragment.lstrip("#"), keep_blank_values=False))
    if raw.get("m") in valid_materials:
        st["m"] = raw["m"]
    try:
        st["q"] = min(max(float(raw.get("q", st["q"])), 0.0), 1.0)
    except ValueError:
        pass
    b = raw.get("b", "")
    st["b"] = b if b.replace("_", "").isalnum() and len(b) <= 12 else ""
    try:
        st["r"] = min(max(float(raw.get("r", st["r"])), 1.0), 5.0)
    except ValueError:
        pass
    st["ext"] = raw.get("ext") == "1"
    return st


def nearest_point(points_xy, x, y, max_dist):
    """Indice del punto (in pixel) piu' vicino a (x, y), o None se oltre max_dist."""
    best, best_d = None, max_dist
    for i, (px, py) in enumerate(points_xy):
        d = ((px - x) ** 2 + (py - y) ** 2) ** 0.5
        if d <= best_d:
            best, best_d = i, d
    return best


def step_branch(omegas, current, direction):
    """Ramo successivo (direction=+1, verso l'alto) o precedente in frequenza al punto corrente.
    omegas: lista di frequenze (None/nan = ramo assente in quel punto)."""
    valid = [j for j, w in enumerate(omegas) if w is not None and w == w]
    order = sorted(valid, key=lambda j: omegas[j])
    if current not in order:
        return order[0] if order else current
    k = order.index(current) + direction
    return order[min(max(k, 0), len(order) - 1)]
