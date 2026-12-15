"""Punto di ingresso dell'app nel browser (PyScript).

Fase 5: materiali reali (Si, Ar, Cr, Ti) con costanti di forza calcolate da phonopy e convertite
offline in JSON (tools/phonopy_to_json.py); qui il nostro risolutore D(q) ricalcola le frequenze.
Fase 4: zona di Brillouin (Wigner-Seitz) collegata al grafico tramite il vettore q.
- Catene 1D: linee = formule analitiche, punti = risolutore generale.
- 2D e 3D a molle: modelli DIDATTICI per confronto.
Unita' ridotte: a = 1, costanti di forza ~1, massa = 1.
"""
import json

import numpy as np
from pyodide.ffi import create_proxy
from pyscript import document, window

from app.bz_view import BZView
from app.dispersion_view import DispersionView, html_name
from app.real_view import RealView
from app.urlstate import decode, encode, step_branch
from physics import bravais, bz, chain1d, dynamics
from physics.branches import connect_path
from physics.paths import (BCC_PATH, BCC_POINTS, FCC_PATH, FCC_POINTS, HCP_PATH, HEX_PATH,
                           HEX_POINTS, RECT_PATH, SC_PATH, SC_POINTS, SQUARE_PATH, SQUARE_POINTS,
                           build_path, hcp_points, rect_points)
from physics.selfcheck import environment_report

el = document.getElementById
layout, status_text, viewport = el("layout"), el("status-text"), el("viewport")
material, ratio, ratio_out = el("material"), el("ratio"), el("ratio-out")
numeric, branch_mode, extended = el("numeric"), el("branch-mode"), el("extended")
field_ratio, field_numeric, field_mode, field_ext = (el("field-ratio"), el("field-numeric"),
                                                     el("field-mode"), el("field-extended"))
caption, bz_caption = el("disp-caption"), el("bz-caption")

view = DispersionView("chart-dispersion")
bzv = BZView("chart-bz")
realv = RealView("real-view")
mode_label, real_caption = el("mode-label"), el("real-caption")
amp, speed, pause = el("amp"), el("speed"), el("pause")
K_GRID = np.linspace(-np.pi, np.pi, 401)
K_NUM = np.linspace(-np.pi, np.pi, 25)
K_EXT = np.linspace(-2 * np.pi, 2 * np.pi, 801)
K_NUM_EXT = np.linspace(-2 * np.pi, 2 * np.pi, 49)
TICKS_1D = [(-np.pi, "−π/a"), (0.0, "Γ"), (np.pi, "π/a")]
TICKS_EXT = [(-2 * np.pi, "−2π/a"), (-np.pi, "−π/a"), (0.0, "Γ"), (np.pi, "π/a"), (2 * np.pi, "2π/a")]

# colore fisso per nome di ramo (slot della palette categorica validata, ordine fisso)
SLOT = {"acustico": 1, "ottico": 2, "LA": 1, "LO": 2, "TA": 3, "TA1": 3, "TA2": 4,
        "TO": 5, "TO1": 5, "TO2": 6}
# modelli a molle: descrizione, costruttore (riceve M/m), punti, percorso, tipo di zona, usa M/m
M2 = "M/m"
MODELS = {
    "square": ("reticolo quadrato, 1 atomo: molle tra primi e secondi vicini",
               lambda r: dynamics.square_springs(), SQUARE_POINTS, SQUARE_PATH, "square", False),
    "rect": ("reticolo rettangolare (b = 1,4 a), 1 atomo: molle più rigide lungo x che lungo y, "
             "quindi il suono è più veloce lungo Γ–X che lungo Γ–Y (cristallo anisotropo)",
             lambda r: dynamics.rectangular_springs(), rect_points(1.4), RECT_PATH, "rect", False),
    "tri": ("reticolo triangolare, 1 atomo: 6 primi vicini; rigido anche con sole molle centrali",
            lambda r: dynamics.triangular_springs(), HEX_POINTS, HEX_PATH, "hex", False),
    "checker": ("quadrato centrato (scacchiera), 2 atomi M e m. Con M = m la cella è doppia e i rami "
                "si ripiegano, come nella catena biatomica; con M ≠ m si apre un gap",
                lambda r: dynamics.checkerboard_springs(M=r, m=1.0), SQUARE_POINTS, SQUARE_PATH, "square", True),
    "honey": ("nido d'ape, 2 atomi M e m: con M = m come il grafene nel piano (due rami si toccano in K), "
              "con M ≠ m come il nitruro di boro esagonale (la degenerazione in K si rompe)",
              lambda r: dynamics.honeycomb_springs(M=r, m=1.0), HEX_POINTS, HEX_PATH, "hex", True),
    "kagome": ("kagome, 3 atomi su triangoli che condividono i vertici: una banda ottica quasi piatta "
               "(onde che quasi non si propagano, v<sub>g</sub> ≈ 0)",
               lambda r: dynamics.kagome_springs(), HEX_POINTS, HEX_PATH, "hex", False),
    "sc": ("cubico semplice, 1 atomo: molle tra primi e secondi vicini",
           lambda r: dynamics.sc_springs(), SC_POINTS, SC_PATH, "sc", False),
    "bcc": ("bcc, 1 atomo: molle tra primi e secondi vicini",
            lambda r: dynamics.bcc_springs(), BCC_POINTS, BCC_PATH, "bcc", False),
    "fcc": ("fcc, 1 atomo: molle tra primi vicini", lambda r: dynamics.fcc_nn(), FCC_POINTS, FCC_PATH,
            "fcc", False),
    "hcp": ("hcp, 2 atomi uguali, c/a ideale = √(8/3): molle tra i 12 primi vicini",
            lambda r: dynamics.hcp_springs(), hcp_points(np.sqrt(8 / 3)), HCP_PATH, "hcp", False),
    "cscl": ("struttura CsCl, 2 atomi M e m (solo molle, senza cariche). Con M = m è un bcc descritto "
             "con una cella cubica doppia: rami ripiegati; con M ≠ m si apre un gap",
             lambda r: dynamics.cscl_springs(M=r, m=1.0), SC_POINTS, SC_PATH, "sc", True),
    "diam": ("diamante con atomi M e m: con M = m è il diamante, con M ≠ m ha la struttura della "
             "zincoblenda (solo molle, senza cariche: niente splitting LO‑TO)",
             lambda r: dynamics.diamond_springs(M=r, m=1.0), FCC_POINTS, FCC_PATH, "fcc", True),
}

# altri reticoli di Bravais 3D (1 atomo per cella, molle generiche: physics/bravais.py)
for _k, (_menu, _desc, _f, _bz) in bravais.SPECS.items():
    _lat, _pts, _path, _conv = bravais.lattice_and_path(_k)
    MODELS[_k] = (_desc + ". Molle verso tutti i vicini entro la lunghezza dei vettori primitivi, più "
                  "rigide se più corte", (lambda r, k=_k: bravais.make(k)), _pts, _path, _k, False)
_cache = {}
state = dict(material=None, frac=0.3, x=None, q_of=None, sel_name=None, data=None)


# ------------------------------------------------------------------ catene 1D
def compare(crystal, analytic, k_pts):
    om_num, _ = dynamics.solve(crystal, k_pts[:, None])
    ref = np.stack(analytic(k_pts), axis=-1)
    err = float(np.max(np.abs(om_num ** 2 - ref ** 2)))
    cls = "" if err < 1e-10 else ' class="err"'
    return om_num, (f"<span{cls}>risolutore generale vs formula: max |Δω²| = {err:.1e}"
                    f"{'' if err < 1e-10 else ' (NON coincidono)'}</span>")


def chain_data():
    show_num = numeric.checked
    ext = material.value == "di" and extended.checked
    k = K_EXT if ext else K_GRID
    header = lambda i: f"k = {k[i] / np.pi:+.3f} π/a"
    base = dict(x=k, ticks=TICKS_EXT if ext else TICKS_1D, segments=[(0, len(k) - 1)], header=header,
                x_title="k  (zona estesa: 1ª e 2ª zona)" if ext else "k  (prima zona di Brillouin)",
                reference=None)
    if material.value == "mono":
        om = chain1d.omega_mono(k)
        om_num, cmp_text = compare(dynamics.monatomic_chain(), lambda q: (chain1d.omega_mono(q),), K_NUM)
        caption.innerHTML = (f"ω(k) = 2√(γ/M)|sin(ka/2)| · v<sub>s</sub> = {chain1d.sound_velocity_mono():.3f} · "
                             f"ω<sub>max</sub> = {om.max():.3f} in k = ±π/a (v<sub>g</sub> = 0, onda stazionaria)"
                             + (f"<br>Linee: formula analitica · punti: {cmp_text}" if show_num else ""))
        return dict(base, y_label="ω / √(γ/M)", gap=None, numeric=(K_NUM, om_num) if show_num else None,
                    series=[dict(name="acustico", slot=1, omega=om, vg=chain1d.vg_mono(k))])
    M = float(ratio.value)
    ac, op = chain1d.omega_diatomic(k, 1.0, M, 1.0)
    vac, vop = chain1d.vg_diatomic(k, 1.0, M, 1.0)
    k_num = K_NUM_EXT if ext else K_NUM
    om_num, cmp_text = compare(dynamics.diatomic_chain(1.0, M, 1.0),
                               lambda q: chain1d.omega_diatomic(q, 1.0, M, 1.0), k_num)
    edge_ac, edge_op = np.sqrt(2 / M), np.sqrt(2.0)
    if ext:
        # zona estesa: ramo acustico nella 1ª zona, ottico nella 2ª (stesso modo, k spostato di G)
        first, second = np.abs(k) <= np.pi + 1e-12, np.abs(k) >= np.pi - 1e-12
        ac, vac = np.where(first, ac, np.nan), np.where(first, vac, np.nan)
        op, vop = np.where(second, op, np.nan), np.where(second, vop, np.nan)
        fn = np.abs(k_num) <= np.pi + 1e-12
        om_num = np.column_stack([np.where(fn, om_num[:, 0], np.nan), np.where(~fn | np.isclose(np.abs(k_num), np.pi),
                                                                               om_num[:, 1], np.nan)])
        base["reference"] = (2 * np.abs(np.sin(k / 4)), "catena monoatomica di passo a/2")
    caption.innerHTML = (f"M/m = {M:.1f} · v<sub>s</sub> = {chain1d.sound_velocity_diatomic(1.0, M, 1.0):.3f} · "
                         f"ω<sub>ottico</sub>(Γ) = {np.sqrt(2 * (1 + 1 / M)):.3f} · "
                         f"gap = [{edge_ac:.3f}, {edge_op:.3f}] (bordo: √(2K/M), √(2K/m))"
                         + ("<br>Zona estesa: il ramo ottico è disegnato in π/a ≤ |k| ≤ 2π/a. "
                            "Con M = m il gap si chiude e la curva coincide con la catena monoatomica "
                            "di passo a/2 (tratteggio)." if ext else "")
                         + (f"<br>Linee: formula analitica · punti: {cmp_text}" if show_num else ""))
    return dict(base, y_label="ω / √(K/m)",
                gap=(edge_ac, edge_op) if edge_op - edge_ac > 1e-9 else None,
                numeric=(k_num, om_num) if show_num else None,
                series=[dict(name="acustico", slot=1, omega=ac, vg=vac),
                        dict(name="ottico", slot=2, omega=op, vg=vop)])


def chain_scene():
    ext = material.value == "di" and extended.checked
    b = 2 * np.pi
    bz_caption.innerHTML = (
        "Reticolo reciproco: G = n·2π/a (punti). 1ª zona di Brillouin: |k| ≤ π/a, cioè i k più "
        "vicini a Γ che a ogni altro G. k e k + G descrivono lo stesso moto degli atomi."
        + ("<br>Zona estesa: fuori dalla 1ª zona, il cerchio vuoto è q − G, lo stesso modo riportato "
           "nella 1ª zona." if ext else ""))
    return dict(dim=1, b=b, extended=ext)


# ------------------------------------------------------------- cristalli 2D/3D
# materiali reali: JSON prodotti offline da tools/phonopy_to_json.py (costanti di forza phonopy)
REAL = ("Si", "Ar", "Cr", "Ti")
BZ_TEXT = {
    "fcc": "reticolo reciproco bcc → ottaedro troncato: X al centro delle facce quadrate, "
           "L di quelle esagonali, W e K sugli spigoli",
    "bcc": "reticolo reciproco fcc → dodecaedro rombico: N al centro delle facce, H e P vertici",
    "hcp": "reticolo reciproco esagonale → prisma esagonale: A al centro della base, M al centro "
           "delle facce laterali, K sugli spigoli verticali, L e H sul bordo della base",
    "sc": "reticolo reciproco cubico → cubo: X al centro delle facce, M al centro degli spigoli, "
          "R nei vertici",
}
BZ_TEXT.update({k: v[3] for k, v in bravais.SPECS.items()})


def load_json(key):
    with open(f"data/{key}.json", encoding="utf-8") as f:
        return json.load(f)


def solve_model(key):
    """Calcolo pesante una sola volta per materiale: soluzione, rami collegati, zona di Brillouin."""
    ckey = (key, ratio.value if key in MODELS and MODELS[key][5] else None)
    if ckey in _cache:
        return _cache[ckey]
    if key in REAL:
        data = load_json(key)
        crystal = dynamics.crystal_from_json(data)
        k0 = 2 * np.pi / data["a"]
        points = {n: np.array(v, float) for n, v in data["points"].items()}
        labels = data["path"]
        path = build_path({n: v / k0 for n, v in points.items()}, labels, a=data["a"])
        info = dict(real=True, data=data, scale=data["freq_factor"], lattice_type=data["lattice_type"])
    else:
        desc, make, pts, labels, lt, uses_ratio = MODELS[key]
        crystal = make(float(ratio.value) if uses_ratio else 1.0)
        path = build_path(pts, labels)
        points = {n: 2 * np.pi * np.array(p, float) for n, p in pts.items()}
        info = dict(real=False, desc=desc, scale=1.0, lattice_type=lt)
    om, vecs = dynamics.solve(crystal, path["q"])
    om = om * info["scale"]
    oc, vc, names = connect_path(crystal, path, om, vecs)
    rec = crystal.reciprocal()
    if crystal.dim == 2:
        geo = dict(poly=bz.wigner_seitz_2d(rec), relevant=bz.relevant_vectors(rec))
    else:
        geo = dict(poly=bz.wigner_seitz_3d(rec))
    info.update(crystal=crystal, path=path, om=om, vecs=vecs, oc=oc, vc=vc, names=names, geo=geo,
                points=points, labels=labels)
    _cache[ckey] = info
    return info


def group_velocity(omega, x, segments):
    vg = np.zeros_like(omega)
    for i0, i1 in segments:
        vg[i0:i1 + 1] = np.gradient(omega[i0:i1 + 1], x[i0:i1 + 1])
    return vg


def crystal_data():
    key = material.value
    m = solve_model(key)
    crystal, path, om, oc, names = m["crystal"], m["path"], m["om"], m["oc"], m["names"]
    x, segs = path["x"], path["segments"]
    seg_of = np.zeros(len(x), dtype=int)
    for s, (i0, i1) in enumerate(segs):
        seg_of[i0:i1 + 1] = s
    # v_g = d omega / d k. Reale: nu in THz, k in 1/angstrom -> v = 2pi * dnu/dk * 100 m/s
    vg_scale = 2 * np.pi * 0.1 if m["real"] else 1.0

    def header(i):
        if m["real"]:
            comps = ", ".join(f"{round(c, 3) + 0.0:.3f}" for c in path["q"][i])
            unit = "Å⁻¹"
        else:
            comps = ", ".join(f"{round(c, 2) + 0.0:.2f}" for c in path["q"][i] / (2 * np.pi))   # niente "−0.00"
            unit = "2π/a"
        a, b = path["ticks"][seg_of[i]][1], path["ticks"][seg_of[i] + 1][1]
        return f"{html_name(a)}–{html_name(b)} · q = ({comps}) {unit}"

    def vg(w):
        return vg_scale * group_velocity(w, x, segs)

    if branch_mode.value == "sorted":
        series = [dict(name=f"ω{b + 1}", slot=b + 1, omega=om[:, b], vg=vg(om[:, b]))
                  for b in range(om.shape[1])]
        how = ("Rami <b>ordinati per frequenza</b>: dove due rami si incrociano le linee "
               "“rimbalzano” e il colore salta da un ramo all'altro (spigoli nelle curve).")
    else:
        all_names = sorted({n for nm in names for n in nm}, key=lambda n: SLOT.get(n, 9))
        slots, used = {}, set()
        for name in all_names:                       # slot fisso per nome; i nomi rari prendono il primo libero
            sl = SLOT.get(name)
            if sl is None or sl in used:
                sl = next(i for i in range(1, 7) if i not in used)
            slots[name] = sl
            used.add(sl)
        series = []
        for name in all_names:
            w = np.empty(len(x))
            for (i0, i1), nm in zip(segs, names):
                w[i0:i1 + 1] = oc[i0:i1 + 1, nm.index(name)]
            series.append(dict(name=name, slot=slots[name], omega=w, vg=vg(w)))
        how = ("Rami <b>collegati seguendo l'autovettore</b>: ogni colore resta sullo stesso ramo "
               "anche dove le curve si incrociano. Nomi assegnati vicino a Γ "
               "(L = moto parallelo a q, T = perpendicolare; A = va a 0 in Γ, O = ottico).")
    d, n = crystal.dim, crystal.n_atoms
    if m["real"]:
        data = m["data"]
        caption.innerHTML = (
            f"<b>{data['name']}</b>: {data['structure']}, legame {data['bonding']} · "
            f"{crystal.n_branches} rami = {d} × {n} · ν<sub>max</sub> = {om.max():.2f} THz. {how}"
            f"<br>Dati: {data['source']}. Costanti di forza da phonopy, frequenze ricalcolate qui "
            f"con la nostra D(q) (coincidono con phonopy entro 10⁻⁶ THz).")
        y_label, vg_unit, y_sym, y_unit = "ν = ω/2π (THz)", " km/s", "ν", " THz"
    else:
        mr = f" · M/m = {float(ratio.value):.1f}" if MODELS[key][5] else ""
        caption.innerHTML = (f"{m['desc']}{mr} · {crystal.n_branches} rami = {d} × {n} "
                             f"(dimensioni × atomi). {how}<br>Modello a molle didattico, non un "
                             f"materiale reale.")
        y_label, vg_unit, y_sym, y_unit = "ω (unità ridotte)", "", "ω", ""
    return dict(x=x, ticks=path["ticks"], segments=segs, header=header, series=series,
                y_label=y_label, x_title="percorso nella zona di Brillouin", gap=None,
                numeric=None, reference=None, vg_unit=vg_unit, y_sym=y_sym, y_unit=y_unit)


def crystal_scene():
    m = solve_model(material.value)
    crystal, path, geo, points = m["crystal"], m["path"], m["geo"], m["points"]
    rec = crystal.reciprocal()
    expected = (2 * np.pi) ** crystal.dim / abs(np.linalg.det(crystal.lattice))
    if crystal.dim == 2:
        extent = 1.12 * np.linalg.norm(geo["relevant"], axis=1).max()
        G = bz.reciprocal_points(rec, 2)
        G = G[np.all(np.abs(G) <= extent, axis=1)]
        area = bz.polygon_area(geo["poly"])
        bz_caption.innerHTML = (
            f"Punti: reticolo reciproco G. Tratteggio: assi dei segmenti Γ–G; la zona è la regione più "
            f"vicina a Γ che a ogni altro G (costruzione di Wigner–Seitz). Percorso: "
            f"{'–'.join(html_name(n) for n in m['labels'])}. Area = (2π)²/A<sub>cella</sub> = "
            f"{expected / (2 * np.pi) ** 2:.4f} (2π/a)² · costruita: {area / (2 * np.pi) ** 2:.4f} (2π/a)².")
        # schermi stretti: inquadratura stretta sulla zona (i punti G vicini escono dal riquadro),
        # cosi' i punti del percorso distano abbastanza da essere scelti con il dito
        zoom = 1.18 * np.linalg.norm(geo["poly"], axis=1).max()
        return dict(dim=2, poly=geo["poly"], relevant=geo["relevant"], G=G, extent=extent, zoom_extent=zoom,
                    path=path["q"], segments=path["segments"], points=points)
    poly = geo["poly"]
    vol = bz.polyhedron_volume(poly)
    if m["real"]:
        vol_txt = f"{expected:.4f} Å⁻³ · costruito: {vol:.4f} Å⁻³"
    else:
        vol_txt = f"{expected / (2 * np.pi) ** 3:.4f} (2π/a)³ · costruito: {vol / (2 * np.pi) ** 3:.4f} (2π/a)³"
    bz_caption.innerHTML = (
        f"Wigner–Seitz: {BZ_TEXT[m['lattice_type']]}. {len(poly['faces'])} facce. Percorso: "
        f"{'–'.join(html_name(n) for n in m['labels'])}. Volume = (2π)³/V<sub>cella</sub> = {vol_txt}. "
        f"Trascina per ruotare; tratteggio = spigoli nascosti.")
    return dict(dim=3, poly=poly, extent=1.08 * np.linalg.norm(poly["vertices"], axis=1).max(),
                path=path["q"], segments=path["segments"], points=points)


# ------------------------------------------------------------------- q condiviso
# Il modo selezionato (clic/tocco nel grafico) e' quello animato e mostrato nella zona;
# il passaggio del cursore mostra q nella zona solo in anteprima.
def on_hover(idx):
    show_q(idx)


def on_leave():
    show_q(sel_index())


def on_select(idx, j):
    """Unico punto in cui cambia il modo scelto: tutte le viste e l'indirizzo si aggiornano qui."""
    idx = int(min(max(idx, 0), len(state["x"]) - 1))
    state["frac"] = idx / max(len(state["x"]) - 1, 1)
    state["sel_name"] = state["data"]["series"][j]["name"]
    view.set_selection(idx, j)
    show_q(idx)
    show_mode(idx, j)
    write_hash()


def branch_index(idx):
    """Ramo da mostrare nel punto idx: quello scelto se esiste li', altrimenti LA/acustico/il primo."""
    series = state["data"]["series"]
    names = [s["name"] for s in series]
    pref = [state["sel_name"], "LA", "acustico"] + names
    return names.index(next(n for n in pref if n in names and np.isfinite(series[names.index(n)]["omega"][idx])))


def on_pick(idx):
    """Clic sul percorso nella zona di Brillouin: nuovo q, stesso ramo."""
    on_select(idx, branch_index(idx))


def step(dq=0, db=0):
    idx = sel_index()
    j = branch_index(idx)
    if dq:
        idx = int(min(max(idx + dq, 0), len(state["x"]) - 1))
        j = branch_index(idx)
    if db:
        j = step_branch([s["omega"][idx] for s in state["data"]["series"]], j, db)
    on_select(idx, j)


def uses_ratio(m):
    return m == "di" or (m in MODELS and MODELS[m][5])


def write_hash():
    m = material.value
    h = encode(dict(m=m, q=state["frac"], b=state["sel_name"], r=float(ratio.value), uses_r=uses_ratio(m),
                    ext=m == "di" and extended.checked))
    if window.location.hash != h:
        window.history.replaceState(None, "", h)


def read_hash():
    """Stato iniziale dal link (es. #m=Ti&q=0.4&b=TA1): chi riceve il link vede lo stesso modo."""
    st = decode(window.location.hash, {o.value for o in material.options})
    material.value = st["m"]
    ratio.value = str(st["r"])
    extended.checked = st["ext"]
    state.update(material=st["m"], frac=st["q"], sel_name=st["b"] or None)


def sel_index():
    return int(round(state["frac"] * (len(state["x"]) - 1)))


def show_q(idx):
    q, folded = state["q_of"](idx)
    bzv.set_q(q, folded)


def q_chain(idx):
    k = state["x"][idx]
    if abs(k) <= np.pi + 1e-12:
        return np.array([k]), None
    return np.array([k]), bz.fold_to_bz(np.array([k]), np.array([[2 * np.pi]]))


view.on_hover = on_hover
view.on_leave = on_leave
view.on_select = on_select
bzv.on_pick = on_pick


# ------------------------------------------------------------- spazio reale
def chain_crystal():
    return dynamics.monatomic_chain() if material.value == "mono" else \
        dynamics.diatomic_chain(1.0, float(ratio.value), 1.0)


def conv_unit(m):
    """Lati della cella convenzionale (per mostrare celle intere nel blocco animato)."""
    cr, lt = m["crystal"], m["lattice_type"]
    lat = cr.lattice
    if lt in ("fcc", "bcc", "sc"):
        a = m["data"]["a"] if m["real"] else 1.0
        return [a, a, a]
    if lt == "hcp":
        a = np.linalg.norm(lat[0])
        return [a, a * np.sqrt(3), np.linalg.norm(lat[2])]
    if lt in bravais.SPECS:
        _, _, _, conv = bravais.lattice_and_path(lt)
        return conv                                   # None per i reticoli obliqui: scatola libera
    if lt == "hex":
        a = np.linalg.norm(lat[0])
        return [a, a * np.sqrt(3)]
    return [np.linalg.norm(lat[0]), np.linalg.norm(lat[1])]       # quadrato, rettangolo


def update_structure():
    m = material.value
    w, h = realv.box.clientWidth, realv.box.clientHeight
    if m in ("mono", "di"):
        cr, unit, n, dim = chain_crystal(), [1.0], 24 if m == "mono" else 32, 1
    else:
        info = solve_model(m)
        cr, unit, dim = info["crystal"], conv_unit(info), info["crystal"].dim
        n = 150 if dim == 2 else 70           # 3D: pochi atomi, altrimenti l'onda non si legge
    key = (m, ratio.value if (m == "di" or (m in MODELS and MODELS[m][5])) else None,
           round(w / max(h, 1), 1) if dim == 2 else None, w, h)
    if state.get("struct_key") != key:
        realv.set_structure(cr, unit, n)
        state["struct_key"] = key
    return cr


def mode_vector(idx, j):
    """Autovettore e frequenza del modo (punto idx del grafico, serie j)."""
    data = state["data"]
    s = data["series"][j]
    if material.value in ("mono", "di"):
        k = data["x"][idx]
        om, v = dynamics.solve(chain_crystal(), np.array([[k]]))
        col = 0 if s["name"] == "acustico" else 1
        return np.array([k]), v[0][:, col]
    info = solve_model(material.value)
    q = info["path"]["q"][idx]
    if branch_mode.value == "sorted":
        return q, info["vecs"][idx][:, int(s["name"][1:]) - 1]
    seg = next(n for n, (i0, i1) in enumerate(info["path"]["segments"]) if i0 <= idx <= i1)
    return q, info["vc"][idx][:, info["names"][seg].index(s["name"])]


def show_mode(idx, j):
    update_structure()
    data = state["data"]
    s = data["series"][j]
    q, vec = mode_vector(idx, j)
    realv.set_mode(q, vec)
    w = s["omega"][idx]
    real = material.value in REAL
    if real:
        freq = f"ν = {w:.2f} THz"
        per = f"periodo reale 1/ν = {1 / w:.2f} ps" if w > 1e-6 else "ν = 0: traslazione rigida"
    else:
        freq = f"ω = {w:.3f}"
        per = f"periodo reale 2π/ω = {2 * np.pi / w:.2f} (unità ridotte)" if w > 1e-6 else "ω = 0: traslazione rigida"
    from app.dispersion_view import html_name
    mode_label.innerHTML = (f'<span class="sw" style="background:var(--series-{s["slot"]})"></span>'
                            f'<b>{html_name(s["name"])}</b> · {data["header"](idx)} · {freq}')
    real_caption.innerHTML = (
        f"Ampiezza esagerata: spostamento massimo = {float(amp.value) * 100:.0f}% della distanza tra primi "
        f"vicini. Animazione rallentata: un periodo dura {realv.period / realv.speed:.1f} s ({per}). "
        f"Clic o tocco su un punto del grafico per scegliere q e il ramo.")


# ------------------------------------------------------------------- eventi
def redraw(*_):
    m = material.value
    is_1d = m in ("mono", "di")
    field_ratio.hidden = not (m == "di" or (m in MODELS and MODELS[m][5]))
    field_ext.hidden = m != "di"
    field_numeric.hidden = not is_1d
    field_mode.hidden = is_1d
    ratio_out.textContent = f"{float(ratio.value):.1f}"
    if state["material"] != m:
        state["material"], state["frac"] = m, (0.62 if is_1d else 0.25)
        state["sel_name"] = None
    data = chain_data() if is_1d else crystal_data()
    view.render(data)
    bzv.render(chain_scene() if is_1d else crystal_scene())
    state["x"], state["data"] = data["x"], data
    if is_1d:
        state["q_of"] = q_chain
    else:
        path_q = solve_model(m)["path"]["q"]
        state["q_of"] = lambda i: (path_q[i], None)
    bzv.pick_q = data["x"].reshape(-1, 1) if is_1d else solve_model(m)["path"]["q"]
    bz_caption.insertAdjacentHTML("beforeend", "<br><b>Clic o tocco sul percorso</b> per scegliere q "
                                  "(il ramo resta lo stesso).")
    idx = sel_index()
    on_select(idx, branch_index(idx))


def select_tab(name):
    layout.dataset.tab = name
    el("tab-disp").setAttribute("aria-selected", str(name == "disp").lower())
    el("tab-recip").setAttribute("aria-selected", str(name == "recip").lower())
    redraw()


def on_resize(*_):
    w = window.innerWidth
    kind = "PC" if w >= 1024 else "tablet" if w >= 600 else "telefono"
    ver = document.querySelector('meta[name="app-version"]').content or "sviluppo"
    viewport.textContent = f"{w}px · layout {kind} · versione {ver}"
    redraw()


el("tab-disp").addEventListener("click", create_proxy(lambda e: select_tab("disp")))
el("tab-recip").addEventListener("click", create_proxy(lambda e: select_tab("recip")))
def on_ratio_input(*_):
    # catene: ridisegno continuo (formula, istantanea); modelli 2D/3D: calcolo piu' pesante
    # (~0,5 s), quindi durante il trascinamento aggiorno solo il numero e ricalcolo al rilascio
    if material.value == "di":
        redraw()
    else:
        ratio_out.textContent = f"{float(ratio.value):.1f}"


ratio.addEventListener("input", create_proxy(on_ratio_input))
for node, ev in ((material, "change"), (ratio, "change"), (numeric, "change"),
                 (branch_mode, "change"), (extended, "change")):
    node.addEventListener(ev, create_proxy(redraw))
window.addEventListener("resize", create_proxy(on_resize))


def on_amp(*_):
    realv.amp = float(amp.value)
    idx = sel_index()
    show_mode(idx, branch_index(idx))


def on_speed(*_):
    realv.speed = float(speed.value)
    on_amp()


def on_pause(*_):
    realv.paused = not realv.paused
    pause.textContent = "Riprendi" if realv.paused else "Pausa"
    pause.setAttribute("aria-pressed", str(realv.paused).lower())


amp.addEventListener("input", create_proxy(on_amp))
speed.addEventListener("input", create_proxy(on_speed))
pause.addEventListener("click", create_proxy(on_pause))
el("br-down").addEventListener("click", create_proxy(lambda e: step(db=-1)))
el("br-up").addEventListener("click", create_proxy(lambda e: step(db=+1)))


def on_key(ev):
    """Tastiera: frecce sinistra/destra spostano q (Maiusc: 10 punti), su/giu' cambiano ramo."""
    t = ev.target
    if t.tagName in ("INPUT", "SELECT", "TEXTAREA") or ev.ctrlKey or ev.altKey or ev.metaKey:
        return
    if ev.key == "Escape" and state.get("max"):
        set_maximized(None)
        return
    n = 10 if ev.shiftKey else 1
    act = {"ArrowLeft": dict(dq=-n), "ArrowRight": dict(dq=n), "ArrowUp": dict(db=1), "ArrowDown": dict(db=-1)}
    if ev.key in act:
        ev.preventDefault()
        step(**act[ev.key])
    elif ev.key == " " and t.tagName != "BUTTON":
        ev.preventDefault()
        on_pause()


def on_hashchange(*_):
    read_hash()
    redraw()


# ------------------------------------------------------------- schermo intero
# Il pannello viene allargato a tutta la finestra con il CSS (classe "maximized"): funziona su ogni
# browser, anche su iPhone dove l'API Fullscreen per gli elementi non c'e'. Dove l'API esiste si
# chiede in piu' lo schermo intero vero (spariscono anche le barre del browser).
def set_maximized(panel_id):
    old = state.get("max")
    if old:
        el(old).classList.remove("maximized")
        el(old).querySelector(".fs-btn").setAttribute("aria-pressed", "false")
        el(old).querySelector(".fs-btn").setAttribute("aria-label", "Schermo intero")
    state["max"] = panel_id
    document.body.classList.toggle("has-max", bool(panel_id))
    if panel_id:
        p = el(panel_id)
        p.classList.add("maximized")
        b = p.querySelector(".fs-btn")
        b.setAttribute("aria-pressed", "true")
        b.setAttribute("aria-label", "Esci dallo schermo intero")
        if document.fullscreenEnabled and not document.fullscreenElement:
            document.documentElement.requestFullscreen().catch(create_proxy(lambda e: None))
    elif document.fullscreenElement:
        document.exitFullscreen().catch(create_proxy(lambda e: None))
    redraw()


def on_fs_click(ev):
    pid = ev.currentTarget.dataset.panel
    set_maximized(None if state.get("max") == pid else pid)


def on_fs_change(*_):
    # uscita dallo schermo intero vero con Esc o con il gesto del sistema: si chiude anche il pannello
    if not document.fullscreenElement and state.get("max"):
        set_maximized(None)


for _b in document.querySelectorAll(".fs-btn"):
    _b.addEventListener("click", create_proxy(on_fs_click))
document.addEventListener("fullscreenchange", create_proxy(on_fs_change))
document.addEventListener("keydown", create_proxy(on_key))
window.addEventListener("hashchange", create_proxy(on_hashchange))

ok, lines = environment_report()
# il browser puo' ripristinare la posizione dei cursori dopo un ricaricamento: si parte da quella
realv.amp, realv.speed = float(amp.value), float(speed.value)
read_hash()
status_text.className = "ok" if ok else "err"
status_text.textContent = ("Autocontrollo superato · " if ok else "Autocontrollo fallito · ") + " · ".join(lines)
on_resize()
