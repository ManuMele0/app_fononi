"""Grafico della dispersione omega(q) lungo un percorso nella BZ, in SVG, con hover.

Regole DataViz applicate:
- un solo asse y; griglia e assi recessivi; linee da 2 px;
- colore = identita' del ramo, slot fisso per nome (LA sempre lo stesso colore, ovunque);
- fino a 4 rami: etichette dirette a fine linea; oltre: legenda sopra il grafico;
- testi nei colori del testo, mai nel colore della serie;
- area di hover = tutto il grafico, piu' grande delle linee.

data = dict(
  x=(Nq,), ticks=[(x, nome)], segments=[(i0, i1)],
  series=[dict(name, slot, omega=(Nq,), vg=(Nq,))],
  y_label=str, x_title=str, header=callable(i) -> str (prima riga del tooltip),
  gap=(lo, hi) | None, numeric=(x_pts, omega_pts (n, S)) | None,  # colonne nell'ordine di series
  reference=(omega (Nq,), etichetta) | None    # curva di confronto, tratteggiata e neutra
)
Valori NaN in omega = ramo non disegnato in quel tratto (zona estesa).
on_hover(i): richiamata con l'indice del punto sotto il cursore (collega le viste).
"""
import numpy as np
from pyodide.ffi import create_proxy
from pyscript import document

SVG_NS = "http://www.w3.org/2000/svg"


def _runs(mask):
    """Intervalli [i0, i1] consecutivi dove mask e' vero."""
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if not m and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def html_name(name):
    """'TA1' -> 'TA<sub>1</sub>' (pedice vero, mai trattino)."""
    head = name.rstrip("0123456789")
    tail = name[len(head):]
    return f"{head}<sub>{tail}</sub>" if tail else name


def svg_name(name):
    head = name.rstrip("0123456789")
    tail = name[len(head):]
    return f'{head}<tspan baseline-shift="sub" font-size="10">{tail}</tspan>' if tail else name


def _nice_ticks(vmax, n=4):
    raw = vmax / n
    mag = 10 ** np.floor(np.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=raw)
    return np.arange(0, vmax + 1e-9, step)


class DispersionView:
    def __init__(self, container_id):
        self.box = document.getElementById(container_id)
        self.legend = document.createElement("div")
        self.legend.className = "legend"
        self.box.parentNode.insertBefore(self.legend, self.box)
        self.tooltip = document.createElement("div")
        self.tooltip.className = "tooltip"
        self.tooltip.style.display = "none"
        self.box.appendChild(self.tooltip)
        self.data = None
        self.on_hover = None
        self.on_select = None      # on_select(idx, j): clic/tocco su un punto -> modo animato
        self.on_leave = None
        self.sel = None            # (idx, j) del modo selezionato
        self._down = create_proxy(self._on_down)
        self._move = create_proxy(self._on_move)
        self._leave = create_proxy(self._on_leave)

    def render(self, data):
        self.data = data
        self.tooltip.style.display = "none"      # il tooltip apparteneva al grafico precedente
        series = data["series"]
        direct = len(series) <= 4
        # legenda solo se le etichette dirette non bastano
        self.legend.innerHTML = "" if direct else "".join(
            f'<span><i class="sw" style="background:var(--series-{s["slot"]})"></i>{html_name(s["name"])}</span>'
            for s in sorted(series, key=lambda s: s["slot"]))
        self.legend.style.display = "none" if direct else "flex"

        w = max(self.box.clientWidth, 260)
        h = max(self.box.clientHeight, 200)
        self.w, self.h = w, h
        pad_r = 72 if direct else 14
        pad = dict(l=44, r=pad_r, t=26, b=38)
        self.pad = pad
        x = data["x"]
        xmin, xmax = float(x[0]), float(x[-1])
        ymax_data = max(float(np.nanmax(s["omega"])) for s in series)
        ref = data.get("reference")
        if ref is not None:
            ymax_data = max(ymax_data, float(np.nanmax(ref[0])))
        ticks = _nice_ticks(ymax_data * 1.05)
        ymax = max(ticks[-1], ymax_data * 1.05)
        x0, x1 = pad["l"], w - pad["r"]
        y0, y1 = h - pad["b"], pad["t"]
        self.sx = lambda v: x0 + (v - xmin) / (xmax - xmin) * (x1 - x0)
        self.sy = lambda v: y0 + v / ymax * (y1 - y0)
        self.xinv = lambda px: xmin + (px - x0) / (x1 - x0) * (xmax - xmin)
        sx, sy = self.sx, self.sy

        parts = [f'<svg xmlns="{SVG_NS}" viewBox="0 0 {w} {h}" role="img" '
                 f'aria-label="Relazione di dispersione lungo il percorso nella zona di Brillouin">']
        parts.append('<g class="grid">')
        for t in ticks:
            parts.append(f'<line x1="{x0}" x2="{x1}" y1="{sy(t):.1f}" y2="{sy(t):.1f}"/>')
        parts.append("</g>")
        for t in ticks:
            parts.append(f'<text class="tick" x="{x0 - 6}" y="{sy(t) + 4:.1f}" text-anchor="end">{t:g}</text>')
        if data.get("gap"):
            lo, hi = data["gap"]
            parts.append(f'<rect class="gap-band" x="{x0}" width="{x1 - x0}" y="{sy(hi):.1f}" height="{sy(lo) - sy(hi):.1f}"/>')
            parts.append(f'<text class="gap-text" x="{(x0 + x1) / 2 + 6:.1f}" y="{(sy(lo) + sy(hi)) / 2 + 4:.1f}">gap</text>')
        # assi e linee verticali sui punti di alta simmetria
        parts.append('<g class="axis">')
        parts.append(f'<line x1="{x0}" x2="{x1}" y1="{y0}" y2="{y0}"/>')
        for xt, _ in data["ticks"]:
            parts.append(f'<line x1="{sx(xt):.1f}" x2="{sx(xt):.1f}" y1="{y0}" y2="{y1}"/>')
        parts.append("</g>")
        for xt, lab in data["ticks"]:
            parts.append(f'<text class="tick" x="{sx(xt):.1f}" y="{y0 + 16}" text-anchor="middle">{svg_name(lab)}</text>')
        parts.append(f'<text class="axis-title" x="{(x0 + x1) / 2:.1f}" y="{h - 4}" text-anchor="middle">{data["x_title"]}</text>')
        parts.append(f'<text class="axis-title" x="{x0}" y="{y1 - 12}">{data["y_label"]}</text>')
        # rami: una polilinea per segmento (non si uniscono punti di segmenti diversi)
        def polylines(w, cls):
            for i0, i1 in data["segments"]:
                for r0, r1 in _runs(np.isfinite(w[i0:i1 + 1])):
                    pts = " ".join(f"{sx(x[i]):.1f},{sy(w[i]):.1f}" for i in range(i0 + r0, i0 + r1 + 1))
                    parts.append(f'<polyline class="{cls}" points="{pts}"/>')
        if ref is not None:
            polylines(ref[0], "reference")
            last = np.where(np.isfinite(ref[0]))[0][-1]
            parts.append(f'<text class="ref-label" x="{sx(x[last]) - 4:.1f}" y="{sy(ref[0][last]) - 8:.1f}" '
                         f'text-anchor="end">{ref[1]}</text>')
        for s in sorted(series, key=lambda s: -s["slot"]):      # slot 1 disegnato per ultimo, sopra
            polylines(s["omega"], f'series series-{s["slot"]}')
        if direct:
            labels = []
            for s in series:
                last = np.where(np.isfinite(s["omega"]))[0][-1]
                if last == len(x) - 1:
                    labels.append([sy(s["omega"][last]), s["name"]])
                else:   # il ramo finisce prima del bordo: etichetta accanto alla sua fine
                    parts.append(f'<text class="label" x="{sx(x[last]) + 6:.1f}" y="{sy(s["omega"][last]) + 14:.1f}">'
                                 f'{svg_name(s["name"])}</text>')
            labels.sort()
            for j in range(1, len(labels)):
                if labels[j][0] - labels[j - 1][0] < 17:
                    labels[j][0] = labels[j - 1][0] + 17
            for yy, name in labels:
                parts.append(f'<text class="label" x="{x1 + 6}" y="{yy + 4:.1f}">{svg_name(name)}</text>')
        num = data.get("numeric")
        if num is not None:
            xn, omn = num
            for j, s in enumerate(series):
                for xx, v in zip(xn, omn[:, j]):
                    if not np.isfinite(v):
                        continue
                    parts.append(f'<circle class="dot dot-{s["slot"]} num" cx="{sx(xx):.1f}" cy="{sy(v):.1f}" r="4"/>')
        # livello hover
        parts.append(f'<line class="crosshair" id="xh" x1="0" x2="0" y1="{y0}" y2="{y1}" visibility="hidden"/>')
        for j, s in enumerate(series):
            parts.append(f'<circle class="dot dot-{s["slot"]}" id="hd{j}" r="5" visibility="hidden"/>')
        parts.append('<circle id="selring" class="sel-ring" r="8" visibility="hidden"/>')
        parts.append(f'<rect id="hit" x="{x0}" y="{y1}" width="{x1 - x0}" height="{y0 - y1}" fill="transparent"/>')
        parts.append("</svg>")

        old = self.box.querySelector("svg")
        if old:
            old.remove()
        self.box.insertAdjacentHTML("afterbegin", "".join(parts))
        hit = self.box.querySelector("#hit")
        hit.addEventListener("pointermove", self._move)
        hit.addEventListener("pointerdown", self._down)
        hit.addEventListener("pointerleave", self._leave)
        self._draw_sel()

    def set_selection(self, idx, j):
        self.sel = (idx, j)
        self._draw_sel()

    def _draw_sel(self):
        ring = self.box.querySelector("#selring")
        if ring is None or self.sel is None:
            return
        idx, j = self.sel
        if j >= len(self.data["series"]) or idx >= len(self.data["x"]):
            ring.setAttribute("visibility", "hidden")     # selezione del materiale precedente
            return
        w = self.data["series"][j]["omega"][idx]
        if not np.isfinite(w):
            ring.setAttribute("visibility", "hidden")
            return
        ring.setAttribute("cx", f"{self.sx(self.data['x'][idx]):.1f}")
        ring.setAttribute("cy", f"{self.sy(w):.1f}")
        ring.setAttribute("visibility", "visible")

    def _on_down(self, ev):
        """Clic o tocco: sceglie il punto e il ramo piu' vicino in verticale al cursore."""
        self._on_move(ev)
        d = self.data
        rect = self.box.getBoundingClientRect()
        idx = int(np.argmin(np.abs(d["x"] - self.xinv(ev.clientX - rect.left))))
        y = ev.clientY - rect.top
        dist = [abs(self.sy(s["omega"][idx]) - y) if np.isfinite(s["omega"][idx]) else np.inf
                for s in d["series"]]
        j = int(np.argmin(dist))
        self.set_selection(idx, j)
        if self.on_select is not None:
            self.on_select(idx, j)

    def _on_move(self, ev):
        d = self.data
        rect = self.box.getBoundingClientRect()
        xv = self.xinv(ev.clientX - rect.left)
        idx = int(np.argmin(np.abs(d["x"] - xv)))
        xpx = self.sx(d["x"][idx])
        xh = self.box.querySelector("#xh")
        xh.setAttribute("x1", f"{xpx:.1f}")
        xh.setAttribute("x2", f"{xpx:.1f}")
        xh.setAttribute("visibility", "visible")
        rows = [d["header"](idx)]
        order = sorted(range(len(d["series"])), key=lambda j: -np.nan_to_num(d["series"][j]["omega"][idx], nan=-1))
        for j in order:
            s = d["series"][j]
            dot = self.box.querySelector(f"#hd{j}")
            if not np.isfinite(s["omega"][idx]):
                dot.setAttribute("visibility", "hidden")
                continue
            dot.setAttribute("cx", f"{xpx:.1f}")
            dot.setAttribute("cy", f"{self.sy(s['omega'][idx]):.1f}")
            dot.setAttribute("visibility", "visible")
            rows.append(f'<span class="sw" style="background:var(--series-{s["slot"]})"></span>'
                        f'{html_name(s["name"])}: {d.get("y_sym", "ω")} = {s["omega"][idx]:.3f}{d.get("y_unit", "")}, v<sub>g</sub> = {s["vg"][idx]:+.3f}{d.get("vg_unit", "")}')
        self.tooltip.innerHTML = "<br>".join(rows)
        self.tooltip.style.display = "block"
        tw = self.tooltip.offsetWidth
        left = xpx + 12 if xpx + 12 + tw < self.w else xpx - 12 - tw
        self.tooltip.style.left = f"{max(left, 0):.0f}px"
        self.tooltip.style.top = f"{self.pad['t'] + 4}px"
        if self.on_hover is not None:
            self.on_hover(idx)

    def _on_leave(self, ev):
        self.tooltip.style.display = "none"
        for el in self.box.querySelectorAll('#xh, circle[id^="hd"]'):
            el.setAttribute("visibility", "hidden")
        if self.on_leave is not None:
            self.on_leave()
