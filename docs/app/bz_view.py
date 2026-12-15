"""Vista dello spazio reciproco: prima zona di Brillouin, punti di alta simmetria, percorso, q.

Tutto in SVG generato da Python (nessuna libreria JavaScript):
- 1D: asse k con i punti G = n 2pi/a e la prima zona evidenziata (e la seconda in zona estesa);
- 2D: punti del reticolo reciproco, bisettori Gamma-G tratteggiati (costruzione di
      costruzione di Wigner-Seitz) e il poligono risultante;
- 3D: proiezione ortografica del poliedro, ruotabile trascinando; spigoli nascosti tratteggiati.

Scelte DataViz: la zona e il reticolo sono contesto -> colori neutri e recessivi; il percorso
e il vettore q sono il dato -> colore del testo, piu' spessi; etichette con alone del colore
della superficie per restare leggibili sopra le linee.
"""
import numpy as np
from pyodide.ffi import create_proxy
from app.dispersion_view import svg_name
from pyscript import document

SVG_NS = "http://www.w3.org/2000/svg"


def _pts(arr):
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in arr)


class BZView:
    def __init__(self, container_id):
        self.box = document.getElementById(container_id)
        self.scene = None
        self.q, self.folded = None, None
        self.phi, self.theta = -1.25, 0.62     # azimut ed elevazione della vista 3D
        self._drag = None
        self._press = None
        self.pick_q = None       # punti q selezionabili (stesso indice del grafico di dispersione)
        self.on_pick = None      # on_pick(idx): clic/tocco vicino al percorso
        self._down = create_proxy(self._on_down)
        self._move = create_proxy(self._on_move)
        self._up = create_proxy(self._on_up)
        # ascoltatori sul contenitore (non sull'SVG, che viene ricreato a ogni rotazione)
        self.box.addEventListener("pointerdown", self._down)
        self.box.addEventListener("pointermove", self._move)
        self.box.addEventListener("pointerup", self._up)
        self.box.addEventListener("pointercancel", self._up)

    # ------------------------------------------------------------ proiezione
    def _camera(self):
        f, t = self.phi, self.theta
        d = np.array([np.cos(t) * np.cos(f), np.cos(t) * np.sin(f), np.sin(t)])   # verso l'osservatore
        right = np.array([-np.sin(f), np.cos(f), 0.0])
        up = np.array([-np.sin(t) * np.cos(f), -np.sin(t) * np.sin(f), np.cos(t)])
        return d, right, up

    def _setup_projection(self, w, h):
        s = self.scene
        dim = s["dim"]
        if dim == 1:
            ext = s["b"] * 1.15
            scale = (w - 40) / (2 * ext)
            cx, cy = w / 2, h * 0.55
            self.proj = lambda v: np.column_stack([cx + scale * np.asarray(v, float).reshape(-1), np.full(np.size(v), cy)])
            return
        if dim == 2:
            ext = s["zoom_extent"] if w < 480 and "zoom_extent" in s else s["extent"]
            scale = min(w - 24, h - 24) / (2 * ext)
            cx, cy = w / 2, h / 2
            self.proj = lambda v: np.column_stack([cx + scale * np.asarray(v)[:, 0], cy - scale * np.asarray(v)[:, 1]])
            return
        _, right, up = self._camera()
        ext = s["extent"]
        scale = min(w - 24, h - 24) / (2 * ext)
        cx, cy = w / 2, h / 2
        self.proj = lambda v: np.column_stack([cx + scale * (np.asarray(v) @ right), cy - scale * (np.asarray(v) @ up)])

    # ---------------------------------------------------------------- render
    def render(self, scene=None):
        if scene is not None:
            self.scene = scene
            if self.q is not None and np.size(self.q) != scene["dim"]:
                self.q, self.folded = None, None     # q del materiale precedente: dimensione diversa
        s = self.scene
        if s is None:
            return
        w = max(self.box.clientWidth, 220)
        h = max(self.box.clientHeight, 160)
        self.w, self.h = w, h
        self._setup_projection(w, h)
        parts = [f'<svg xmlns="{SVG_NS}" viewBox="0 0 {w} {h}" role="img" '
                 f'aria-label="Prima zona di Brillouin e vettore d\'onda q">',
                 '<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
                 'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="arrow-head"/>'
                 '</marker></defs>']
        parts += {1: self._draw_1d, 2: self._draw_2d, 3: self._draw_3d}[s["dim"]]()
        parts.append('<line id="qvec" class="qvec" marker-end="url(#arr)" visibility="hidden"/>')
        parts.append('<line id="gvec" class="gvec" marker-end="url(#arr)" visibility="hidden"/>')
        parts.append('<circle id="qfold" class="qfold" r="5" visibility="hidden"/>')
        parts.append('<circle id="qmark" class="qmark" r="6" visibility="hidden"/>')
        parts.append('<text id="qlab" class="pt-label" visibility="hidden">q</text>')
        parts.append("</svg>")
        old = self.box.querySelector("svg")
        if old:
            old.remove()
        self.box.insertAdjacentHTML("afterbegin", "".join(parts))
        self.box.classList.toggle("rotatable", s["dim"] == 3)
        self.set_q(self.q, self.folded)

    def _labels(self, names_xy, dx=6, dy=-6):
        return [f'<text class="pt-label" x="{x + dx:.1f}" y="{y + dy:.1f}">{svg_name(n)}</text>' for n, (x, y) in names_xy]

    def _path_parts(self):
        s = self.scene
        out = []
        for i0, i1 in s["segments"]:
            out.append(f'<polyline class="bz-path" points="{_pts(self.proj(s["path"][i0:i1 + 1]))}"/>')
        names = list(s["points"].keys())
        xy = self.proj(np.array([s["points"][n] for n in names]))
        for (x, y) in xy:
            out.append(f'<circle class="bz-point" cx="{x:.1f}" cy="{y:.1f}" r="3.5"/>')
        out += self._labels(zip(names, xy))
        return out

    def _draw_1d(self):
        s = self.scene
        b = s["b"]
        P = lambda k: self.proj(np.array([k]))[0]
        out = []
        (xl, y), (xr, _) = P(-b / 2), P(b / 2)
        out.append(f'<rect class="bz-fill" x="{xl:.1f}" y="{y - 18:.1f}" width="{xr - xl:.1f}" height="36"/>')
        out.append(f'<text class="zone-text" x="{(xl + xr) / 2:.1f}" y="{y - 24:.1f}" text-anchor="middle">1ª zona</text>')
        if s.get("extended"):
            for lo, hi in ((-b, -b / 2), (b / 2, b)):
                (x0, _), (x1, _) = P(lo), P(hi)
                out.append(f'<rect class="bz-fill2" x="{x0:.1f}" y="{y - 18:.1f}" width="{x1 - x0:.1f}" height="36"/>')
                out.append(f'<text class="zone-text" x="{(x0 + x1) / 2:.1f}" y="{y - 24:.1f}" text-anchor="middle">2ª zona</text>')
        (x0, _), (x1, _) = P(-1.12 * b), P(1.12 * b)
        out.append(f'<line class="bz-edge" x1="{x0:.1f}" x2="{x1:.1f}" y1="{y:.1f}" y2="{y:.1f}"/>')
        for n in (-1, 0, 1):
            x, _ = P(n * b)
            out.append(f'<circle class="g-point" cx="{x:.1f}" cy="{y:.1f}" r="4"/>')
            lab = "Γ" if n == 0 else ("−2π/a" if n < 0 else "2π/a")
            out.append(f'<text class="tick" x="{x:.1f}" y="{y + 34:.1f}" text-anchor="middle">{lab}</text>')
        for sgn in (-1, 1):
            x, _ = P(sgn * b / 2)
            out.append(f'<line class="bz-edge" x1="{x:.1f}" x2="{x:.1f}" y1="{y - 18:.1f}" y2="{y + 18:.1f}"/>')
            out.append(f'<text class="tick" x="{x:.1f}" y="{y + 34:.1f}" text-anchor="middle">{"−π/a" if sgn < 0 else "π/a"}</text>')
        out.append(f'<text class="tick" x="{P(1.12 * b)[0]:.1f}" y="{y + 4:.1f}" text-anchor="end" dx="-2" dy="-8">k</text>')
        return out

    def _draw_2d(self):
        s = self.scene
        out = []
        ext = s["extent"]
        # bisettori dei G rilevanti (costruzione di Wigner-Seitz)
        for g in s["relevant"]:
            mid = g / 2
            t = np.array([-g[1], g[0]]) / np.linalg.norm(g)
            a, b = self.proj(np.array([mid - 2 * ext * t, mid + 2 * ext * t]))
            out.append(f'<line class="bisector" x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}"/>')
        out.append(f'<polygon class="bz-fill bz-edge" points="{_pts(self.proj(s["poly"]))}"/>')
        for x, y in self.proj(s["G"]):
            out.append(f'<circle class="g-point" cx="{x:.1f}" cy="{y:.1f}" r="3"/>')
        out += self._path_parts()
        return out

    def _draw_3d(self):
        s = self.scene
        poly = s["poly"]
        d, right, up = self._camera()
        V = self.proj(poly["vertices"])
        front = poly["normals"] @ d > 1e-9
        edge_front = {}
        for f_idx, f in enumerate(poly["faces"]):
            for a, b in zip(f, f[1:] + f[:1]):
                key = (min(a, b), max(a, b))
                edge_front[key] = edge_front.get(key, False) or bool(front[f_idx])
        out = []
        for f_idx, f in enumerate(poly["faces"]):
            if front[f_idx]:
                out.append(f'<polygon class="bz-face" points="{_pts(V[f])}"/>')
        for (a, b), vis in edge_front.items():
            cls = "bz-edge" if vis else "bz-edge hidden-edge"
            out.append(f'<line class="{cls}" x1="{V[a][0]:.1f}" y1="{V[a][1]:.1f}" x2="{V[b][0]:.1f}" y2="{V[b][1]:.1f}"/>')
        out += self._path_parts()
        # terna degli assi in basso a sinistra
        ox, oy, L = 26, self.h - 22, 16
        for vec, lab in ((np.eye(3)[0], "k<tspan baseline-shift=\"sub\" font-size=\"9\">x</tspan>"),
                         (np.eye(3)[1], "k<tspan baseline-shift=\"sub\" font-size=\"9\">y</tspan>"),
                         (np.eye(3)[2], "k<tspan baseline-shift=\"sub\" font-size=\"9\">z</tspan>")):
            ex, ey = ox + L * (vec @ right), oy - L * (vec @ up)
            out.append(f'<line class="triad" x1="{ox}" y1="{oy}" x2="{ex:.1f}" y2="{ey:.1f}"/>')
            out.append(f'<text class="tick" x="{ox + 1.6 * L * (vec @ right):.1f}" y="{oy - 1.6 * L * (vec @ up) + 4:.1f}" '
                       f'text-anchor="middle">{lab}</text>')
        return out

    # ------------------------------------------------------------------- q
    def set_q(self, q, folded=None):
        """q: vettore d'onda cartesiano (d,). folded: q riportato nella 1ª zona, se diverso."""
        self.q = q
        self.folded = folded
        svg = self.box.querySelector("svg")
        if svg is None:
            return
        ids = ("#qmark", "#qvec", "#qlab", "#qfold", "#gvec")
        if q is None:
            for i in ids:
                svg.querySelector(i).setAttribute("visibility", "hidden")
            return
        q = np.asarray(q, float).reshape(-1)
        (gx, gy), (qx, qy) = self.proj(np.vstack([np.zeros_like(q), q]))
        m = svg.querySelector("#qmark")
        m.setAttribute("cx", f"{qx:.1f}")
        m.setAttribute("cy", f"{qy:.1f}")
        v = svg.querySelector("#qvec")
        if np.hypot(qx - gx, qy - gy) > 10:
            # la freccia si ferma prima del marcatore
            ux, uy = (qx - gx), (qy - gy)
            n = np.hypot(ux, uy)
            for k, val in (("x1", gx), ("y1", gy), ("x2", qx - 7 * ux / n), ("y2", qy - 7 * uy / n)):
                v.setAttribute(k, f"{val:.1f}")
            v.setAttribute("visibility", "visible")
        else:
            v.setAttribute("visibility", "hidden")
        lab = svg.querySelector("#qlab")
        dy = -12
        lab.setAttribute("x", f"{qx + 8:.1f}")
        lab.setAttribute("y", f"{qy + dy:.1f}")
        for i in ("#qmark", "#qlab"):
            svg.querySelector(i).setAttribute("visibility", "visible")
        f, g = svg.querySelector("#qfold"), svg.querySelector("#gvec")
        if folded is not None:
            fx, fy = self.proj(np.asarray(folded, float).reshape(1, -1))[0]
            f.setAttribute("cx", f"{fx:.1f}")
            f.setAttribute("cy", f"{fy:.1f}")
            for k, val in (("x1", qx), ("y1", qy + 14), ("x2", fx), ("y2", fy + 14)):
                g.setAttribute(k, f"{val:.1f}")
            f.setAttribute("visibility", "visible")
            g.setAttribute("visibility", "visible")
        else:
            f.setAttribute("visibility", "hidden")
            g.setAttribute("visibility", "hidden")

    # ------------------------------------------------------------ rotazione
    def _on_down(self, ev):
        self._press = (ev.clientX, ev.clientY)
        if self.scene is None or self.scene["dim"] != 3:
            return
        self._drag = (ev.clientX, ev.clientY, self.phi, self.theta)
        self.box.setPointerCapture(ev.pointerId)

    def _on_move(self, ev):
        if self._drag is None:
            return
        x0, y0, f0, t0 = self._drag
        self.phi = f0 - (ev.clientX - x0) * 0.01
        self.theta = float(np.clip(t0 + (ev.clientY - y0) * 0.01, -1.45, 1.45))
        self.render()

    def _on_up(self, ev):
        self._drag = None
        press, self._press = self._press, None
        if press is None or ev.type != "pointerup":
            return
        if abs(ev.clientX - press[0]) + abs(ev.clientY - press[1]) > 6:
            return                                   # era una rotazione, non un clic
        self._pick(ev)

    def _pick(self, ev):
        """Clic vicino al percorso: sceglie il punto q piu' vicino (bersaglio largo 24 px, adatto al dito)."""
        if self.pick_q is None or self.on_pick is None:
            return
        rect = self.box.getBoundingClientRect()
        x, y = ev.clientX - rect.left, ev.clientY - rect.top
        xy = self.proj(np.asarray(self.pick_q, float))
        d = np.hypot(xy[:, 0] - x, xy[:, 1] - y)
        i = int(np.argmin(d))
        if d[i] <= 24:
            self.on_pick(i)
