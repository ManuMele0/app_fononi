"""Vista dello spazio reale: atomi che oscillano secondo il modo scelto (q, ramo).

Ogni fotogramma: posizioni = equilibrio + Re[U e^{-i phase}] (physics.motion), poi un'unica
stringa SVG inserita nella pagina (una sola chiamata a JavaScript per fotogramma: veloce).
- 1D: fila di atomi + sotto il grafico dello spostamento u (disegnato in verticale);
- 2D: piano con legami tra primi vicini e posizioni di equilibrio (puntini);
- 3D: blocco di celle convenzionali in proiezione ortografica, ruotabile; profondita' resa con
      dimensione e opacita'.
Scelte DataViz: atomi e legami neutri (sono il contesto); il colore del ramo compare solo nella
targhetta del modo, cosi' resta l'identita' del ramo come nel grafico di dispersione.
"""
import numpy as np
from pyodide.ffi import create_proxy
from pyscript import document, window

from physics import motion

SVG_NS = "http://www.w3.org/2000/svg"


class RealView:
    def __init__(self, container_id):
        self.box = document.getElementById(container_id)
        self.svg = None
        self.crystal = None
        self.U = None
        self.amp = 0.18          # spostamento massimo / distanza tra primi vicini
        self.speed = 1.0
        self.paused = False
        self.phase = 0.0
        self.t_last = None
        self.period = 2.0        # secondi per un periodo a velocita' 1
        self.phi, self.theta = -1.25, 0.45
        self._drag = None
        self._frame = create_proxy(self._on_frame)
        self.box.addEventListener("pointerdown", create_proxy(self._on_down))
        self.box.addEventListener("pointermove", create_proxy(self._on_move))
        self.box.addEventListener("pointerup", create_proxy(self._on_up))
        self.box.addEventListener("pointercancel", create_proxy(self._on_up))
        window.requestAnimationFrame(self._frame)

    # --------------------------------------------------------------- struttura
    def set_structure(self, crystal, unit, n_target):
        """Costruisce il blocco di atomi (da rifare se cambia materiale, M/m o forma del pannello)."""
        self.crystal = crystal
        w = max(self.box.clientWidth, 220)
        h = max(self.box.clientHeight, 160)
        self.w, self.h = w, h
        d = crystal.dim
        aspect = None
        if d == 2:
            aspect = w / h
        box = motion.box_for(crystal, n_target, aspect=aspect, unit=unit)
        pos, alpha = motion.lattice_block(crystal, box)
        pos = pos - box / 2                       # blocco centrato nell'origine
        self.pos, self.alpha, self.boxlen = pos, alpha, box
        self.bonds, self.dmin = motion.nearest_bonds(pos)
        masses = crystal.masses[alpha]
        levels = sorted(set(np.round(crystal.masses, 6)), reverse=True)
        self.species = np.array([levels.index(round(m, 6)) for m in masses])
        self.radius = np.where(self.species == 0, 1.0, 0.8) if len(levels) > 1 else np.ones(len(pos))
        self.U = None
        self._fit()

    def _fit(self):
        w, h, d = self.w, self.h, self.crystal.dim
        if d == 1:
            L = self.boxlen[0]
            self.scale = (w - 40) / L
            self.r0 = min(0.22 * self.dmin * self.scale, 14)
        elif d == 2:
            self.scale = min((w - 30) / self.boxlen[0], (h - 70) / self.boxlen[1])   # spazio sotto per la freccia q
            self.r0 = min(0.2 * self.dmin * self.scale, 12)
        else:
            diag = np.linalg.norm(self.boxlen)
            self.scale = min(w, h - 50) * 0.95 / diag
            self.r0 = min(0.2 * self.dmin * self.scale, 10)

    def resize(self):
        if self.crystal is not None:
            self.w = max(self.box.clientWidth, 220)
            self.h = max(self.box.clientHeight, 160)
            self._fit()

    # --------------------------------------------------------------------- modo
    def set_mode(self, q, vec):
        U = motion.mode_amplitudes(self.crystal, self.pos, self.alpha, q, vec)
        self.Uunit = motion.normalise(U, 1.0)          # spostamento massimo = 1 (poi * amp * dmin)
        self.q = np.asarray(q, float)
        self.U = self.Uunit

    # ---------------------------------------------------------------- disegno
    def _camera(self):
        f, t = self.phi, self.theta
        d = np.array([np.cos(t) * np.cos(f), np.cos(t) * np.sin(f), np.sin(t)])
        right = np.array([-np.sin(f), np.cos(f), 0.0])
        up = np.array([-np.sin(t) * np.cos(f), -np.sin(t) * np.sin(f), np.cos(t)])
        return d, right, up

    def _svg(self):
        d = self.crystal.dim
        w, h, s = self.w, self.h, self.scale
        A = self.amp * self.dmin
        P = motion.displaced(self.pos, self.U * A, self.phase) if self.U is not None else self.pos
        out = [f'<svg xmlns="{SVG_NS}" viewBox="0 0 {w} {h}" role="img" '
               f'aria-label="Animazione degli atomi nello spazio reale">']
        if d == 1:
            out += self._draw_1d(P, A)
        elif d == 2:
            cx, cy = w / 2, h / 2 - 18
            xy = np.column_stack([cx + s * P[:, 0], cy - s * P[:, 1]])
            eq = np.column_stack([cx + s * self.pos[:, 0], cy - s * self.pos[:, 1]])
            out += self._bonds(xy)
            out += [f'<circle class="eq" cx="{x:.1f}" cy="{y:.1f}" r="1.6"/>' for x, y in eq]
            out += [f'<circle class="atom s{k}" cx="{x:.1f}" cy="{y:.1f}" r="{self.r0 * rr:.1f}"/>'
                    for (x, y), k, rr in zip(xy, self.species, self.radius)]
            out += self._q_arrow(np.array([self.q[0], -self.q[1]]) if self.U is not None else None)
        else:
            dv, right, up = self._camera()
            cx, cy = w / 2, h / 2 - 18
            xy = np.column_stack([cx + s * (P @ right), cy - s * (P @ up)])
            depth = P @ dv
            dn = (depth - depth.min()) / max(np.ptp(depth), 1e-9)          # 0 dietro, 1 davanti
            out += self._bonds(xy)
            for j in np.argsort(depth):
                rr = self.r0 * self.radius[j] * (0.75 + 0.35 * dn[j])
                out.append(f'<circle class="atom s{self.species[j]}" cx="{xy[j, 0]:.1f}" cy="{xy[j, 1]:.1f}" '
                           f'r="{rr:.1f}" opacity="{0.45 + 0.55 * dn[j]:.2f}"/>')
            if self.U is not None:
                out += self._q_arrow(np.array([self.q @ right, -(self.q @ up)]))
        out.append("</svg>")
        return "".join(out)

    def _bonds(self, xy):
        b = self.bonds
        return [f'<line class="bond" x1="{xy[i, 0]:.1f}" y1="{xy[i, 1]:.1f}" x2="{xy[j, 0]:.1f}" '
                f'y2="{xy[j, 1]:.1f}"/>' for i, j in b]

    def _q_arrow(self, qv):
        if qv is None or np.linalg.norm(qv) < 1e-9:
            return [f'<text class="tick" x="12" y="{self.h - 12}">q = 0: tutte le celle in fase</text>']
        u = qv / np.linalg.norm(qv)
        x0, y0, L = 34, self.h - 34, 24
        return [f'<line class="qvec" x1="{x0 - L * u[0]:.1f}" y1="{y0 - L * u[1]:.1f}" x2="{x0 + L * u[0]:.1f}" '
                f'y2="{y0 + L * u[1]:.1f}" marker-end="url(#arr-r)"/>',
                f'<defs><marker id="arr-r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                f'orient="auto"><path d="M0,0 L10,5 L0,10 z" class="arrow-head"/></marker></defs>',
                f'<text class="tick" x="{x0 + 30:.1f}" y="{y0 + 4:.1f}">q (direzione dell\'onda)</text>']

    def _draw_1d(self, P, A):
        w, h, s = self.w, self.h, self.scale
        cx = w / 2
        y_atoms = h * 0.30
        y_plot = h * 0.70
        gain = (h * 0.18) / max(A, 1e-12)              # spostamento disegnato in verticale
        x_eq = cx + s * self.pos[:, 0]
        x_now = cx + s * P[:, 0]
        u = (P[:, 0] - self.pos[:, 0])
        out = [f'<line class="bond" x1="{x_now.min():.1f}" x2="{x_now.max():.1f}" y1="{y_atoms:.1f}" y2="{y_atoms:.1f}"/>']
        out += [f'<circle class="eq" cx="{x:.1f}" cy="{y_atoms + self.r0 + 6:.1f}" r="1.6"/>' for x in x_eq]
        out += [f'<circle class="atom s{k}" cx="{x:.1f}" cy="{y_atoms:.1f}" r="{self.r0 * rr:.1f}"/>'
                for x, k, rr in zip(x_now, self.species, self.radius)]
        # grafico u_n(x_n): stessa ascissa degli atomi, spostamento in verticale
        out.append(f'<line class="axis-line" x1="20" x2="{w - 20}" y1="{y_plot:.1f}" y2="{y_plot:.1f}"/>')
        out.append(f'<text class="tick" x="20" y="{y_plot - h * 0.2:.1f}">spostamento u (disegnato in verticale)</text>')
        for k in sorted(set(self.species)):
            sel = self.species == k
            order = np.argsort(x_eq[sel])
            pts = " ".join(f"{x:.1f},{y_plot - gain * v:.1f}" for x, v in zip(x_eq[sel][order], u[sel][order]))
            out.append(f'<polyline class="uline s{k}" points="{pts}"/>')
        out += [f'<circle class="udot s{k}" cx="{x:.1f}" cy="{y_plot - gain * v:.1f}" r="3"/>'
                for x, v, k in zip(x_eq, u, self.species)]
        if self.U is not None and abs(self.q[0]) > 1e-9:
            dirn = "→" if self.q[0] > 0 else "←"
            out.append(f'<text class="tick" x="{w - 20}" y="{y_atoms - self.r0 - 10:.1f}" text-anchor="end">'
                       f'l\'onda si propaga {dirn}</text>')
        return out

    # ------------------------------------------------------------ animazione
    def _on_frame(self, ts):
        try:
            if self.crystal is not None and self.box.offsetParent is not None and not document.hidden:
                if self.t_last is not None and not self.paused:
                    dt = min((ts - self.t_last) / 1000.0, 0.1)
                    self.phase = (self.phase + 2 * np.pi * self.speed * dt / self.period) % (2 * np.pi)
                self.t_last = ts
                self.box.innerHTML = self._svg()
        finally:
            window.requestAnimationFrame(self._frame)

    def _on_down(self, ev):
        if self.crystal is None or self.crystal.dim != 3:
            return
        self._drag = (ev.clientX, ev.clientY, self.phi, self.theta)
        self.box.setPointerCapture(ev.pointerId)

    def _on_move(self, ev):
        if self._drag is None:
            return
        x0, y0, f0, t0 = self._drag
        self.phi = f0 - (ev.clientX - x0) * 0.01
        self.theta = float(np.clip(t0 + (ev.clientY - y0) * 0.01, -1.45, 1.45))

    def _on_up(self, ev):
        self._drag = None
