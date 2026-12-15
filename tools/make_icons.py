"""Genera le icone dell'app (PWA, schermata Home di Android/iOS, scheda del browser).

Disegno: una fila di atomi spostati da un'onda (il "fonone") e la sinusoide dello spostamento,
gli stessi elementi visivi della vista dello spazio reale.
Uso:  py -3 tools/make_icons.py      -> docs/icons/*.png
"""
import math
from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parents[1] / "docs" / "icons"
BG = (25, 25, 25)
INK = (239, 239, 239)
BLUE = (51, 140, 237)


def draw(size, safe=1.0):
    """safe < 1: disegno ristretto al cerchio centrale (icone 'maskable' di Android)."""
    S = 4 * size                                    # disegno a risoluzione 4x, poi riduzione (bordi lisci)
    im = Image.new("RGB", (S, S), BG)
    d = ImageDraw.Draw(im)
    m = S * (1 - 0.78 * safe) / 2                   # margine
    x0, x1 = m, S - m
    yc = S / 2
    amp = 0.13 * S * safe
    yw = yc - 0.09 * S * safe                      # sinusoide (spostamento) in alto
    ya = yc + 0.2 * S * safe                       # fila di atomi in basso
    w = 0.035 * S * safe
    for t in range(401):                            # linea fatta di dischi: spessore uniforme, senza giunzioni
        f = t / 400
        x, y = x0 + (x1 - x0) * f, yw - amp * math.sin(2 * math.pi * f)
        d.ellipse([x - w / 2, y - w / 2, x + w / 2, y + w / 2], fill=BLUE)
    n = 8
    r = 0.032 * S * safe
    for i in range(n):
        f = i / (n - 1)
        x = x0 + (x1 - x0) * f + 0.04 * S * safe * math.sin(2 * math.pi * f)   # spostamento longitudinale
        d.ellipse([x - r, ya - r, x + r, ya + r], fill=INK)
    return im.resize((size, size), Image.LANCZOS)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    draw(192).save(OUT / "icon-192.png")
    draw(512).save(OUT / "icon-512.png")
    draw(512, safe=0.75).save(OUT / "icon-maskable-512.png")
    draw(180).save(OUT / "apple-touch-icon.png")    # iOS: "Aggiungi a Home"
    draw(32).save(OUT / "favicon-32.png")
    print("icone scritte in", OUT)


if __name__ == "__main__":
    main()
