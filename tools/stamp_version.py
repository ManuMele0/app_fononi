"""Timbro di versione per la pubblicazione su GitHub Pages.

Problema: GitHub Pages fa conservare i file al browser per ~10 minuti. Dopo un aggiornamento un
visitatore potrebbe ricevere il nuovo main.py insieme a un vecchio dynamics.py rimasto in cache:
un sito "mezzo aggiornato" che si rompe in modo imprevedibile.
Soluzione: ogni file locale e' richiesto con '?v=<impronta>', dove l'impronta e' calcolata dal
contenuto di TUTTI i file del sito. Se cambia anche un solo byte cambiano tutti gli indirizzi, e il
browser li riscarica tutti insieme; se nulla cambia, la cache resta valida.

Uso (prima di ogni pubblicazione):  py -3 tools/stamp_version.py
"""
import hashlib
import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
TOML = DOCS / "pyscript.toml"
HTML = DOCS / "index.html"
V = re.compile(r"\?v=[0-9a-f]+")


def _strip(text):
    """Toglie i timbri (indirizzi e meta app-version): l'impronta dipende solo dal contenuto vero."""
    text = V.sub("", text.replace("\r\n", "\n"))           # fine riga Windows/Unix indifferente
    return re.sub(r'(<meta name="app-version" content=")[^"]*(")', r"\1\2", text)


def fingerprint():
    """Impronta del contenuto del sito, indipendente dai timbri gia' presenti (idempotente)."""
    h = hashlib.sha256()
    for p in sorted(DOCS.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            data = p.read_bytes()
            if p.suffix in (".html", ".toml", ".webmanifest"):
                data = _strip(data.decode("utf-8")).encode("utf-8")
            h.update(p.relative_to(DOCS).as_posix().encode())
            h.update(data)
    return h.hexdigest()[:10]


def stamp_toml(text, v):
    # "./physics/x.py" = "physics/x.py"  ->  "./physics/x.py?v=..." = "physics/x.py"
    return re.sub(r'^"(\./[^"?]+)(?:\?v=[0-9a-f]+)?"(\s*=)', rf'"\1?v={v}"\2', text, flags=re.M)


def stamp_html(text, v):
    # solo gli indirizzi locali ("./..."), non le librerie esterne (pyscript.net)
    text = re.sub(r'((?:href|src|config)="\./[^"?]+)(?:\?v=[0-9a-f]+)?"', rf'\1?v={v}"', text)
    return re.sub(r'(<meta name="app-version" content=")[^"]*(")', rf"\g<1>{v}\2", text)


def main():
    v = fingerprint()
    TOML.write_text(stamp_toml(TOML.read_text(encoding="utf-8"), v), encoding="utf-8", newline="\n")
    HTML.write_text(stamp_html(HTML.read_text(encoding="utf-8"), v), encoding="utf-8", newline="\n")
    print("versione", v)
    return v


if __name__ == "__main__":
    main()
