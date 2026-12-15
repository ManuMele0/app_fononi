"""Fase 8: il sito pubblicato e' completo e coerente (file elencati, timbri di versione)."""
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
sys.path.insert(0, str(ROOT / "tools"))

import stamp_version as sv  # noqa: E402


def _toml():
    return tomllib.loads((DOCS / "pyscript.toml").read_text(encoding="utf-8"))


def test_every_module_and_dataset_is_shipped():
    """Ogni modulo Python e ogni JSON deve essere in pyscript.toml, altrimenti nel browser manca."""
    dest = set(_toml()["files"].values())
    needed = {p.relative_to(DOCS).as_posix() for p in DOCS.rglob("*.py")
              if p.name not in ("main.py", "__init__.py") and "__pycache__" not in p.parts}
    needed |= {p.relative_to(DOCS).as_posix() for p in (DOCS / "data").glob("*.json")}
    assert needed <= dest, needed - dest


def test_toml_sources_exist():
    for src in _toml()["files"]:
        assert (DOCS / src.split("?")[0]).is_file(), src


def test_html_local_refs_exist():
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    refs = re.findall(r'(?:href|src|config)="\./([^"?]+)', html)
    assert "manifest.webmanifest" in refs and "app/main.py" in refs
    for r in refs:
        assert (DOCS / r).is_file(), r


def test_manifest_icons_exist():
    import json
    man = json.loads((DOCS / "manifest.webmanifest").read_text(encoding="utf-8"))
    sizes = {i["sizes"] for i in man["icons"]}
    assert {"192x192", "512x512"} <= sizes                 # minimo richiesto da Android per l'installazione
    for i in man["icons"]:
        assert (DOCS / i["src"]).is_file()


def test_stamp_rewrites_only_local_urls_and_is_idempotent():
    html = ('<link href="./style.css"><script src="https://pyscript.net/core.js"></script>'
            '<script type="py" src="./app/main.py" config="./pyscript.toml"></script>'
            '<meta name="app-version" content="">')
    once = sv.stamp_html(html, "abc123")
    assert 'href="./style.css?v=abc123"' in once and 'config="./pyscript.toml?v=abc123"' in once
    assert "core.js?v" not in once
    assert 'content="abc123"' in once
    assert sv.stamp_html(once, "abc123") == once
    assert "?v=ff00" in sv.stamp_html(once, "ff00") and "abc123" not in sv.stamp_html(once, "ff00")
    toml = '"./physics/x.py" = "physics/x.py"\n'
    t1 = sv.stamp_toml(toml, "abc123")
    assert t1 == '"./physics/x.py?v=abc123" = "physics/x.py"\n'
    assert sv.stamp_toml(t1, "abc123") == t1


def test_fingerprint_ignores_existing_stamps():
    """Rieseguire il timbro senza modifiche non deve cambiare la versione: cio' che il timbro
    scrive (indirizzi e meta) sparisce dopo _strip."""
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    toml = (DOCS / "pyscript.toml").read_text(encoding="utf-8")
    for v in ("abc123", "ff00ee"):
        assert sv._strip(sv.stamp_html(html, v)) == sv._strip(html)
        assert sv._strip(sv.stamp_toml(toml, v)) == sv._strip(toml)


def test_published_site_is_stamped_with_current_fingerprint():
    """Promemoria prima di pubblicare: se fallisce, eseguire  py -3 tools/stamp_version.py"""
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    assert f'content="{sv.fingerprint()}"' in html


def test_line_endings_do_not_change_version():
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    assert sv._strip(html.replace("\n", "\r\n")) == sv._strip(html)


def test_menu_values_unique_and_known():
    """Ogni voce del menu ha un valore unico (un doppione sovrascriverebbe un modello)."""
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    sel = html[html.index('<select id="material">'):html.index("</select>")]
    vals = re.findall(r'<option value="([^"]+)"', sel)
    assert len(vals) == len(set(vals)), vals
    sys.path.insert(0, str(DOCS))
    from physics import bravais
    assert not set(bravais.SPECS) & {"square", "rect", "tri", "checker", "honey", "kagome", "sc", "bcc",
                                     "fcc", "hcp", "cscl", "diam", "mono", "di", "Si", "Ar", "Cr", "Ti"}


def test_no_shipped_file_starts_with_underscore():
    """GitHub Pages (Jekyll) ignora i file che iniziano con '_' se manca .nojekyll, che si perde
    facilmente caricando i file dal sito di GitHub: il browser non deve averne bisogno.
    (physics/ e app/ funzionano come pacchetti anche senza __init__.py.)"""
    for src in _toml()["files"]:
        assert not any(part.startswith("_") for part in src.split("?")[0].split("/")), src
