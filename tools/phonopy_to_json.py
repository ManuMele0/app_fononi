"""Converte i dati phonopy in JSON per l'app (si esegue offline, sul PC, NON nel browser).

Uso:  py -3 -I tools/phonopy_to_json.py [nome ...]      (senza nomi: tutti i materiali)

Per ogni materiale:
1. phonopy legge struttura, spostamenti e forze (DFT o potenziale) e costruisce le costanti di
   forza Phi(l alpha, l' beta) nella supercella, simmetrizzate (regola di somma acustica);
2. ogni coppia (atomo alpha della cella primitiva, atomo j della supercella) diventa una "molla
   generalizzata" Phi 3x3 con il vettore d = r_j - r_alpha (convenzione delle posizioni atomiche,
   come nel nostro risolutore). Se j ha piu' immagini alla stessa distanza minima
   (bordo della supercella), Phi si divide in parti uguali tra le immagini: e' la stessa regola
   di phonopy, cosi' le frequenze coincidono esattamente con le sue;
3. i punti di alta simmetria sono scritti in coordinate cartesiane e controllati: devono stare
   sul bordo della zona di Brillouin costruita con Wigner-Seitz.

Unita' nel JSON: lunghezze in angstrom, masse in u (AMU), Phi in eV/angstrom^2.
Con queste unita' sqrt(autovalore) * freq_factor = frequenza nu in THz.
"""
import json
import sys
from pathlib import Path

import numpy as np
import phonopy
from phonopy.interface.calculator import get_calc_dataset

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "docs" / "data"
sys.path.insert(0, str(ROOT / "docs"))
from physics import bz  # noqa: E402

PI2 = 2 * np.pi


def _fcc_points(a):
    s = PI2 / a
    return {"Γ": [0, 0, 0], "X": [s, 0, 0], "W": [s, s / 2, 0], "K": [0.75 * s, 0.75 * s, 0],
            "L": [s / 2, s / 2, s / 2]}


def _bcc_points(a):
    s = PI2 / a
    return {"Γ": [0, 0, 0], "H": [0, s, 0], "N": [s / 2, s / 2, 0], "P": [s / 2, s / 2, s / 2]}


def _hcp_points(a, c):
    s, t = PI2 / a, np.pi / c
    M = [s / 2, s / (2 * np.sqrt(3)), 0]
    K = [s / 3, s / np.sqrt(3), 0]
    return {"Γ": [0, 0, 0], "M": M, "K": K, "A": [0, 0, t], "L": [M[0], M[1], t], "H": [K[0], K[1], t]}


def load_si():
    d = RAW / "Si"
    ph = phonopy.load(d / "phonopy_disp.yaml", produce_fc=False, log_level=0)
    n = len(ph.supercell)
    ph.forces = get_calc_dataset("vasp", n, [d / "vasprun.xml"], verbose=False)["forces"]
    return ph


def load_cr():
    d = RAW / "Cr"
    return phonopy.load(d / "phonopy_disp.yaml", force_sets_filename=d / "FORCE_SETS",
                        produce_fc=False, log_level=0)


def load_ti():
    d = RAW / "Ti"
    ph = phonopy.load(d / "phonopy_disp.yaml", produce_fc=False, log_level=0)
    n = len(ph.supercell)
    ph.forces = get_calc_dataset("lammps", n, [d / "lammps_forces_Ti.0"], verbose=False)["forces"]
    return ph


def load_ar():
    return phonopy.load(RAW / "Ar" / "phonopy_params.yaml", produce_fc=False, log_level=0)


MATERIALS = {
    "Ar": dict(load=load_ar, name="Argon (Ar)", structure="fcc, 1 atomo per cella",
               bonding="cristallo di van der Waals (gas nobile solido)",
               source="phonondb mp-23155 (A. Togo), DFT PBEsol, NIMS MDR ns064947h",
               lattice="fcc", path=["Γ", "X", "W", "K", "Γ", "L"]),
    "Si": dict(load=load_si, name="Silicio (Si)", structure="diamante, 2 atomi per cella",
               bonding="covalente", source="esempio ufficiale phonopy example/Si, DFT VASP",
               lattice="fcc", path=["Γ", "X", "W", "K", "Γ", "L"]),
    "Cr": dict(load=load_cr, name="Cromo (Cr)", structure="bcc, 1 atomo per cella",
               bonding="metallico", source="esempio ufficiale phonopy example/Cr, DFT VASP",
               lattice="bcc", path=["Γ", "H", "N", "Γ", "P", "H"]),
    "Ti": dict(load=load_ti, name="Titanio (Ti)", structure="hcp, 2 atomi per cella",
               bonding="metallico", source="esempio ufficiale phonopy example/Ti-lammps, "
               "potenziale interatomico (polymlp) con LAMMPS, non DFT",
               lattice="hcp", path=["Γ", "M", "K", "Γ", "A", "L", "H", "A"]),
}


def pairs_from_phonopy(ph):
    """Costanti di forza di phonopy -> lista di coppie (alpha, beta, d, Phi) per il nostro risolutore."""
    ph.produce_force_constants()
    ph.symmetrize_force_constants()
    fc = ph.force_constants                     # (N_super, N_super, 3, 3) oppure compatto (N_prim, N_super, 3, 3)
    prim, sc = ph.primitive, ph.supercell
    svecs, multi = prim.get_smallest_vectors()  # vettori in coordinate della cella primitiva
    p2s, s2p = prim.p2s_map, prim.s2p_map
    p2p = prim.p2p_map                          # indice supercella -> indice primitivo
    compact = fc.shape[0] != fc.shape[1]
    lat = prim.cell
    alpha, beta, dvec, phi = [], [], [], []
    for a_p, a_s in enumerate(p2s):
        row = a_p if compact else a_s
        for j in range(len(sc)):
            m, addr = multi[j, a_p]
            block = fc[row, j]
            if np.abs(block).max() < 1e-12:
                continue
            for k in range(m):
                alpha.append(a_p)
                beta.append(int(p2p[s2p[j]]))
                dvec.append(svecs[addr + k] @ lat)
                phi.append(block / m)
    return lat, prim.positions, prim.masses, prim.symbols, np.array(alpha), np.array(beta), \
        np.array(dvec), np.array(phi)


def convert(key):
    spec = MATERIALS[key]
    ph = spec["load"]()
    lat, pos, masses, symbols, alpha, beta, dvec, phi = pairs_from_phonopy(ph)
    lens = np.linalg.norm(lat, axis=1)
    if spec["lattice"] == "fcc":
        a = lens[0] * np.sqrt(2)
        points = _fcc_points(a)
    elif spec["lattice"] == "bcc":
        a = lens[0] * 2 / np.sqrt(3)
        points = _bcc_points(a)
    else:
        a, c = lens[0], lens[2]
        points = _hcp_points(a, c)
    recip = PI2 * np.linalg.inv(lat).T
    for name, q in points.items():
        q = np.array(q)
        ok = bz.on_bz_boundary(q, recip) if name != "Γ" else bz.inside_bz(q, recip)
        if not ok:
            raise RuntimeError(f"{key}: il punto {name} non sta sul bordo della BZ (orientazione?)")
    data = dict(
        key=key, name=spec["name"], structure=spec["structure"], bonding=spec["bonding"],
        source=spec["source"], lattice_type=spec["lattice"], a=float(a),
        freq_factor=float(ph.unit_conversion_factor if hasattr(ph, "unit_conversion_factor")
                          else 15.633302),
        units=dict(length="Å", mass="u", phi="eV/Å²", frequency="THz"),
        lattice=np.round(lat, 10).tolist(), positions=np.round(pos, 10).tolist(),
        masses=[float(m) for m in masses], symbols=list(symbols),
        alpha=alpha.tolist(), beta=beta.tolist(),
        dvec=np.round(dvec, 10).tolist(), phi=np.round(phi, 10).tolist(),
        points={k: np.round(v, 10).tolist() for k, v in points.items()}, path=spec["path"],
        phonopy_version=phonopy.__version__,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{key}.json"
    out.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{key}: {len(alpha)} coppie, {out.stat().st_size / 1024:.1f} KB -> {out.relative_to(ROOT)}")
    return ph, data


if __name__ == "__main__":
    for k in (sys.argv[1:] or list(MATERIALS)):
        convert(k)
