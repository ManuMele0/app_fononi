# Fononi: spazio reale e reciproco

Web-app didattica sulle vibrazioni dei cristalli (fononi). Lo stesso modo normale si vede in tre
viste collegate:

- **Spazio reale** (vista principale): atomi che oscillano secondo il modo scelto;
- **Dispersione ω(q)** lungo un percorso tra i punti di alta simmetria;
- **Spazio reciproco**: prima zona di Brillouin, percorso e vettore q.

È scritta interamente in Python. Gira nel browser con [PyScript](https://pyscript.net)
(Pyodide e numpy), senza server di calcolo. Funziona su Windows, macOS, Linux, Android e iOS,
e si adatta da sola allo schermo: PC, tablet e telefono.

## Uso

| Azione | Effetto |
|---|---|
| Menu **Materiale** | 4 materiali reali, 2 catene 1D, 6 modelli 2D, 16 modelli 3D |
| Clic o tocco su un punto del grafico di dispersione | sceglie q e il ramo da animare |
| Clic o tocco sul percorso nella zona di Brillouin | cambia q e mantiene il ramo |
| Pulsanti **▼ ramo / ▲ ramo** | ramo più basso o più alto allo stesso q |
| Trascinare la zona 3D o il blocco 3D di atomi | ruota la vista |
| Tastiera: ← → (Maiusc: ×10), ↑ ↓, spazio | sposta q, cambia ramo, pausa |
| Cursore **M/m** | rapporto tra le masse nei modelli con due atomi diversi |
| Indirizzo della pagina | contiene lo stato (es. `#m=Ti&q=0.400&b=TA1`): basta copiarlo per condividere esattamente quel modo |

Sul telefono lo spazio reale sta in alto; sotto, due schede passano da Dispersione a Spazio
reciproco. Il sito si può installare come app: su Android dal menu del browser ("Installa app"),
su iPhone e iPad da Safari con "Condividi → Aggiungi a Home".

## Fisica implementata (fasi del progetto)

1. **Catene 1D.** Monoatomica e biatomica. Le linee sono le formule analitiche, i
   punti sono il risolutore generale det(D − ω²I) = 0. Con M = m la catena biatomica è una
   monoatomica descritta con una cella doppia: i rami appaiono ripiegati.
2. **Matrice dinamica generale.**
   D<sub>αβ</sub>(q) = Σ Φ<sub>αβ</sub>(R) e<sup>iq·(R+τ<sub>β</sub>−τ<sub>α</sub>)</sup> / √(M<sub>α</sub>M<sub>β</sub>),
   valida in 1D, 2D e 3D, con la regola di somma acustica Σ Φ = 0 (ω = 0 in Γ).
3. **Collegamento dei rami** per continuità dell'autovettore invece che per ordine di frequenza,
   così i rami si incrociano invece di "rimbalzare". I nomi LA/TA/LO/TO vengono dal carattere
   longitudinale e acustico vicino a Γ.
4. **Zona di Brillouin** con la costruzione di Wigner–Seitz: segmento in 1D, poligono in 2D,
   poliedro in 3D. Il percorso ha i punti di alta simmetria standard (Setyawan–Curtarolo 2010).
5. **Materiali reali** (`docs/data/*.json`). Le costanti di forza sono calcolate con
   [phonopy](https://phonopy.github.io/phonopy/); le frequenze sono ricalcolate dalla nostra D(q)
   e coincidono con phonopy entro 10⁻⁶ THz.
6. **Animazione nello spazio reale.**
   u = A · Re[e<sub>α</sub>/√M<sub>α</sub> · e<sup>i(q·r − ωt)</sup>].
   L'ampiezza è esagerata e l'animazione rallentata; la didascalia riporta il periodo reale.
7. **Stato condiviso** tra le viste e nell'indirizzo della pagina.
8. **Layout adattivo**, sito installabile e timbro di versione contro le cache.

Non ci sono cristalli ionici: il campo elettrico macroscopico dei modi LO (splitting LO‑TO)
richiede cariche di Born e somme di Ewald. I modelli CsCl e zincoblenda hanno solo molle e
nessuna carica.

### Modelli didattici e materiali reali
- **Modelli didattici:** le costanti delle molle sono scelte a mano (primi vicini k = 1, unità
  ridotte). Servono a isolare un concetto: gap, degenerazioni, anisotropia, bande piatte.
- **Materiali reali:** costanti di forza da calcoli DFT o da un potenziale interatomico, su molti
  gusci di vicini. Sono in unità vere: THz, Å, km/s.

## Struttura

```
docs/                   sito pubblicato (GitHub Pages serve questa cartella)
  index.html, style.css, pyscript.toml, manifest.webmanifest, icons/
  physics/              fisica pura (numpy), senza dipendenze dal browser: si testa con pytest
    chain1d.py          formule analitiche delle catene
    dynamics.py         Crystal, D(q), solve, modelli a molle
    bravais.py          altri 10 reticoli di Bravais 3D
    branches.py         collegamento e nomi dei rami
    paths.py, bz.py     percorsi e zona di Brillouin (Wigner–Seitz)
    motion.py           spostamenti degli atomi nello spazio reale
  app/                  interfaccia (PyScript): main.py e le tre viste, urlstate.py
  data/                 materiali reali in JSON
tools/
  phonopy_to_json.py    dati phonopy (data/raw) → docs/data/*.json
  stamp_version.py      timbro di versione (da eseguire prima di ogni pubblicazione)
  make_icons.py         icone dell'app
tests/                  test automatici (pytest)
data/raw/               dati di partenza di phonopy, per rigenerare i JSON
```

## Sviluppo in locale

```powershell
py -3 -m pip install -r requirements-dev.txt
py -3 -m pytest -q
py -3 -m http.server 8765 --directory docs
```
Poi si apre http://localhost:8765. La prima apertura scarica Python nel browser e impiega circa
10 s; serve la connessione a internet, perché PyScript e numpy arrivano da una CDN.

Ogni nuovo modulo o file di dati va aggiunto alla sezione `[files]` di `docs/pyscript.toml`; un
test segnala quelli mancanti.

### Aggiungere un materiale reale
1. Mettere i file di phonopy in `data/raw/<X>/` e aggiungere una voce in `MATERIALS` dentro
   `tools/phonopy_to_json.py`.
2. Eseguire `py -3 tools/phonopy_to_json.py` per creare `docs/data/<X>.json`.
3. Aggiungere `<X>` a `REAL` in `docs/app/main.py`, al menu in `index.html` e a `pyscript.toml`.

## Pubblicazione su GitHub Pages

1. Prima di ogni pubblicazione:
   ```powershell
   py -3 tools/stamp_version.py
   py -3 -m pytest -q
   ```
   Il timbro aggiunge `?v=<impronta del contenuto>` a ogni file locale. Così, dopo un
   aggiornamento, il browser non mescola file nuovi con file vecchi rimasti in cache; un test
   fallisce se ci si dimentica di eseguirlo.
2. Creare un repository su GitHub e caricarci il progetto, in uno dei due modi:
   - **dal sito di GitHub, senza git:** nel repository vuoto scegliere *uploading an existing
     file* (o **Add file → Upload files**), trascinare **il contenuto** della cartella del
     progetto (le cartelle `docs`, `tools`, `tests`, `data` e i file `README.md`,
     `requirements-dev.txt`), poi *Commit changes*;
   - **con git:** `git init`, `git add .`, `git commit`, `git remote add origin …`, `git push`.
3. Su GitHub aprire **Settings → Pages**, scegliere *Deploy from a branch*, ramo `main` e
   cartella `/docs`, poi salvare. Dopo un paio di minuti il sito è su
   `https://<utente>.github.io/<repository>/`. La cartella `docs` deve stare nella radice del
   repository (non dentro un'altra cartella), altrimenti Pages non la trova.

Il sito usa solo indirizzi relativi, quindi funziona con qualsiasi nome di repository e utente.
Non dipende neppure dal file nascosto `docs/.nojekyll`, che caricando dal sito di GitHub può
andare perso: nessun file scaricato dal browser ha un nome che inizia con `_` (un test lo
verifica).

## Fonti dei dati
- **Si, Cr:** esempi ufficiali di phonopy (`example/Si`, `example/Cr`), calcoli DFT con VASP.
- **Ti:** esempio ufficiale di phonopy `example/Ti-lammps`, potenziale interatomico (polymlp)
  con LAMMPS.
- **Ar:** database phonondb di A. Togo, mp-23155, DFT PBEsol.

phonopy è distribuito con licenza BSD-3. Per ridistribuire i dati di phonondb, conviene
verificare la licenza indicata sul sito del database.

## Limiti noti
- **Monoclino C:** è l'unico reticolo di Bravais non incluso, perché la sua zona ha cinque
  varianti a seconda dei parametri.
- **Uso senza rete:** non è disponibile, perché richiederebbe un *service worker*, che il browser
  accetta solo in JavaScript.
- **Costanti delle molle:** nei modelli didattici sono scelte per mostrare un effetto, non
  adattate a dati sperimentali.
