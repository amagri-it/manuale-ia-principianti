# ateco.py - Il file condiviso delle prove sulle note ATECO 2025
# Fonte dei dati: ISTAT, note esplicative della classificazione ATECO 2025, licenza CC BY 4.0
# (citare ISTAT). Non si esegue da solo: le prove lo importano. Fa tre cose: legge il file di
# ISTAT, costruisce un documento per ogni codice e prepara le 150 domande di esclusione, la cui
# risposta è il codice a cui la nota rimanda (campo CODICE_NOTA_COLLEGATO).

import io, re, random, hashlib, json, urllib.request, collections
import numpy as np

URL = "https://www.istat.it/wp-content/uploads/2025/03/Note-esplicative-ATECO-2025-italiano-inglese.xlsx"
CODICE = re.compile(r"\b\d{2}(?:\.\d{1,2}){0,2}\b")


# leggi: scarica il file di ISTAT (o lo legge dal disco, se gli dai il percorso) e restituisce
# le righe e l'impronta (hash) del file
def leggi(percorso=None):
    import openpyxl

    dati = (
        open(percorso, "rb").read()
        if percorso
        else urllib.request.urlopen(
            urllib.request.Request(
                URL, headers={"User-Agent": "ManualeIA-prova-didattica/1.0"}
            ),
            timeout=180,
        ).read()
    )
    wb = openpyxl.load_workbook(io.BytesIO(dati), read_only=True, data_only=True)
    righe = [
        ["" if c is None else str(c).strip() for c in r]
        for r in wb["Note esplicative ATECO 2025"].iter_rows(values_only=True)
    ]
    return righe[1:], hashlib.sha256(dati).hexdigest()[:16]


def costruisci(righe):
    """-> documenti [{id, testo}] e note per codice [{tipo, ordine, it, coll}]. Tipi di nota: 1
    centrale, 2/5 inclusione, 3 esclusione, 6 operativa.
    """
    cod = {}
    note = collections.defaultdict(list)
    for r in righe:
        if len(r) < 14 or not r[1]:
            continue
        cod[r[1]] = r[2]
        note[r[1]].append(dict(tipo=r[9], ordine=int(r[12] or 0), it=r[7], coll=r[13]))
    docs = []
    ordtipo = {"1": 0, "2": 1, "5": 1, "3": 2, "6": 3}
    for c, t in cod.items():
        ns = sorted(note[c], key=lambda n: (ordtipo.get(n["tipo"], 9), n["ordine"]))
        cen = [n["it"] for n in ns if n["tipo"] == "1"]
        inc = [n["it"] for n in ns if n["tipo"] in ("2", "5")]
        esc = [n["it"] for n in ns if n["tipo"] == "3"]
        testo = (
            f"{c} {t}. "
            + " ".join(cen)
            + (" Include: " + "; ".join(inc) + "." if inc else "")
            + (" Esclude: " + "; ".join(esc) + "." if esc else "")
        )
        docs.append(dict(id=c, testo=re.sub(r"\s+", " ", testo).strip()))
    return docs, note


# pulisci_esclusione: toglie dalla nota il rimando finale («cfr. 79.90»), altrimenti la
# domanda conterrebbe la risposta
def pulisci_esclusione(t):
    t = re.sub(
        r"[,;]?\s*\(?\b(cfr\.?|vedi|v\.|si veda|si vedano)\s[^)]*\)?\s*\.?$",
        "",
        t.strip(),
        flags=re.I,
    )
    return re.sub(r"\s*\(\s*\)", "", t).strip(" ,;.")


def domande_esclusione(docs, note, n=150):
    """Le 150 domande di esclusione del campione fisso della prova sul recupero (stesse regole,
    stesso generatore casuale random.Random(0)).
    Quel campione estraeva prima le domande di inclusione e poi quelle di esclusione con lo
    STESSO generatore: per ritrovare le stesse
    domande bisogna fare lo stesso giro (le inclusioni servono solo a far avanzare il
    generatore).
    """
    ids = {d["id"] for d in docs}
    testi = [d["testo"].lower() for d in docs]
    I, E = [], []
    for c, ns in note.items():
        for x in ns:
            if x["tipo"] in ("2", "5") and x["it"]:
                voce = x["it"].strip(" .;").lower()
                if len(voce.split()) >= 3 and sum(voce in t for t in testi) == 1:
                    I.append(voce)
            if x["tipo"] == "3" and x["coll"] and x["it"]:
                coll = [k for k in CODICE.findall(x["coll"]) if k in ids]
                if len(coll) != 1 or coll[0] == c:
                    continue
                att = pulisci_esclusione(x["it"]).lower()
                if len(att.split()) >= 3 and not CODICE.search(att):
                    E.append(
                        dict(
                            tipo="E_esclusione",
                            domanda=f"In quale codice ATECO 2025 si classifica {att}?",
                            gold=[coll[0]],
                            esca=c,
                        )
                    )
    r = random.Random(0)
    # fa avanzare il generatore come nella prova sul recupero
    I = sorted(I)
    r.shuffle(I)
    E = sorted(E, key=lambda q: q["domanda"])
    r.shuffle(E)
    return E[:n]
