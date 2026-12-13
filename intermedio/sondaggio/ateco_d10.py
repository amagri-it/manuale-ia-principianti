# -*- coding: utf-8 -*-
"""ateco_d10.py - D10: ATECO 2025, note esplicative ISTAT (CC BY 4.0), domande che la ricerca per parole non risolve da sola.

Documenti: un documento per codice ATECO 2025 (titolo + note centrali + inclusioni + esclusioni, solo italiano).
Domande (campione fisso, random.Random(0), regole scritte PRIMA di vedere i risultati):
  I  inclusione   «Quale codice ATECO 2025 comprende <voce di inclusione>?»  gold = il codice che la include (se la voce compare in un solo codice)
  E  esclusione   «In quale codice ATECO 2025 si classifica <attività esclusa>?» gold = il codice a cui la nota di ESCLUSIONE rimanda
                  (CODICE_NOTA_COLLEGATO, fornito da ISTAT). Il codice che contiene la nota è l'«esca»: la ricerca per parole trova quello.
Misure: esatta (primo risultato = gold), top-3, MRR, quota di primi risultati che sono l'esca (E); TF-IDF / embedding / miscela 0,7 (peso fissato prima).
Uso: python ateco_d10.py [--file-note percorso.xlsx] [--senza-embedding]
"""
import sys, io, re, json, time, random, hashlib, platform, urllib.request, collections
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
LOG = []
def p(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)
URL = "https://www.istat.it/wp-content/uploads/2025/03/Note-esplicative-ATECO-2025-italiano-inglese.xlsx"
PESO, N = 0.7, 150
CODICE = re.compile(r"\b\d{2}(?:\.\d{1,2}){0,2}\b")

def leggi(percorso):
    import openpyxl
    dati = open(percorso, "rb").read() if percorso else urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "ManualeIA-prova-didattica/1.0"}), timeout=180).read()
    p(f"file note esplicative: {len(dati)} byte, sha256 {hashlib.sha256(dati).hexdigest()[:16]}")
    wb = openpyxl.load_workbook(io.BytesIO(dati), read_only=True, data_only=True)
    ws = wb["Note esplicative ATECO 2025"]
    righe = [["" if c is None else str(c).strip() for c in r] for r in ws.iter_rows(values_only=True)]
    p(f"righe (con intestazione): {len(righe)}; intestazione: {righe[0]}")
    return righe[1:]

def costruisci(righe):
    cod = {}; note = collections.defaultdict(list)
    for r in righe:
        if len(r) < 14 or not r[1]: continue
        cod[r[1]] = r[2]
        note[r[1]].append(dict(tipo=r[9], ordine=int(r[12] or 0), it=r[7], coll=r[13]))
    docs = []; ordtipo = {"1": 0, "2": 1, "5": 1, "3": 2, "6": 3}
    for c, t in cod.items():
        ns = sorted(note[c], key=lambda n: (ordtipo.get(n["tipo"], 9), n["ordine"]))
        centrali = [n["it"] for n in ns if n["tipo"] == "1"]; inc = [n["it"] for n in ns if n["tipo"] in ("2", "5")]; esc = [n["it"] for n in ns if n["tipo"] == "3"]
        testo = f"{c} {t}. " + " ".join(centrali) + (" Include: " + "; ".join(inc) + "." if inc else "") + (" Esclude: " + "; ".join(esc) + "." if esc else "")
        docs.append(dict(id=c, testo=re.sub(r"\s+", " ", testo).strip()))
    return docs, note, cod

def pulisci_esclusione(t):
    t = re.sub(r"[,;]?\s*\(?\b(cfr\.?|vedi|v\.|si veda|si vedano)\s[^)]*\)?\s*\.?$", "", t.strip(), flags=re.I)
    t = re.sub(r"\s*\(\s*\)", "", t).strip(" ,;.")
    return t

def domande(docs, note, cod):
    ids = {d["id"] for d in docs}; tutte = {d["id"]: d["testo"].lower() for d in docs}
    I, E = [], []
    for c, ns in note.items():
        for n in ns:
            if n["tipo"] in ("2", "5") and n["it"]:
                voce = n["it"].strip(" .;").lower()
                if len(voce.split()) >= 3 and sum(voce in tx for tx in tutte.values()) == 1:
                    I.append(dict(tipo="I_inclusione", domanda=f"Quale codice ATECO 2025 comprende {voce}?", gold=[c], esca=None))
            if n["tipo"] == "3" and n["coll"] and n["it"]:
                coll = [x for x in CODICE.findall(n["coll"]) if x in ids]
                if len(coll) != 1 or coll[0] == c: continue
                att = pulisci_esclusione(n["it"]).lower()
                if len(att.split()) >= 3 and not CODICE.search(att):
                    E.append(dict(tipo="E_esclusione", domanda=f"In quale codice ATECO 2025 si classifica {att}?", gold=[coll[0]], esca=c))
    p(f"domande possibili: inclusione {len(I)}, esclusione {len(E)}")
    r = random.Random(0)
    def camp(l):
        l = sorted(l, key=lambda q: q["domanda"]); r.shuffle(l); return l[:N]
    return camp(I) + camp(E)

def mm(x): lo, hi = x.min(axis=1, keepdims=True), x.max(axis=1, keepdims=True); return (x - lo) / (hi - lo + 1e-9)

def valuta(docs, dom, emb):
    ids = [d["id"] for d in docs]; testi = [d["testo"] for d in docs]; qs = [q["domanda"] for q in dom]
    v = TfidfVectorizer(sublinear_tf=True); D = v.fit_transform(testi); lex = (v.transform(qs) @ D.T).toarray()
    sistemi = {"TF-IDF": lex}
    if emb is not None:
        den = emb.codifica(qs, "q") @ emb.codifica(testi, "d").T
        sistemi.update({"embedding": den, f"miscela {PESO}": (1 - PESO) * mm(lex) + PESO * mm(den)})
    p(f"\n{len(docs)} documenti; un documento a caso = {1/len(docs):.4f}")
    for t in sorted({q["tipo"] for q in dom}):
        idx = [i for i, q in enumerate(dom) if q["tipo"] == t]; out = []
        for s, S in sistemi.items():
            ex = t3 = rr = esca = 0
            for i in idx:
                o = np.argsort(-S[i], kind="stable"); g = set(dom[i]["gold"]); pos = [k for k, j in enumerate(o, 1) if ids[j] in g][0]
                ex += ids[o[0]] in g; t3 += pos <= 3; rr += 1 / pos; esca += (dom[i]["esca"] is not None and ids[o[0]] == dom[i]["esca"])
            out.append(f"{s}: esatta {ex/len(idx):.2f}, top-3 {t3/len(idx):.2f}, MRR {rr/len(idx):.2f}" + (f", primo = esca {esca/len(idx):.2f}" if t.startswith("E") else ""))
        p(f"  {t} (n={len(idx)}): " + " | ".join(out))

if __name__ == "__main__":
    p(f"data {time.strftime('%Y-%m-%dT%H:%M:%S')} | python {platform.python_version()} | numpy {np.__version__}")
    percorso = sys.argv[sys.argv.index("--file-note") + 1] if "--file-note" in sys.argv else None
    righe = leggi(percorso); docs, note, cod = costruisci(righe)
    lung = [len(d["testo"].split()) for d in docs]; p(f"documenti: {len(docs)}; parole per documento: mediana {int(np.median(lung))}, massimo {max(lung)}")
    dom = domande(docs, note, cod)
    p(f"campione fisso: {len(dom)} domande, hash {hashlib.sha256(json.dumps(dom, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:12]}")
    for t in ("I_inclusione", "E_esclusione"):
        for q in [q for q in dom if q["tipo"] == t][:3]: p(f"  esempio {t}: {q['domanda']}  -> {q['gold'][0]} (esca: {q['esca']})")
    emb = None
    if "--senza-embedding" not in sys.argv:
        import squadit_d7 as d7
        emb = d7.carica_embedding(); p(f"embedding: {emb.nome}")
    valuta(docs, dom, emb)
    json.dump([docs, dom], open("corpus_ateco2025_campione.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open("ateco_d10_log.txt", "w", encoding="utf-8").write("\n".join(LOG) + "\n")
    p("log scritto in ateco_d10_log.txt, sha256 " + hashlib.sha256(open("ateco_d10_log.txt", "rb").read()).hexdigest()[:16])
