# -*- coding: utf-8 -*-
"""squadit_prove.py - le prove D1, D2, D3 e D5 dell'intermedio rifatte su testo vero (SQuAD-it).

SQuAD-it: paragrafi di Wikipedia in italiano (tradotti dall'inglese) con domande a cui il paragrafo risponde.
Il documento giusto di ogni domanda è il paragrafo da cui è nata. Semi 0-4 per scegliere, semi 5-9 per riferire.
Uso: python squadit_prove.py            (scarica i dati)
     python squadit_prove.py --finto    (prova del codice con i documenti Lumen, nessuna misura valida su SQuAD-it)
"""
import sys, os, gzip, json, time, hashlib, platform, urllib.request
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import normalize

LOG = []
def p(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.append(s)

# ---------------------------------------------------------------- dati
GITHUB = ["https://github.com/crux82/squad-it/raw/master/SQuAD_it-train.json.gz",
          "https://github.com/crux82/squad-it/raw/master/SQuAD_it-test.json.gz"]    # indirizzi dalla memoria dell'autore: da verificare

def da_squad_json(dati):
    righe = []
    for art in dati["data"]:
        for par in art["paragraphs"]:
            for qa in par["qas"]:
                if qa.get("answers"):
                    righe.append(dict(titolo=art.get("title", ""), contesto=par["context"], domanda=qa["question"], risposta=qa["answers"][0]["text"]))
    return righe

def carica(finto=False):
    if finto:
        sys.path.insert(0, "../prove"); from lumen import genera
        righe = []
        for s in range(40):
            docs, dom = genera(s, 12, 8, 4)
            per = {d["id"]: d for d in docs}
            for q in dom:
                if q["tipo"] == "L": righe.append(dict(titolo=f"seme{s}", contesto=per[q["gold"][0]]["testo"], domanda=q["domanda"], risposta=q["risposta"]))
        return righe, "finto (Lumen)"
    try:
        from datasets import load_dataset
        d = load_dataset("crux82/squad_it"); righe = []
        for nome in d:
            for r in d[nome]:
                ris = r.get("answers"); testo = (ris["text"][0] if isinstance(ris, dict) and ris.get("text") else None)
                if testo: righe.append(dict(titolo=r.get("title", ""), contesto=r["context"], domanda=r["question"], risposta=testo, split=nome))
        return righe, "Hugging Face crux82/squad_it, split: " + ", ".join(f"{n}={len(d[n])}" for n in d)
    except Exception as e:
        p(f"[caricamento] Hugging Face non riuscito: {type(e).__name__}: {str(e)[:200]}; provo GitHub")
    righe = []
    for u in GITHUB:
        with urllib.request.urlopen(u, timeout=60) as r: righe += da_squad_json(json.loads(gzip.decompress(r.read())))
    return righe, "GitHub crux82/squad-it"

def assegna_titoli(righe, blocco=30):
    """La versione su Hugging Face non ha il titolo dell'articolo (nel primo log: 1 articolo distinto). I paragrafi di
    uno stesso articolo sono consecutivi nel file: si raggruppano per blocchi di 30 paragrafi nell'ordine di apparizione."""
    if len({r["titolo"] for r in righe}) >= 50: return False
    ordine = {}
    for r in righe: ordine.setdefault(r["contesto"], len(ordine))
    for r in righe: r["titolo"] = f"blocco{ordine[r['contesto']] // blocco}"
    return True

# ---------------------------------------------------------------- corpora
def costruisci(righe, seme, n_titoli=10, per_titolo=15, tenuti=5):
    """Un 'corpus' = 10 articoli x 15 paragrafi. 10 per articolo sono i documenti, 5 sono tenuti fuori: le loro domande non hanno risposta (N)."""
    rng = np.random.default_rng(1000 + seme)
    per = {}
    for r in righe: per.setdefault(r["titolo"], {}).setdefault(r["contesto"], []).append(r["domanda"])
    titoli = [t for t, c in per.items() if len(c) >= per_titolo]
    if not titoli: raise ValueError(f"nessun articolo con almeno {per_titolo} paragrafi: colonna titolo mancante o dati troppo piccoli")
    scelti = [titoli[i] for i in rng.permutation(len(titoli))[:n_titoli]]
    docs, L, N = [], [], []
    if len(scelti) < n_titoli: raise ValueError(f"servono {n_titoli} articoli con almeno {per_titolo} paragrafi, ne ho {len(scelti)}: la prova non ha il disegno previsto")
    for t in scelti:
        ctx = list(per[t]); ctx = [ctx[i] for i in rng.permutation(len(ctx))[:per_titolo]]
        base, fuori = ctx[:per_titolo - tenuti], ctx[per_titolo - tenuti:]
        for c in base: docs.append(c)
        for c in base[:tenuti]: L.append((per[t][c][0], len(docs) - len(base) + base.index(c)))
        for c in fuori: N.append(per[t][c][0])
    return docs, L, N

def sim(docs, domande, **o):
    v = TfidfVectorizer(**o); D = v.fit_transform(docs); Q = v.transform(domande)
    return (Q @ D.T).toarray()

# ---------------------------------------------------------------- prove
def D1(righe):
    p("\n=== D1: banco di prova (TF-IDF standard), semi di rapporto 5-9 ===")
    ris = []
    for s in range(5, 10):
        docs, L, N = costruisci(righe, s); S = sim(docs, [q for q, _ in L]); o = np.argsort(-S, axis=1, kind="stable")
        g = np.array([g for _, g in L]); pos = np.array([int(np.where(o[i] == g[i])[0][0]) + 1 for i in range(len(L))])
        ris.append((np.mean(pos == 1), np.mean(pos <= 3), np.mean(1 / pos), 1 / len(docs)))
    a = np.array(ris)
    if len(docs) < 80 or len(L) < 40: p(f"ATTENZIONE: banco troppo piccolo ({len(docs)} documenti, {len(L)} domande): i numeri non sono interpretabili")
    p(f"documenti per corpus {len(docs)}, domande con risposta {len(L)}, domande senza risposta {len(N)}")
    p(f"esatta {a[:,0].mean():.2f} ± {a[:,0].std(ddof=1):.2f}   nei primi 3: {a[:,1].mean():.2f}   MRR {a[:,2].mean():.2f}   caso: {a[:,3].mean():.3f}")
    var = {"standard": {}, "sublinear_tf": {"sublinear_tf": True}, "senza accenti": {"strip_accents": "unicode"},
           "bigrammi": {"ngram_range": (1, 2)}, "min_df=2": {"min_df": 2}, "max_df=0.5": {"max_df": 0.5}}
    def media(semi, **o):
        r = []
        for s in semi:
            docs, L, _ = costruisci(righe, s); S = sim(docs, [q for q, _ in L], **o)
            r.append(np.mean(np.argmax(S, axis=1) == np.array([g for _, g in L])))
        return float(np.mean(r))
    cal = {n: media(range(5), **o) for n, o in var.items()}; rap = {n: media(range(5, 10), **o) for n, o in var.items()}
    sc = max(cal, key=cal.get); ba = max(rap, key=rap.get)
    p(f"variante scelta sui semi 0-4: '{sc}' -> semi 5-9: {rap[sc]:.3f}; migliore guardando 5-9: '{ba}' {rap[ba]:.3f}; media delle sei: {np.mean(list(rap.values())):.3f}")

def segnali(righe, semi):
    r = []
    for s in semi:
        docs, L, N = costruisci(righe, s); dom = [q for q, _ in L] + N; S = sim(docs, dom); o = np.argsort(-S, axis=1, kind="stable")
        for i in range(len(dom)):
            top = np.sort(S[i])[::-1]; es_L = i < len(L)
            r.append((top[0], top[0] - top[1], es_L and o[i][0] == L[i][1], es_L))
    return np.array(r, dtype=float)

def D2(righe):
    p("\n=== D2: quando dire «non lo so» ===")
    cal, rap = segnali(righe, range(5)), segnali(righe, range(5, 10)); Q = 0.8
    def pesi(r): return np.where(r[:, 3] == 1, Q / (r[:, 3] == 1).sum(), (1 - Q) / (r[:, 3] == 0).sum())
    def costo(r, t, err, col=0): ris = r[:, col] >= t; return float((((err * (ris & (r[:, 2] == 0))) + (~ris)) * pesi(r)).sum())
    p(f"domande: calibrazione {len(cal)}, rapporto {len(rap)}; N nel banco {1 - rap[:,3].mean():.0%}, pesate come il 20%")
    p(f"AUC L contro N (semi 5-9): massimo di similarità {roc_auc_score(rap[:,3], rap[:,0]):.3f}, margine {roc_auc_score(rap[:,3], rap[:,1]):.3f}")
    p("errore | rispondi sempre | rifiuta sempre | soglia su similarità | soglia su margine   (costo medio, semi 5-9)")
    for err in (2, 3, 5, 10):
        out = []
        for col in (0, 1):
            gr = np.unique(np.round(np.quantile(cal[:, col], np.linspace(0, 1, 101)), 4)); t = min(gr, key=lambda t: costo(cal, t, err, col))
            out.append(f"{costo(rap, t, err, col):.3f} (soglia {t:.3f}, risponde {(rap[:, col] >= t).mean():.0%})")
        p(f"{err:6d} | {costo(rap, -1, err):15.3f} | {costo(rap, 9, err):14.3f} | " + " | ".join(out))

def D3(righe):
    p("\n=== D3: vettori densi (LSA, k=40) ===")
    def lsa(docs, dom, k=40, grande=None):
        v = TfidfVectorizer().fit(grande if grande else docs); D = v.transform(docs); Q = v.transform(dom)
        svd = TruncatedSVD(n_components=k, random_state=0).fit(v.transform(grande if grande else docs))
        return (Q @ D.T).toarray(), normalize(svd.transform(Q)) @ normalize(svd.transform(D)).T
    rng = np.random.default_rng(100); tutti = list({r["contesto"] for r in righe}); grande = [tutti[i] for i in rng.permutation(len(tutti))[:2000]]
    p(f"corpus grande per addestrare la riduzione: {len(grande)} paragrafi (scelti a caso, possono includere paragrafi dei corpora di prova)")
    for nome, gr in (("addestrata sul corpus stesso", None), ("addestrata su 2000 paragrafi", grande)):
        r = {0.0: [], 0.3: [], 1.0: []}
        for s in range(5, 10):
            docs, L, _ = costruisci(righe, s); lex, den = lsa(docs, [q for q, _ in L], grande=gr); g = np.array([x for _, x in L])
            for w in r: r[w].append(np.mean(np.argmax((1 - w) * lex + w * den, axis=1) == g))
        p(f"  {nome}: esatta lessicale {np.mean(r[0.0]):.2f} | miscela 0,3 {np.mean(r[0.3]):.2f} | solo denso {np.mean(r[1.0]):.2f}")

def D5(righe):
    p("\n=== D5: scala ===")
    rng = np.random.default_rng(5); per = {}
    for r in righe: per.setdefault(r["contesto"], r["domanda"])
    ctx = list(per); ctx = [ctx[i] for i in rng.permutation(len(ctx))]
    p("documenti | vocabolario | esatta | ms/domanda sparso | ms/domanda denso | MB sparsa | MB densa")
    for n in (100, 500, 2000, 5000):
        if n > len(ctx): p(f"{n:9d} | non disponibile ({len(ctx)} paragrafi)"); continue
        docs = ctx[:n]; dom = [per[c] for c in docs[:200]]
        v = TfidfVectorizer(); D = v.fit_transform(docs); Q = v.transform(dom)
        t0 = time.perf_counter(); S = (Q @ D.T).toarray(); ts = (time.perf_counter() - t0) / len(dom) * 1000
        Dd, Qd = D.toarray(), Q.toarray(); t0 = time.perf_counter(); Sd = Qd @ Dd.T; td = (time.perf_counter() - t0) / len(dom) * 1000
        p(f"{n:9d} | {D.shape[1]:11d} | {np.mean(np.argmax(S, axis=1) == np.arange(len(dom))):.2f}   | {ts:9.3f}         | {td:9.3f}        | {D.data.nbytes/1e6:7.2f}   | {Dd.nbytes/1e6:7.1f}")

if __name__ == "__main__":
    finto = "--finto" in sys.argv
    import sklearn
    p(f"data {time.strftime('%Y-%m-%dT%H:%M:%S')} | python {platform.python_version()} | numpy {np.__version__} | scikit-learn {sklearn.__version__}")
    righe, origine = carica(finto)
    pseudo = assegna_titoli(righe)
    ctx = {r["contesto"] for r in righe}
    p(f"origine: {origine}\nrighe (domande): {len(righe)} | paragrafi distinti: {len(ctx)} | articoli distinti: {len({r['titolo'] for r in righe})}"
      + (" (titoli assenti nei dati: usati blocchi di 30 paragrafi consecutivi come articoli)" if pseudo else ""))
    p(f"impronta dei dati (sha256 dei primi 200 paragrafi ordinati): {hashlib.sha256('||'.join(sorted(ctx)[:200]).encode()).hexdigest()[:16]}")
    p(f"la risposta compare nel paragrafo: {np.mean([r['risposta'].lower() in r['contesto'].lower() for r in righe]):.3f}")
    p("esempio:", repr(righe[0]["domanda"]), "->", repr(righe[0]["risposta"]), "| paragrafo:", repr(righe[0]["contesto"][:160]))
    for f in (D1, D2, D3, D5):
        try: f(righe)
        except Exception as e: p(f"\nERRORE in {f.__name__}: {type(e).__name__}: {str(e)[:300]}")
    open("squadit_log.txt", "w", encoding="utf-8").write("\n".join(LOG) + "\n")
    p("\nlog scritto in squadit_log.txt, sha256 " + hashlib.sha256(open("squadit_log.txt", "rb").read()).hexdigest()[:16])
