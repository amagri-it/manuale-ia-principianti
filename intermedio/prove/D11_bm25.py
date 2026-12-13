# Prova I.7c - BM25 contro TF-IDF
# Le stesse 150 domande di esclusione della Prova I.7b. BM25 è scritto a mano: stessa idea del
# TF-IDF (le parole rare contano di più) con due correzioni, il tetto per le parole ripetute
# (k1) e lo sconto per i documenti lunghi (b). Le due manopole sono fissate PRIMA di guardare
# i risultati, ai valori di uso comune: k1 = 1,5 e b = 0,75.
# Uso: python3 D11_bm25.py [--file-note percorso.xlsx]

import sys, json, hashlib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from ateco import leggi, costruisci, domande_esclusione

percorso = sys.argv[sys.argv.index("--file-note") + 1] if "--file-note" in sys.argv else None
righe, hash_file = leggi(percorso)
docs, note = costruisci(righe)
dom = domande_esclusione(docs, note)
# impronta: l'hash delle 150 domande. Se è lo stesso, le domande sono le stesse.
impronta = hashlib.sha256(
    json.dumps(dom, ensure_ascii=False, sort_keys=True).encode()
).hexdigest()[:12]
print(
    f"file ISTAT sha256 {hash_file}; {len(docs)} documenti; {len(dom)} domande; "
    f"hash del campione {impronta}"
)
ids = [d["id"] for d in docs]
qs = [q["domanda"] for q in dom]
testi = [d["testo"] for d in docs]

# TF-IDF + coseno (come nella Prova I.7b)
tf = TfidfVectorizer(sublinear_tf=True)
S_tfidf = (tf.fit_transform(testi) @ tf.transform(qs).T).T.toarray()

# BM25 scritto a mano: punteggio(parola, doc) = idf * f*(k1+1) / (f + k1*(1 - b +
# b*lunghezza/lunghezza_media))
K1, B = 1.5, 0.75
# F[d, p]: quante volte la parola p compare nel documento d. Da qui: df = in quanti documenti
# compare ogni parola, idf = la sua rarità, lung = la lunghezza di ogni documento.
cv = CountVectorizer()
F = cv.fit_transform(testi).tocsc().astype(float)
N = F.shape[0]
df = np.asarray((F > 0).sum(axis=0)).ravel()
idf = np.log(1 + (N - df + 0.5) / (df + 0.5))
lung = np.asarray(F.sum(axis=1)).ravel()
media = lung.mean()
F = F.tocoo()
den = F.data + K1 * (1 - B + B * lung[F.row] / media)
from scipy.sparse import csr_matrix

# W[d, p]: il peso BM25 della parola p nel documento d (la formula scritta sopra)
W = csr_matrix((idf[F.col] * F.data * (K1 + 1) / den, (F.row, F.col)), shape=F.shape)
# una parola ripetuta nella domanda conta una volta
Q = (cv.transform(qs) > 0).astype(float)
S_bm25 = (Q @ W.T).toarray()


# misure: per ogni domanda, la posizione del codice giusto; poi esatta (è primo), top-3 e MRR
def misure(S):
    rango = []
    for i in range(len(dom)):
        ordine = [ids[j] for j in np.argsort(-S[i], kind="stable")]
        rango.append(ordine.index(dom[i]["gold"][0]) + 1)
    r = np.array(rango)
    return np.mean(r == 1), np.mean(r <= 3), np.mean(1 / r)


print(
    "\nCercare il codice giusto (risposta = codice a cui rimanda la nota), 150 domande di "
    "esclusione"
)
for nome, S in (("TF-IDF", S_tfidf), ("BM25  ", S_bm25)):
    a, b, c = misure(S)
    print(f"  {nome}: esatta {a:.2f}, top-3 {b:.2f}, MRR {c:.2f}")
print(
    "\nIl documento che CONTIENE la nota di esclusione (l'«esca», dove sta scritto il "
    "rimando) è tra i primi k?"
)


# esca_nei_primi: la quota di domande per cui il documento esca è tra i primi k
def esca_nei_primi(S, k):
    trovata = []
    for i in range(len(dom)):
        primi = [ids[j] for j in np.argsort(-S[i], kind="stable")[:k]]
        trovata.append(dom[i]["esca"] in primi)
    return np.mean(trovata)


for nome, S in (("TF-IDF", S_tfidf), ("BM25  ", S_bm25)):
    print(
        f"  {nome}: " + ", ".join(f"k={k}: {esca_nei_primi(S, k):.2f}" for k in (1, 3, 5, 10))
    )

# --- quanto fidarsi di 150 domande: i conteggi veri, le domande su cui i due metodi
# DIFFERISCONO, e un test esatto
from scipy.stats import binomtest


def rango_oro(S):
    return np.array(
        [
            [ids[j] for j in np.argsort(-S[i], kind="stable")].index(dom[i]["gold"][0]) + 1
            for i in range(len(dom))
        ]
    )


# gt, gb: per ogni domanda, vero se il TF-IDF (o BM25) mette il codice giusto al primo posto
rt, rb = rango_oro(S_tfidf), rango_oro(S_bm25)
gt, gb = rt == 1, rb == 1
print(f"\nRisposte esatte su 150: TF-IDF {gt.sum()}, BM25 {gb.sum()}")
solo_b, solo_t = int((gb & ~gt).sum()), int((gt & ~gb).sum())
print(
    f"Domande in cui i due metodi differiscono: giusta solo BM25 {solo_b}, giusta solo TF-IDF "
    f"{solo_t} (entrambe giuste {int((gb & gt).sum())}, entrambe sbagliate "
    f"{int((~gb & ~gt).sum())})"
)
print(
    f"  test esatto dei segni (due code) su queste {solo_b + solo_t} domande: p = "
    f"{binomtest(solo_b, solo_b + solo_t, 0.5).pvalue:.4f}"
)

# --- sensibilità alle due manopole, calcolata DOPO e non usata per scegliere (k1 = 1,5 e b =
# 0,75 restano quelli fissati prima)
print(
    "\nSensibilità (calcolata dopo, NON usata per scegliere): risposte esatte di BM25 su 150, "
    "al variare delle due manopole"
)
Fc = cv.transform(testi).tocoo().astype(float)
Qc = (cv.transform(qs) > 0).astype(float)
print("        " + "".join(f"b={b:<5}" for b in (0.0, 0.4, 0.75, 1.0)))
for k1 in (0.6, 1.2, 1.5, 2.0):
    riga = []
    for b in (0.0, 0.4, 0.75, 1.0):
        Wx = csr_matrix(
            (
                idf[Fc.col]
                * Fc.data
                * (k1 + 1)
                / (Fc.data + k1 * (1 - b + b * lung[Fc.row] / media)),
                (Fc.row, Fc.col),
            ),
            shape=Fc.shape,
        )
        Sx = (Qc @ Wx.T).toarray()
        riga.append(np.mean(rango_oro(Sx) == 1))
    print(f"  k1={k1:<4}" + "".join(f"{v:<7.3f}" for v in riga))
