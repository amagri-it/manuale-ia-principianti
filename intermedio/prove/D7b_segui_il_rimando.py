# Prova I.7b - Seguire il rimando
# Una nota di esclusione dice dove NON va un'attività e, in un campo a parte, il codice giusto.
# Passo 1: con il TF-IDF si prendono i primi k documenti. Passo 2: tra le loro note di
# esclusione si sceglie la più simile alla domanda e si risponde con il codice a cui rimanda.
# Uso: python3 D7b_segui_il_rimando.py [--file-note percorso.xlsx]

import sys, json, hashlib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from ateco import leggi, costruisci, domande_esclusione, CODICE

# Se scrivi --file-note seguito da un percorso, il file di ISTAT si legge dal disco invece di
# scaricarlo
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
# S[i, j]: quanto la domanda i somiglia al documento j (TF-IDF e coseno, come nella Prova
# I.3a)
v = TfidfVectorizer(sublinear_tf=True)
D = v.fit_transform([d["testo"] for d in docs])
S = (v.transform(qs) @ D.T).toarray()

# tutte le note di esclusione con un rimando valido: (codice che la contiene, testo, codice a
# cui rimanda)
esclusioni = [
    (c, x["it"], [k for k in CODICE.findall(x["coll"]) if k in set(ids)])
    for c, ns in note.items()
    for x in ns
    if x["tipo"] == "3" and x["coll"]
]
esclusioni = [(c, t, k[0]) for c, t, k in esclusioni if len(k) == 1]
# Un secondo TF-IDF, questa volta sulle sole note di esclusione
vn = TfidfVectorizer(sublinear_tf=True).fit([t for _, t, _ in esclusioni])
N = vn.transform([t for _, t, _ in esclusioni])
per_codice = {}
for i, (c, _, _) in enumerate(esclusioni):
    per_codice.setdefault(c, []).append(i)


def risposta_dal_rimando(q_idx, k):
    """Tra i primi k documenti, la nota di esclusione più simile alla domanda; risponde con il
    suo rimando.
    """
    top = [ids[j] for j in np.argsort(-S[q_idx], kind="stable")[:k]]
    cand = [i for c in top for i in per_codice.get(c, [])]
    if not cand:
        return None
    s = (vn.transform([qs[q_idx]]) @ N[cand].T).toarray()[0]
    return esclusioni[cand[int(np.argmax(s))]][2]


print("\nRisposta esatta sulle 150 domande di esclusione")
# Riferimento: cercare direttamente il codice giusto
primo = np.mean([ids[int(np.argmax(S[i]))] == dom[i]["gold"][0] for i in range(len(dom))])
print(f"  cercare il codice giusto (TF-IDF, primo documento)           : {primo:.2f}")
for k in (1, 3, 5, 10):
    r = np.mean([risposta_dal_rimando(i, k) == dom[i]["gold"][0] for i in range(len(dom))])
    esca = np.mean(
        [
            dom[i]["esca"] in [ids[j] for j in np.argsort(-S[i], kind="stable")[:k]]
            for i in range(len(dom))
        ]
    )
    print(
        f"  seguire il rimando tra i primi {k:2d} documenti                    : {r:.2f}   "
        f"(il documento che contiene la nota è tra i primi {k}: {esca:.2f})"
    )
# Ultima riga: cercare tra tutte le note di esclusione, senza il passo 1
tutte = []
for i in range(len(dom)):
    s = (vn.transform([qs[i]]) @ N.T).toarray()[0]
    tutte.append(esclusioni[int(np.argmax(s))][2] == dom[i]["gold"][0])
print(
    f"  cercare direttamente tra TUTTE le note di esclusione          : {np.mean(tutte):.2f}  "
    f" <- troppo facile: la domanda è la nota"
)
