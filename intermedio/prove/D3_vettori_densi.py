# Passo 3 del filo (Cap. 6): dal conteggio delle parole a un significato compresso (vettori
# densi, solo CPU)
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from banco import ordina, esatta, nei_primi, CALIBRAZIONE, RAPPORTO, genera


def sim_lessicale_e_denso(documenti, domande, k):
    """TF-IDF e, sullo stesso TF-IDF, una riduzione a k dimensioni (LSA): le parole che
    compaiono insieme finiscono vicine.
    """
    # D e Q: documenti e domande in TF-IDF; lessicale: la somiglianza per parole, come nella
    # Prova I.3
    v = TfidfVectorizer()
    D = v.fit_transform([d["testo"] for d in documenti])
    Q = v.transform([q["domanda"] for q in domande])
    lessicale = (Q @ D.T).toarray()
    # TruncatedSVD comprime le migliaia di colonne del TF-IDF in k colonne: ogni documento
    # diventa un vettore corto
    svd = TruncatedSVD(n_components=min(k, D.shape[1] - 1, D.shape[0] - 1), random_state=0).fit(
        D
    )
    # normalize porta ogni vettore a lunghezza 1, così il prodotto è il coseno
    Dd, Qd = normalize(svd.transform(D)), normalize(svd.transform(Q))
    return lessicale, Qd @ Dd.T


def misura(semi, difficolta, k, peso):
    """Esatta per tipo con: solo lessicale (peso 0), solo denso (peso 1), o la miscela (peso fra
    0 e 1).
    """
    # ris: per ogni tipo di domanda (L, P, M, V), i risultati seme per seme
    ris = {t: [] for t in "LPMV"}
    for s in semi:
        documenti, domande = genera(s, difficolta=difficolta)
        lex, den = sim_lessicale_e_denso(documenti, domande, k)
        # la miscela: peso 0 = solo parole, peso 1 = solo vettori corti; o è l'ordine dei
        # documenti per ogni domanda
        o = ordina((1 - peso) * lex + peso * den)
        for t in "LPMV":
            idx = [i for i, q in enumerate(domande) if q["tipo"] == t]
            if idx:
                ris[t].append(np.mean([esatta(o[i], documenti, domande[i]) for i in idx]))
    return {t: float(np.mean(v)) for t, v in ris.items()}


# scelta di k e del peso sui semi 0-4, difficoltà 2 e 3 (dove le domande riformulate cambiano
# le parole)
candidati = [(k, p) for k in (10, 20, 40) for p in (0.0, 0.3, 0.5, 1.0)]
# punt: per ogni coppia (k, peso), la qualità sulle domande riformulate
punt = {c: np.mean([misura(CALIBRAZIONE, d, *c)["P"] for d in (2, 3)]) for c in candidati}
print(
    "Esatta delle domande riformulate (P), media su difficoltà 2 e 3, semi 0-4 (calibrazione)"
)
for (k, p), v in punt.items():
    print(f"  k={k:2d} peso denso={p:.1f}: {v:.3f}")
# si sceglie la coppia migliore tra quelle che usano davvero il denso (peso maggiore di 0)
k, p = max((c for c in candidati if c[1] > 0), key=punt.get)
print(f"\nscelta sui semi 0-4: k={k}, peso del denso={p}")

print("\nSemi 5-9, esatta per tipo: lessicale puro / denso puro / miscela scelta")
# tre misure per difficoltà: solo parole, solo denso, miscela scelta
for d in (1, 2, 3):
    a, b, c = (
        misura(RAPPORTO, d, k, 0.0),
        misura(RAPPORTO, d, k, 1.0),
        misura(RAPPORTO, d, k, p),
    )
    print(
        f"  difficoltà {d}: "
        + "   ".join(f"{t} {a[t]:.2f}/{b[t]:.2f}/{c[t]:.2f}" for t in "LPMV")
    )


# Il significato si impara dai testi che si leggono. Se si addestra la riduzione su un corpus
# 30 volte più grande,
# le parole riformulate imparano a stare vicine alle parole dei documenti?
def misura_con_corpus_grande(semi, difficolta, k, peso):
    # circa 2.850 documenti, mai usato per le domande
    grande, _ = genera(100, n_sedi=250, n_forn=40, n_versioni=6)
    # il vocabolario e la riduzione si imparano dal corpus grande; poi si applicano alle
    # raccolte piccole
    v = TfidfVectorizer().fit([d["testo"] for d in grande])
    svd = TruncatedSVD(n_components=k, random_state=0).fit(
        v.transform([d["testo"] for d in grande])
    )
    ris = []
    for s in semi:
        documenti, domande = genera(s, difficolta=difficolta)
        D = v.transform([d["testo"] for d in documenti])
        Q = v.transform([q["domanda"] for q in domande])
        den = normalize(svd.transform(Q)) @ normalize(svd.transform(D)).T
        o = ordina((1 - peso) * (Q @ D.T).toarray() + peso * den)
        idx = [i for i, q in enumerate(domande) if q["tipo"] == "P"]
        ris.append(np.mean([esatta(o[i], documenti, domande[i]) for i in idx]))
    return float(np.mean(ris))


print(
    "\nP esatta sui semi 5-9 con la riduzione addestrata su 2.850 documenti (k=40): denso "
    "puro / miscela 0,3"
)
for d in (2, 3):
    print(
        f"  difficoltà {d}: {misura_con_corpus_grande(RAPPORTO, d, 40, 1.0):.2f} / "
        f"{misura_con_corpus_grande(RAPPORTO, d, 40, 0.3):.2f}"
    )
