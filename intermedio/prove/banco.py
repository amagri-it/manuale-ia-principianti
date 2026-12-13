# banco.py - Il banco di prova dell'assistente per i documenti
# Non si esegue da solo: lo importano le prove del filo (I.3, I.4, I.7, I.8, I.9).
# Contiene: i semi, il calcolo della similarità, tre modi di dire «ha trovato il documento
# giusto» e la funzione che misura tutto su più raccolte.

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from lumen import genera

# i semi per scegliere e i semi per riferire: non si mescolano
CALIBRAZIONE, RAPPORTO = range(0, 5), range(5, 10)


def similarita(documenti, domande, **opzioni):
    """TF-IDF standard: ritorna la matrice (domande x documenti) delle similarità coseno."""
    v = TfidfVectorizer(**opzioni)
    D = v.fit_transform([d["testo"] for d in documenti])
    Q = v.transform([q["domanda"] for q in domande])
    return (Q @ D.T).toarray()


def ordina(sim):
    """Per ogni domanda, gli indici dei documenti dal più al meno simile."""
    return np.argsort(-sim, axis=1, kind="stable")


def esatta(ordine, documenti, q):
    """I primi |gold| documenti sono esattamente i gold."""
    gold = set(q["gold"])
    return {documenti[j]["id"] for j in ordine[: len(gold)]} == gold


def nei_primi(ordine, documenti, q, k=3):
    """Tutti i gold sono nei primi k."""
    return set(q["gold"]) <= {documenti[j]["id"] for j in ordine[:k]}


# MRR: 1 diviso per la posizione del primo documento giusto (1 se è primo, 0,5 se è
# secondo...)
def mrr(ordine, documenti, q):
    gold = set(q["gold"])
    for r, j in enumerate(ordine, 1):
        if documenti[j]["id"] in gold:
            return 1 / r
    return 0.0


# misura: per ogni seme genera una raccolta, ordina i documenti per ogni domanda e calcola le
# tre misure, separate per tipo di domanda (L, P, M, V)
def misura(semi, difficolta=1, **opzioni):
    """Ritorna {tipo: (esatta, nei primi 3, MRR)} calcolato per ogni seme: liste, una per seme."""
    ris = {t: [] for t in "LPMV"}
    for s in semi:
        documenti, domande = genera(s, difficolta=difficolta)
        o = ordina(similarita(documenti, domande, **opzioni))
        for t in "LPMV":
            idx = [i for i, q in enumerate(domande) if q["tipo"] == t]
            if idx:
                ris[t].append(
                    (
                        np.mean([esatta(o[i], documenti, domande[i]) for i in idx]),
                        np.mean([nei_primi(o[i], documenti, domande[i]) for i in idx]),
                        np.mean([mrr(o[i], documenti, domande[i]) for i in idx]),
                    )
                )
    return {t: np.array(v) for t, v in ris.items()}
