# Prova I.7 - Un modello che riordina i risultati, e quali indizi usa (passo 4 del filo)
# Il TF-IDF propone 10 documenti per domanda. Per ciascuno si calcolano 5 indizi. Un modello
# (il boosting del Capitolo 7) impara dai semi 0-4 a dire «questo è quello giusto» e riordina i
# 10 candidati. Lo si giudica sui semi 5-9, aggiungendo un indizio alla volta.
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from banco import similarita, ordina, esatta, CALIBRAZIONE, RAPPORTO, genera

# APPROVATI: i tipi di documento che contano come ufficiali
APPROVATI = ("listino", "orari", "faq", "contratto", "verbale")
# i nomi dei cinque indizi, nell'ordine in cui stanno nelle colonne di X
NOMI_COLONNE = [
    "similarità",
    "posizione",
    "sede nella domanda",
    "documento approvato",
    "è l'ultimo della serie",
]


def candidati(semi, difficolta, n=10):
    """Per ogni domanda con risposta: i primi n documenti del TF-IDF, con 5 indizi e l'etichetta
    (è un documento giusto?).
    """
    # X: una riga di 5 indizi per ogni coppia domanda-documento; y: vero se quel documento è
    # giusto; gruppi: a quale domanda appartiene la riga
    X, y, gruppi = [], [], []
    for s in semi:
        documenti, domande = genera(s, difficolta=difficolta)
        # sim: la somiglianza TF-IDF tra ogni domanda e ogni documento; o: per ogni domanda, i
        # documenti in ordine di somiglianza
        sim = similarita(documenti, domande)
        o = ordina(sim)
        # l'ultimo della serie = tra i documenti con stessa sede e stesso tipo, quello
        # con la data più recente
        ultimo = {}
        for j, d in enumerate(documenti):
            if d["tipo"] in APPROVATI:
                chiave = (d["sede"], d["tipo"])
                if chiave not in ultimo or d["data"] > documenti[ultimo[chiave]]["data"]:
                    ultimo[chiave] = j
        ultimi = set(ultimo.values())
        # le domande senza risposta (tipo N) si saltano: qui si impara a scegliere tra
        # documenti, non a rifiutare
        for i, q in enumerate(domande):
            if q["tipo"] == "N":
                continue
            # i primi n documenti proposti dal TF-IDF: r è la posizione (0 = primo), j il
            # documento
            for r, j in enumerate(o[i][:n]):
                d = documenti[j]
                nome_sede = d["sede"].replace("Lumen ", "")
                # i cinque indizi: somiglianza, posizione, il nome della sede compare nella
                # domanda?, il documento è di un tipo approvato?, è l'ultimo della sua serie?
                X.append(
                    [
                        sim[i, j],
                        r,
                        nome_sede in q["domanda"],
                        d["tipo"] in APPROVATI,
                        j in ultimi,
                    ]
                )
                # gold: l'elenco dei documenti giusti per la domanda
                y.append(d["id"] in q["gold"])
                gruppi.append((s, i, q["tipo"], difficolta))
    return np.array(X, dtype=float), np.array(y), gruppi


def esatta_dopo(modello, X, y, gruppi, colonne):
    """Riordina i 10 candidati con il modello e controlla se i primi |gold| sono i gold (per
    tipo).
    """
    # predict_proba dà, per ogni riga, la probabilità che il documento sia quello giusto; [:, 1]
    # prende la colonna del «sì»
    punteggio = modello.predict_proba(X[:, colonne])[:, 1]
    # per_dom: le righe raggruppate per domanda, ognuna con il suo punteggio e la sua etichetta
    per_dom = {}
    for p, g, e, riga in zip(punteggio, gruppi, y, X):
        per_dom.setdefault(g, []).append((p, e))
    ris = {t: [] for t in "LPMV"}
    # per ogni domanda: k è il numero di documenti giusti; i candidati si ordinano per
    # punteggio, dal più alto. La risposta è esatta se i primi k sono tutti giusti
    for g, lista in per_dom.items():
        k = int(sum(e for _, e in lista))
        lista.sort(key=lambda z: -z[0])
        if k:
            ris[g[2]].append(all(e for _, e in lista[:k]) and sum(e for _, e in lista) == k)
    return {t: float(np.mean(v)) for t, v in ris.items() if v}


# Dati per l'addestramento: i candidati dei semi 0-4, a tutte e tre le difficoltà
tutte = list(range(5))
dati_cal = [candidati(CALIBRAZIONE, d) for d in (1, 2, 3)]
# Xc, yc: gli indizi e le etichette delle tre difficoltà, messi in fila in un'unica tabella
Xc = np.vstack([x for x, _, _ in dati_cal])
yc = np.concatenate([y for _, y, _ in dati_cal])
print(
    f"addestramento sui semi 0-4 (tre difficoltà): {len(yc)} candidati, {int(yc.sum())} giusti"
)


# prova: addestra il modello con i soli indizi scelti (colonne) e stampa la quota di risposte
# esatte, per tipo di domanda e per difficoltà
def prova(colonne, etichetta):
    # il boosting del Capitolo 7: 100 alberi piccoli (profondità 3), addestrati solo sulle
    # colonne scelte
    m = HistGradientBoostingClassifier(max_iter=100, max_depth=3, random_state=0).fit(
        Xc[:, colonne], yc
    )
    riga = []
    # l'esame: i candidati dei semi 5-9, a ogni difficoltà
    for d in (1, 2, 3):
        X, y, g = candidati(RAPPORTO, d)
        riga.append(esatta_dopo(m, X, y, g, colonne))
    print(
        f"  {etichetta:42s} "
        + " | ".join(
            f"dif.{d}: " + " ".join(f"{t} {r.get(t, float('nan')):.2f}" for t in "LPMV")
            for d, r in zip((1, 2, 3), riga)
        )
    )
    return m


print(
    "\nEsatta per tipo sui semi 5-9 dopo il riordino (a confronto: solo TF-IDF = L "
    "0.74/0.54/0.34, V 0.10/0.10/0.03)"
)
# quattro modelli, ognuno con un indizio in più del precedente
prova([0], "solo la similarità (stesso indizio del TF-IDF)")
prova([0, 1, 2], "similarità, posizione, sede nella domanda")
prova([0, 1, 2, 3], "... più «documento approvato»")
m = prova([0, 1, 2, 3, 4], "... più «è l'ultimo della serie»")

# Importanza per permutazione: si rimescola un indizio alla volta e si guarda di quanto
# peggiora il modello completo
X, y, g = candidati(RAPPORTO, 2)
pi = permutation_importance(m, X, y, n_repeats=5, random_state=0, scoring="average_precision")
print(
    "\nImportanza per permutazione (calo di precisione media rimescolando un indizio; semi "
    "5-9, difficoltà 2)"
)
# dal più importante al meno importante: la media e la deviazione su 5 rimescolamenti
for i in np.argsort(-pi.importances_mean):
    print(f"  {NOMI_COLONNE[i]:26s} {pi.importances_mean[i]:.4f} ± {pi.importances_std[i]:.4f}")
