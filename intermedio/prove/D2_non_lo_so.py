# Prova I.4 - Quando dire «non lo so» (passo 2 del filo)
# Per ogni domanda si calcolano due segnali: quanto è simile il documento migliore, e di quanto
# stacca il secondo. Poi si cerca una soglia: sotto la soglia l'assistente rifiuta.
# La soglia si sceglie sui semi 0-4 e si giudica sui semi 5-9.
import numpy as np
from sklearn.metrics import roc_auc_score
from banco import similarita, ordina, esatta, CALIBRAZIONE, RAPPORTO, genera


def segnali(semi, difficolta=1):
    """Per ogni domanda L o N: massimo di similarità, margine tra primo e secondo, risposta
    giusta?, è una L?
    """
    righe = []
    for s in semi:
        documenti, domande = genera(s, difficolta=difficolta)
        sim = similarita(documenti, domande)
        o = ordina(sim)
        for i, q in enumerate(domande):
            if q["tipo"] not in "LN":
                continue
            # top: le similarità di questa domanda, dalla più alta alla più bassa
            top = np.sort(sim[i])[::-1]
            righe.append(
                (
                    top[0],
                    top[0] - top[1],
                    q["tipo"] == "L" and esatta(o[i], documenti, q),
                    q["tipo"] == "L",
                )
            )
    return np.array(righe, dtype=float)


# ipotesi dichiarata prima di misurare: nell'uso reale l'80% delle domande ha una risposta nei
# documenti
QUOTA_L = 0.8


def pesi(r):
    """Il banco di prova ha metà L e metà N; l'uso reale no. Si riporta il costo per una miscela
    80% L, 20% N.
    """
    return np.where(
        r[:, 3] == 1, QUOTA_L / (r[:, 3] == 1).sum(), (1 - QUOTA_L) / (r[:, 3] == 0).sum()
    )


def costo(r, soglia, errore, rifiuto, colonna=0):
    """Costo medio per domanda: sotto la soglia si rifiuta (costa «rifiuto»), sopra si risponde
    (sbagliare costa «errore»).
    """
    risponde = r[:, colonna] >= soglia
    # ha risposto ma non era giusto, oppure era una N
    sbagliata = risponde & (r[:, 2] == 0)
    return float(((errore * sbagliata + rifiuto * ~risponde) * pesi(r)).sum())


# cal: i segnali sui semi per scegliere; rap: sui semi per riferire. Colonne: 0 similarità
# massima, 1 margine, 2 risposta giusta, 3 è una domanda L.
cal, rap = segnali(CALIBRAZIONE), segnali(RAPPORTO)
print(f"domande L e N: calibrazione {len(cal)}, rapporto {len(rap)}")
print(
    f"nel banco le N sono il {1 - rap[:, 3].mean():.0%}; i costi sono pesati come se fossero "
    f"il {1 - QUOTA_L:.0%} (ipotesi dell'uso reale)"
)
print(
    f"risposte esatte tra le sole L, se si risponde sempre: "
    f"{rap[rap[:, 3] == 1][:, 2].mean():.2f}"
)
print(
    f"AUC L contro N sui semi 5-9: massimo di similarità "
    f"{roc_auc_score(rap[:, 3], rap[:, 0]):.3f}, margine "
    f"{roc_auc_score(rap[:, 3], rap[:, 1]):.3f}   (0,5 = caso)"
)

# i rapporti di costo sono fissati PRIMA di guardare i risultati: rifiutare costa 1, sbagliare
# costa 2, 3, 5 o 10
print(
    "\nCosto medio per domanda sui semi 5-9, per diverso costo dell'errore (rifiutare costa "
    "sempre 1)"
)
print(
    "  errore | rispondi sempre | rifiuta sempre | soglia su similarità (scelta su 0-4) | "
    "soglia su margine | quota di risposte date"
)
# Per ogni costo dell'errore: si prova una griglia di soglie sui semi 0-4, si tiene la meno
# costosa e la si misura sui semi 5-9. col 0 = soglia sulla similarità, col 1 = soglia sul
# margine.
for err in (2, 3, 5, 10):
    sc = {}
    for col in (0, 1):
        griglia = np.unique(np.round(np.quantile(cal[:, col], np.linspace(0, 1, 101)), 4))
        t = min(griglia, key=lambda t: costo(cal, t, err, 1, col))
        sc[col] = (t, costo(rap, t, err, 1, col), (rap[:, col] >= t).mean())
    print(
        f"  {err:6d} | {costo(rap, -1, err, 1):15.3f} | {costo(rap, 9, err, 1):14.3f} | "
        f"{sc[0][1]:.3f} (soglia {sc[0][0]:.3f})              | {sc[1][1]:.3f} (soglia "
        f"{sc[1][0]:.3f}) | {sc[0][2]:.0%} / {sc[1][2]:.0%}"
    )
