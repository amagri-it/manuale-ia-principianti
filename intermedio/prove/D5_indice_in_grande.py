# Prova I.8 - Quando i documenti diventano migliaia (passo 5 del filo)
# La stessa raccolta con 8, 40, 120 e 250 sedi. Per ogni dimensione: qualità del recupero,
# tempo per domanda e memoria, con la tabella dei documenti tenuta in due modi: sparsa
# (solo i numeri diversi da zero) e piena.
import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from banco import esatta, genera, RAPPORTO

print(
    "Medie sui semi 5-9. Ogni riga è un corpus più grande; le domande restano al massimo 20 "
    "per tipo."
)
print(
    "sedi | documenti | vocabolario | L esatta | P esatta | V esatta | ms/domanda sparso | "
    "ms/domanda denso | MB sparsa | MB densa"
)
# Per ogni dimensione, cinque raccolte diverse (semi 5-9); alla fine si stampa la media
for n_sedi in (8, 40, 120, 250):
    righe = []
    # genera costruisce la raccolta: i documenti e le domande. Più sedi vuol dire più documenti; i
    # fornitori crescono con le sedi, da 6 a 40
    for s in RAPPORTO:
        documenti, domande = genera(
            s, n_sedi=n_sedi, n_forn=min(40, max(6, n_sedi // 6)), n_versioni=4
        )
        # il TF-IDF della Prova I.3a. D è la tabella dei documenti (una riga per documento, una
        # colonna per parola), Q quella delle domande
        v = TfidfVectorizer()
        D = v.fit_transform([d["testo"] for d in documenti])
        Q = v.transform([q["domanda"] for q in domande])
        # perf_counter è un cronometro: si legge prima e dopo, e la differenza è il tempo
        # passato
        t0 = time.perf_counter()
        # Il confronto domande-documenti con la tabella sparsa, cronometrato
        sparso = (Q @ D.T).toarray()
        # il tempo si divide per il numero di domande e si moltiplica per 1000: millisecondi per
        # domanda
        t_sparso = (time.perf_counter() - t0) / len(domande) * 1000
        # la stessa cosa con matrici piene
        Dd, Qd = D.toarray(), Q.toarray()
        t0 = time.perf_counter()
        # Lo stesso calcolo con le tabelle piene, cronometrato
        denso = Qd @ Dd.T
        t_denso = (time.perf_counter() - t0) / len(domande) * 1000
        # Controllo: i due modi devono dare gli stessi numeri
        assert np.allclose(sparso, denso)
        # o: per ogni domanda, i documenti dal più simile al meno simile
        o = np.argsort(-sparso, axis=1, kind="stable")
        # r: per i tipi di domanda L, P e V, la quota di domande in cui il primo documento è
        # quello giusto
        r = {
            t: np.mean(
                [esatta(o[i], documenti, q) for i, q in enumerate(domande) if q["tipo"] == t]
            )
            for t in "LPV"
        }
        # i numeri di questa raccolta: documenti, parole del vocabolario, le tre qualità, i due
        # tempi e la memoria delle due tabelle in MB (nbytes sono i byte occupati)
        righe.append(
            [
                len(documenti),
                D.shape[1],
                r["L"],
                r["P"],
                r["V"],
                t_sparso,
                t_denso,
                D.data.nbytes / 1e6,
                Dd.nbytes / 1e6,
            ]
        )
    # a: la media delle cinque raccolte, colonna per colonna
    a = np.mean(righe, axis=0)
    print(
        f"{n_sedi:4d} | {a[0]:9.0f} | {a[1]:11.0f} | {a[2]:.2f}     | {a[3]:.2f}     | "
        f"{a[4]:.2f}     | {a[5]:7.3f}           | {a[6]:7.3f}          | {a[7]:7.2f}   | "
        f"{a[8]:7.1f}"
    )
