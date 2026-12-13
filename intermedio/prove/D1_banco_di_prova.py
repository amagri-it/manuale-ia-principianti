# Prova I.3 - Un banco di prova che non ti inganna (passo 1 del filo)
# Tre misure: (1) quanto spesso il TF-IDF trova il documento giusto; (2) due riferimenti
# banali da battere; (3) quanto ci si illude scegliendo la variante migliore sugli stessi
# dati su cui poi la si giudica.
import numpy as np
from banco import misura, CALIBRAZIONE, RAPPORTO, genera

print(
    "1) Recupero con TF-IDF standard, difficoltà 1, semi di rapporto 5-9 (media ± deviazione "
    "tra semi)"
)
# m[tipo] è una tabella: una riga per seme, tre colonne (esatta, nei primi 3, MRR)
m = misura(RAPPORTO)
for t, nome in zip("LPMV", ["lessicali", "riformulate", "confronto", "versione vigente"]):
    e, n3, r = m[t].mean(axis=0)
    s = m[t][:, 0].std(ddof=1)
    print(
        f"  {t} {nome:17s} esatta {e:.2f} ± {s:.2f}   tutti nei primi 3: {n3:.2f}   MRR {r:.2f}"
    )

print("\n2) Due riferimenti da battere: il caso e la sola forma (documento più corto)")
# Riferimento 1: un ordine a caso. Riferimento 2: sempre il documento più corto. Solo domande
# L.
rng = np.random.default_rng(0)
caso, forma = [], []
for s in RAPPORTO:
    docs, dom = genera(s)
    lung = np.array([len(d["testo"].split()) for d in docs])
    for q in dom:
        if q["tipo"] != "L":
            continue
        o_caso = rng.permutation(len(docs))
        o_forma = np.argsort(lung, kind="stable")
        caso.append({docs[j]["id"] for j in o_caso[:1]} == set(q["gold"]))
        forma.append({docs[j]["id"] for j in o_forma[:1]} == set(q["gold"]))
print(
    f"  L esatta a caso {np.mean(caso):.3f}    L esatta con il solo documento più corto "
    f"{np.mean(forma):.3f}"
)

print("\n3) La trappola della scelta: provo 6 varianti di TF-IDF e riferisco la migliore")
# Sei modi di regolare il TF-IDF. Se scelgo il migliore guardando i semi 5-9, di quanto mi
# illudo?
varianti = {
    "standard": {},
    "sublinear_tf": {"sublinear_tf": True},
    "senza accenti": {"strip_accents": "unicode"},
    "bigrammi": {"ngram_range": (1, 2)},
    "min_df=2": {"min_df": 2},
    "max_df=0.5": {"max_df": 0.5},
}


def media_L(semi, **o):
    return misura(semi, **o)["L"][:, 0].mean()


sulla_calibrazione = {n: media_L(CALIBRAZIONE, **o) for n, o in varianti.items()}
sul_rapporto = {n: media_L(RAPPORTO, **o) for n, o in varianti.items()}
# scelta: la migliore sui semi 0-4 (onesto). barare: la migliore sui semi 5-9, gli stessi su
# cui poi la giudico.
scelta = max(sulla_calibrazione, key=sulla_calibrazione.get)
barare = max(sul_rapporto, key=sul_rapporto.get)
print(
    f"  variante scelta sui semi 0-4: '{scelta}'  -> sui semi 5-9 fa {sul_rapporto[scelta]:.3f}"
)
print(
    f"  variante migliore guardando i semi 5-9: '{barare}' -> {sul_rapporto[barare]:.3f}  "
    f"(stima gonfiata dalla scelta)"
)
print(f"  media delle 6 varianti sui semi 5-9: {np.mean(list(sul_rapporto.values())):.3f}")
