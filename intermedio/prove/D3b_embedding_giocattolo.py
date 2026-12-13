# Prova I.6c - Un embedding giocattolo
# Ogni parola diventa DUE numeri, scritti da noi: quanto ha a che fare con cibo e bevande, e
# quanto con movimento, luoghi e tempo. Una frase è la media dei punti delle sue parole; due
# frasi si confrontano con il coseno. Un modello vero questi numeri li impara da moltissimo
# testo, e ne usa centinaia per parola.

import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# asse 1: «ha a che fare con cibo e bevande»; asse 2: «ha a che fare con movimento, luoghi,
# tempo»
punti = {
    "caffè": (0.9, 0.0),
    "espresso": (0.9, 0.0),
    "verdure": (0.8, 0.1),
    "ortofrutta": (0.8, 0.1),
    "consegna": (0.1, 0.8),
    "porta": (0.1, 0.7),
    "martedì": (0.0, 0.6),
    "apre": (0.1, 0.6),
    "bar": (0.5, 0.5),
    "otto": (0.0, 0.5),
    "costa": (0.2, 0.2),
    "euro": (0.2, 0.1),
}
documenti = [
    "ortofrutta consegna il martedì",
    "il bar apre alle otto",
    "il caffè espresso costa un euro",
]
domande = ["chi porta verdure", "quanto costa il caffè"]

parole = lambda t: re.findall(r"\w+", t.lower())


# Il punto di una frase: la media dei punti delle parole che conosciamo
def vettore(testo):
    # le parole che non conosciamo non contano
    v = [punti[p] for p in parole(testo) if p in punti]
    return np.mean(v, axis=0) if v else np.zeros(2)


# Il coseno: 1 se i due punti stanno nella stessa direzione, 0 se non hanno niente in comune
def coseno(a, b):
    n = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / n) if n else 0.0


print("Ogni parola è un punto (cibo/bevande, movimento/tempo):")
for p, (x, y) in punti.items():
    print(f"  {p:11} ({x:.1f}, {y:.1f})")
# Per confronto: il punteggio per parole (TF-IDF) della Prova I.3a, sugli stessi documenti
tf = TfidfVectorizer().fit(documenti)
D = tf.transform(documenti)
for d in domande:
    print(f"\nDomanda: «{d}»")
    lessicale = (tf.transform([d]) @ D.T).toarray()[0]
    print("  per parole (TF-IDF)        :", " | ".join(f"{s:.2f}" for s in lessicale))
    print(
        "  per significato (giocattolo):",
        " | ".join(f"{coseno(vettore(d), vettore(x)):.2f}" for x in documenti),
    )
print("\nOrdine dei documenti: ", " | ".join(documenti))
