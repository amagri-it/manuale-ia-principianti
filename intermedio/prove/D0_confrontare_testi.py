# Prova I.3a - Come un programma confronta due testi
# Quattro frasi di un bar inventato e una domanda. Tre tentativi:
# (1) contare le parole in comune; (2) dare più peso alle parole rare;
# (3) farlo fare alla libreria (TF-IDF e coseno).

import math, re
from sklearn.feature_extraction.text import TfidfVectorizer

frasi = [
    "il caffè costa due euro",
    "la sala apre alle otto",
    "il caffè espresso costa un euro e cinquanta",
    "il bar chiude alle venti",
]
domanda = "quanto costa il caffè"
# parole(testo) spezza un testo in parole minuscole: «Il Caffè» -> ['il', 'caffè']
parole = lambda t: re.findall(r"\w+", t.lower())

print("PASSO 1 - parole in comune (ogni parola vale 1)")
for f in frasi:
    # set(...) & set(...): le parole che stanno in tutte e due le liste
    comuni = set(parole(domanda)) & set(parole(f))
    print(f"  {len(comuni)}  {sorted(comuni)}  <- {f}")

print("\nPASSO 2 - le parole rare pesano di più")
N = len(frasi)
# nelle_frasi: per ogni parola, in quante frasi compare
nelle_frasi = {
    p: sum(p in set(parole(f)) for f in frasi) for p in set(sum((parole(f) for f in frasi), []))
}
# parola in tutte le frasi: peso 0; in una sola: peso massimo
# peso: il logaritmo di (numero di frasi / frasi in cui la parola compare)
peso = {p: math.log(N / n) for p, n in nelle_frasi.items()}
for p in parole(domanda):
    print(f"  «{p}» compare in {nelle_frasi.get(p, 0)} frasi su {N}: peso {peso.get(p, 0):.2f}")
print("  punteggio = somma dei pesi delle parole della domanda presenti nella frase")
for f in frasi:
    s = sum(peso.get(p, 0) for p in set(parole(domanda)) & set(parole(f)))
    print(f"  {s:.2f}  <- {f}")

print("\nPASSO 3 - la libreria (TF-IDF e coseno)")
# La libreria fa da sola i passi 1 e 2 e in più tiene conto della lunghezza delle frasi. D =
# le frasi trasformate in numeri, q = la domanda, q @ D.T = il coseno tra la domanda e ogni
# frase.
v = TfidfVectorizer()
D = v.fit_transform(frasi)
q = v.transform([domanda])
for f, s in sorted(zip(frasi, (q @ D.T).toarray()[0]), key=lambda x: -x[1]):
    print(f"  {s:.2f}  <- {f}")
