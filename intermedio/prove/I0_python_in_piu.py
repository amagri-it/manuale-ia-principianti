# Prova I.0 - Il Python che ti serve in più
# Undici pezzi di Python che il Capitolo 0 non ha spiegato e che trovi nei programmi dei livelli.
# Ogni pezzo stampa il suo risultato: confrontalo con l'output scritto nel manuale.
import sys
import numpy as np

voti = [28, 30, 18, 25]
nomi = ["Anna", "Luca", "Sara", "Ugo"]

print("1. Più valori in una riga sola")
# due variabili, due valori, nello stesso ordine
minimo, massimo = min(voti), max(voti)
print("   minimo e massimo:", minimo, massimo)

print("2. Un ciclo for scritto in una riga (comprensione di lista)")
# si legge: «tieni v, per ogni v nei voti, se v è almeno 25»
alti = [v for v in voti if v >= 25]
doppi = [v * 2 for v in voti]
print("   voti alti:", alti, "| voti raddoppiati:", doppi)

print("3. Il dizionario: una rubrica che da un nome dà un valore")
# la stessa scrittura compatta, con nome: valore
registro = {n: v for n, v in zip(nomi, voti)}
print("   registro:", registro)
print("   il voto di Sara:", registro["Sara"])
print("   il voto di Zoe, che non c'è (allora vale 0):", registro.get("Zoe", 0))

print("4. L'insieme (set): valori senza doppioni, da confrontare")
frase = set("il caffè costa due euro".split())
domanda = set("quanto costa il caffè".split())
print("   parole in comune:", sorted(frase & domanda))

print("5. lambda: una funzione piccola, scritta dove serve")
# è come scrivere: def doppio(x): return x * 2
doppio = lambda x: x * 2
print("   doppio(21):", doppio(21))
print("   chi ha il voto più alto:", max(registro, key=registro.get))
print("   in ordine di voto:", sorted(registro.items(), key=lambda coppia: -coppia[1]))

print("6. enumerate numera; next prende il primo che va bene")
for posizione, nome in enumerate(nomi, 1):
    print(f"   {posizione}. {nome}")
print("   il primo sotto 20:", next((n for n, v in registro.items() if v < 20), None))
print("   il primo sopra 30:", next((n for n, v in registro.items() if v > 30), None))

print("7. I numeri dentro le stringhe, con il formato")
media = sum(voti) / len(voti)
print(
    f"   due decimali {media:.2f} | uno {media:.1f} | in colonna [{28:5d}] | quota {3 / 4:.0%}"
)

print("8. numpy: una tabella di numeri")
# 4 righe (una per alunno), 2 colonne (voto, presenze)
tabella = np.array([[28, 10], [30, 5], [18, 2], [25, 9]])
print("   prima colonna:", tabella[:, 0], "| ultima riga:", tabella[-1])
print("   media di ogni colonna:", tabella.mean(axis=0))
print("   voti di chi ha almeno 5 presenze:", tabella[tabella[:, 1] >= 5][:, 0])
print("   @ moltiplica e somma, come un neurone:", np.array([1, 2, 3]) @ np.array([10, 20, 30]))

print("9. try: provare una cosa che può fallire, senza fermare il programma")
for testo in ("42", "quarantadue"):
    try:
        print("   numero letto:", int(testo))
    except ValueError:
        print(f"   «{testo}» non è un numero: vado avanti lo stesso")

print("10. class: uno stampo che tiene insieme dei dati e le funzioni che li usano")


class Contatore:
    # che cosa c'è dentro quando nasce
    def __init__(self):
        self.quanti = 0

    # una funzione che usa i dati di dentro (self = «questo contatore»)
    def conta(self, parola):
        self.quanti += 1
        return f"{self.quanti}: {parola}"


c = Contatore()
print("   " + c.conta("uno"), "|", c.conta("due"))

print("11. sys.argv: le parole scritte dopo il nome del programma")
print("   opzioni ricevute:", sys.argv[1:])
