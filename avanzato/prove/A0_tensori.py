# Prova A.0 - I tensori di PyTorch in sei mosse
# Le sei scritture che tornano in tutti i programmi del livello avanzato, su una tabella di
# 3 frasi e 4 posizioni. Ogni mossa stampa il suo risultato.
import torch

# 3 frasi, 4 posizioni; ogni numero è un pezzo di parola, 0 è il riempimento
X = torch.tensor([[5, 8, 2, 0], [7, 3, 0, 0], [9, 4, 6, 1]])
print("1. forma (righe, colonne):", tuple(X.shape), "| le prime due righe:", X[:2].tolist())

print("2. una fetta: tutte le righe, solo le prime 3 colonne:", X[:, :3].tolist())

# una maschera è una tabella di vero/falso grande come X
vere = X != 0
print("3. maschera «qui non c'è riempimento»:", vere.int().tolist())
print("   pezzi veri per frase:", vere.sum(1).tolist())

print("4. scegliere con la maschera, X[vere]:", X[vere].tolist())

# un generatore con il seme: la stessa scelta «a caso» a ogni esecuzione
g = torch.Generator().manual_seed(123)
nascosti = (torch.rand(X.shape, generator=g) < 0.5) & vere
Xm = X.clone()
Xm[nascosti] = 99
print("5. nascondere a caso, con il seme 123 (99 = buco):", Xm.tolist())
print("   le risposte da indovinare, X[nascosti]:", X[nascosti].tolist())

# un modello ha due stati: train (impara) ed eval (viene solo usato)
m = torch.nn.Linear(4, 2)
with torch.no_grad():
    y = m(X.float())
print("6. un modello usato senza calcolare le frecce: forma dell'uscita", tuple(y.shape))
print("   sta imparando?", m.training, "| dopo m.eval():", m.eval().training)
