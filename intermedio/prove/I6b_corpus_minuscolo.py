# Prova I.6b - Come si impara a prevedere la parola dopo
# Un testo di 36 parole e un modello di 272 manopole: per ogni parola impara quale viene dopo.
# In fondo si calcola, contando le coppie, il minimo sotto cui l'errore non può scendere.
# Niente da scaricare.
import torch, torch.nn as nn, time

testo = (
    "il gatto dorme sul divano . il gatto mangia il pesce . il cane dorme sul tappeto . "
    "il cane mangia la carne . il gatto beve il latte . il cane beve l' acqua ."
).split()
# voc: le parole diverse, in ordine alfabetico; idx: il numero di ogni parola. X = ogni parola
# del testo, Y = la parola che la segue.
voc = sorted(set(testo))
idx = {w: i for i, w in enumerate(voc)}
X = torch.tensor([idx[a] for a in testo[:-1]])
Y = torch.tensor([idx[b] for b in testo[1:]])
print(f"{len(testo)} parole, {len(voc)} diverse, {len(X)} coppie (parola -> parola seguente)")


# prob(m, a): le probabilità che il modello m dà a ogni parola dopo la parola a
def prob(m, a):
    with torch.no_grad():
        return torch.softmax(m(torch.tensor([idx[a]])), -1)[0]


torch.manual_seed(0)
t0 = time.time()
# Il modello: 8 numeri per ogni parola (Embedding), poi uno strato che li trasforma in 16
# punteggi, uno per ogni parola possibile
m = nn.Sequential(nn.Embedding(len(voc), 8), nn.Linear(8, len(voc)))
o = torch.optim.Adam(m.parameters(), lr=0.05)
f = nn.CrossEntropyLoss()
print(f"errore atteso a caso (ln {len(voc)}) = {torch.log(torch.tensor(float(len(voc)))):.3f}")
# 300 giri: prevedi, misura l'errore, gira le manopole (il ciclo del Capitolo 2). Ogni tanto
# stampiamo l'errore e le tre parole più probabili dopo «il».
for ep in range(0, 301):
    if ep in (0, 10, 50, 100, 300):
        print(
            f"epoca {ep:3d} | errore {f(m(X), Y).item():.3f} | dopo 'il': "
            + ", ".join(
                f"{voc[i]} {p*100:.0f}%"
                for p, i in zip(*[t.tolist() for t in torch.topk(prob(m, "il"), 3)])
            )
        )
    o.zero_grad()
    f(m(X), Y).backward()
    o.step()
print("\nDopo 'gatto' (nel testo: dorme, mangia, beve ciascuna 1 volta):")
for p, i in zip(*[t.tolist() for t in torch.topk(prob(m, "gatto"), 4)]):
    print(f"   {voc[i]:8s} {p*100:5.1f}%")
import collections, math

# Il minimo teorico: contiamo quante volte ogni parola è seguita da ciascun'altra. Dove il
# testo stesso è incerto (dopo «il» viene «gatto» oppure «cane»), nessun modello può esserne
# sicuro.
c = collections.Counter(zip(testo[:-1], testo[1:]))
d = collections.Counter(testo[:-1])
minimo = -sum(n * math.log(n / d[a]) for (a, b), n in c.items()) / len(X)
print(f"Minimo teorico dell'errore su questo testo (contando le coppie): {minimo:.3f}")
print(f"Manopole: {sum(p.numel() for p in m.parameters())} | tempo {time.time()-t0:.1f} s")
