# Prova I.5 - Quali cifre si confondono, e l'aumento dei dati (data augmentation)
# Due reti uguali: una studia le foto così come sono, l'altra anche le stesse foto spostate di
# un pixel a sinistra e a destra. All'esame le foto arrivano spostate di -2, -1, 0, +1, +2 pixel.
import time, numpy as np, torch, torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

# Le 1797 cifre del Capitolo 5: 8 x 8 pixel, valori portati tra 0 e 1; 80% studio, 20% esame
X, y = load_digits(return_X_y=True)
X = (X / 16).reshape(-1, 8, 8)
Xs, Xe, ys, ye = train_test_split(X, y, test_size=0.2, random_state=42)


# sposta le immagini di dx pixel (colonne vuote ai lati)
def sposta(A, dx):
    B = np.zeros_like(A)
    if dx > 0:
        B[:, :, dx:] = A[:, :, :-dx]
    elif dx < 0:
        B[:, :, :dx] = A[:, :, -dx:]
    else:
        B = A.copy()
    return B


# T(...) prepara le foto per PyTorch: numeri decimali, forma (quante foto, 1 canale, 8, 8)
T = lambda A: torch.tensor(A, dtype=torch.float32).reshape(-1, 1, 8, 8)


# La rete convoluzionale della Prova 5.2, addestrata per 30 giri a gruppi di 64 foto. r = la
# rete, o = chi gira le manopole (Adam), f = la misura dell'errore.
def allena(Xtr, ytr, seme=0):
    torch.manual_seed(seme)
    Y = torch.tensor(ytr)
    Tr = T(Xtr)
    r = nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(128, 10),
    )
    o = torch.optim.Adam(r.parameters(), lr=0.01)
    f = nn.CrossEntropyLoss()
    for _ in range(30):
        idx = torch.randperm(len(Tr))
        for i in range(0, len(Tr), 64):
            b = idx[i : i + 64]
            o.zero_grad()
            f(r(Tr[b]), Y[b]).backward()
            o.step()
    return r


# La cifra prevista è la lampadina più accesa (argmax)
def prevedi(r, A):
    with torch.no_grad():
        return r(T(A)).argmax(1).numpy()


t0 = time.time()
# Rete 1: studia le foto così come sono
normale = allena(Xs, ys)
# Aumento: ogni foto di studio compare spostata di -1, 0 e +1 pixel
Xa = np.concatenate([sposta(Xs, d) for d in (-1, 0, 1)])
ya = np.concatenate([ys, ys, ys])
aumentata = allena(Xa, ya)
print(f"Studio: {len(Xs)} foto | con aumento: {len(Xa)} foto")
print("\nesame con spostamento | rete normale | rete con aumento")
for d in (-2, -1, 0, 1, 2):
    E = sposta(Xe, d)
    print(
        f"{d:>21d} px | {np.mean(prevedi(normale, E) == ye)*100:11.2f}% | "
        f"{np.mean(prevedi(aumentata, E) == ye)*100:15.2f}%"
    )
# Quali cifre si confondono nella rete normale con lo spostamento di 1 pixel?
C = confusion_matrix(ye, prevedi(normale, sposta(Xe, 1)), labels=range(10))
np.fill_diagonal(C, 0)
coppie = sorted(
    ((C[i, j], i, j) for i in range(10) for j in range(10) if i != j), reverse=True
)[:5]
print("\nErrori più frequenti della rete normale (foto spostate di 1 pixel): vera -> prevista")
for n, i, j in coppie:
    print(f"  {i} -> {j}: {n} volte")
# Per ogni cifra: la quota di foto di quella cifra che la rete sbaglia
rec = [
    (
        1
        - confusion_matrix(ye, prevedi(normale, sposta(Xe, 1)), labels=range(10))[i, i]
        / (ye == i).sum()
    )
    * 100
    for i in range(10)
]
print("Errore per cifra (%):", " ".join(f"{i}:{e:.0f}" for i, e in enumerate(rec)))
print(f"Tempo totale {time.time()-t0:.1f} s")
