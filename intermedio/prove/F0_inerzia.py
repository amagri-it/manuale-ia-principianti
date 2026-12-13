# Prova I.2 - La valle stretta e l'inerzia (momentum)
# Due manopole invece di una. L'errore è una valle lunga e stretta: girare la seconda manopola
# conta 25 volte più che girare la prima. Proviamo passi diversi, con e senza inerzia.
import numpy as np


# Errore con una valle lunga e stretta: una manopola pesa 25 volte più dell'altra
# w è la coppia delle manopole: w[0] è quella «piatta», w[1] quella «ripida».
def errore(w):
    return 0.5 * (w[0] ** 2 + 25 * w[1] ** 2)


# La freccia (gradiente): di quanto cambia l'errore girando ciascuna manopola.
def gradiente(w):
    return np.array([w[0], 25 * w[1]])


# La discesa. A ogni giro la velocità v conserva una parte di quella di prima (l'inerzia) e
# aggiunge un passo contro la freccia. Con inerzia 0 è la discesa del Capitolo 2.
def discesa(passo, inerzia, giri=100):
    w, v = np.array([10.0, 1.0]), np.zeros(2)
    storia = []
    for g in range(giri):
        v = inerzia * v - passo * gradiente(w)
        w = w + v
        storia.append(errore(w))
    return w, storia


print("passo | inerzia | errore dopo 20 giri | dopo 100 giri | giri per scendere sotto 0.01")
# Sei coppie (passo, inerzia). Le prime quattro, senza inerzia, cercano il passo limite; le
# ultime due provano l'inerzia.
for passo, inerzia in (
    (0.01, 0.0),
    (0.07, 0.0),
    (0.079, 0.0),
    (0.081, 0.0),
    (0.01, 0.9),
    (0.01, 0.99),
):
    w, st = discesa(passo, inerzia, 400)
    # sotto: il primo giro in cui l'errore scende sotto 0,01 (None se in 400 giri non
    # succede)
    sotto = next((i + 1 for i, e in enumerate(st) if e < 0.01), None)
    print(
        f"{passo:5.3f} | {inerzia:7.2f} | {st[19]:19.4g} | {st[99]:13.4g} | "
        f"{sotto if sotto else 'mai (in 400)'}"
    )
