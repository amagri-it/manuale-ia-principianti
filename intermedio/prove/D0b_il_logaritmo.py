# Prova I.3a (prima parte) - Il logaritmo: contare gli zeri
# Tre tabelline: che cos'è il logaritmo, come fa pesare di più le parole rare, come entra
# nell'esempio delle frodi del Capitolo 4.

import math

print("numero   zeri (math.log10)   logaritmo naturale (math.log)")
# 1. math.log10 conta gli zeri; math.log conta allo stesso modo, con un'altra unità di misura
for n in (1, 10, 100, 1000, 10000):
    print(f"{n:6d}   {math.log10(n):17.1f}   {math.log(n):28.2f}")

print("\nTF-IDF: 1000 frasi, il peso di una parola è log(1000 / frasi in cui compare)")
# 2. Più la parola è rara (compare in poche frasi), più pesa: ma non mille volte di più
for k in (1, 10, 100, 1000):
    print(f"  la parola compare in {k:4d} frasi: peso {math.log(1000 / k):.2f}")

print("\nFrodi (Capitolo 4): nel punteggio entra 1,1 * log(importo)")
# 3. Un importo cento volte più grande raddoppia il contributo, non lo centuplica
for euro in (100, 10000):
    print(f"  importo {euro:6d} euro: contributo {1.1 * math.log(euro):.2f}")
