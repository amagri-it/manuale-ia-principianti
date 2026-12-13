# Appunti dei livelli intermedio e avanzato

Le decisioni prese **prima** di guardare i risultati. Un agente non ricorda niente da una sessione
all'altra: se gli dai la cartella, dagli anche questo file. Ogni voce rimanda alla prova in cui la
decisione è spiegata.

## Il filo dell'assistente (Prove I.3, I.4, I.7, I.8, I.9)

- I documenti sono inventati: li genera `intermedio/prove/lumen.py`. Per ogni domanda si sa qual è
  il documento giusto.
- **Semi.** Da 0 a 4 per scegliere (varianti, soglie), da 5 a 9 per riferire i risultati. Non si
  mescolano (`banco.py`).
- **Prova I.4.** Rifiutare costa 1; sbagliare costa 2, 3, 5 oppure 10. Si ipotizza che nell'uso
  reale l'80% delle domande abbia una risposta. Sono numeri inventati, fissati prima.
- **Prova I.9.** La soglia di rifiuto si sceglie sui semi 0-4, con una risposta giusta che vale 1
  e una sbagliata che costa 2.

## Le note ATECO 2025 di ISTAT (Prove I.6c, I.7b, I.7c, A.6-A.6d)

- Fonte: ISTAT, note esplicative della classificazione ATECO 2025, licenza CC BY 4.0. Il file non
  è in questa cartella: le prove lo scaricano dal sito dell'ISTAT, oppure lo leggono dal disco con
  `--file-note`.
- **Campione fisso.** 150 domande di esclusione, sempre le stesse: il loro hash è `8dfe231d3c2a`
  e ogni prova lo stampa. Se l'hash è diverso, non stai usando le stesse domande.
- **Riquadro della Prova I.6c.** 150 domande di inclusione e 150 di esclusione (hash del campione
  `a1a86754f13b`); nella miscela il significato pesa 0,7 e le parole 0,3, peso scelto su altri dati.
- **Prova I.7c.** Le due manopole di BM25 sono fissate ai valori di uso comune: k1 = 1,5 e
  b = 0,75. La tabella con altri valori è calcolata dopo e non serve a scegliere.

## Il mini-BERT (Prove A.6-A.6d)

- **Esame.** Le divisioni ATECO il cui codice a due cifre è multiplo di 7 non entrano mai nello
  studio. Le parole nascoste dell'esame sono sempre le stesse (seme 123).
- **Vocabolario.** Si usa quello salvato in `avanzato/modello/vocab.txt`, con l'opzione `--vocab`:
  l'addestramento del tokenizzatore non dà lo stesso vocabolario a ogni esecuzione.
- **Ripetibilità.** Un solo thread. Semi provati: 0, 1 e 2. Il modello salvato è quello del seme 0.
- **Prova A.6d.** Il passo del riaddestramento è un terzo di quello della Prova A.6, fissato prima.
