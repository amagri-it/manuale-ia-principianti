---
language: it
license: cc-by-4.0
library_name: transformers
pipeline_tag: fill-mask
tags:
  - bert
  - fill-mask
  - from-scratch
  - didactic
  - ateco
---

# mini-bert-ateco-da-zero

Un piccolo BERT (0,81 milioni di parametri) addestrato **da zero**, senza partire da nessun modello esistente, sulle note esplicative della classificazione ATECO 2025. È il modello costruito nel capitolo A.6 (livello avanzato) del manuale «Intelligenza artificiale per principianti».

**Non è adatto a nessuno scopo pratico.** Serve a capire come si costruisce un modello linguistico e quanto poco, o quanto, impara da un testo breve. Non capisce l'italiano in generale.

## Dati

Note esplicative della *Classificazione delle attività economiche ATECO 2025*, ISTAT, licenza CC BY 4.0. Fonte: ISTAT. Il testo è stato diviso in frasi; i dati non sono ridistribuiti in questo repository. 10.418 frasi di studio, 1.839 frasi d'esame (le divisioni ATECO con codice a due cifre multiplo di 7 sono tenute fuori e usate solo per l'esame).

## Architettura e addestramento

- Tokenizzatore WordPiece con vocabolario di 3000 pezzi, addestrato solo sul testo di studio (maiuscole e accenti mantenuti).
- BERT con 2 strati, 4 teste di attenzione, 128 numeri per pezzo di parola, 64 pezzi al massimo per frase.
- Obiettivo: indovinare le parole nascoste (15% delle parole, mascherate intere).
- AdamW, tasso di apprendimento 0,001, 12 giri sul testo, gruppi da 64 frasi, seme 0, CPU, un thread, circa 5 minuti.

## Risultati (log nel repository del manuale)

Sul testo d'esame, mai visto. Il checkpoint di questo repository è il **seme 0**.

| Seme | Primo posto | Primi 5 |
|---|---|---|
| 0 | 29,1% | 44,1% |
| 1 | 29,9% | 44,6% |
| 2 | 30,0% | 44,9% |

Riferimento banale (indovinare sempre le parole più frequenti dello studio): 7,7% e 23,3%. Sulle frasi d'esame identiche a una frase di studio il seme 0 indovina il 49,8% delle parole, su quelle nuove il 27,3%: una parte del risultato è memoria.

## Limiti

Il testo è breve, burocratico e ripetitivo. Il modello conosce lo stile delle note, non il mondo: per «Coltivazione di [MASK] e ortaggi» propone parole sbagliate. Non è stato provato su nessun compito. I numeri non valgono per modelli più grandi o altri tipi di testo.

## Come usarlo

```python
import torch
from tokenizers import BertWordPieceTokenizer
from transformers import BertForMaskedLM

tk = BertWordPieceTokenizer("vocab.txt", lowercase=False, strip_accents=False)
modello = BertForMaskedLM.from_pretrained(".").eval()
ids = torch.tensor([tk.encode("Fabbricazione di prodotti in [MASK] e sughero").ids])
with torch.no_grad():
    logits = modello(input_ids=ids).logits[0]
pos = (ids[0] == tk.token_to_id("[MASK]")).nonzero()[0, 0]
print([tk.id_to_token(i) for i in logits[pos].topk(5).indices.tolist()])
```

## Ripetibilità

L'addestramento del tokenizzatore non dà lo stesso vocabolario a ogni esecuzione, nemmeno con lo stesso seme: per questo `vocab.txt` fa parte del modello. Con quel vocabolario l'addestramento è ripetibile al bit su CPU a un thread (due esecuzioni del seme 0 danno pesi identici).

## Codice e log

https://github.com/amagri-it/manuale-ia-principianti (cartella `avanzato/`).

## Come citare i dati

ISTAT, *Classificazione delle attività economiche ATECO 2025 – Note esplicative*, licenza CC BY 4.0.
