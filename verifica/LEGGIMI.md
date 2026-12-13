# La verifica agentica: i registri

Il manuale propone di fare ogni prova in due modi, a mano e con un agente, e di non credere a un agente sulla parola: la prima domanda di controllo è «ha eseguito davvero?». Qui ci sono i registri della verifica fatta su questo stesso manuale da un agente, cioè un assistente AI con una macchina propria, il 12 e il 13 dicembre 2026.

L'agente ha rieseguito il codice e ha confrontato ogni output con quello scritto nel manuale o con il log dell'autore. Ha eseguito il **codice**, non i prompt dei riquadri «Modalità agentica».

| File | Che cosa contiene |
|---|---|
| `macchina_12dic.txt` | La macchina e le versioni delle librerie: macchina virtuale Linux con 2 vCPU (processori virtuali), 8 GB di memoria, nessuna scheda grafica |
| `base_12dic.log` | I 41 blocchi di codice del livello base e dell'Appendice F, uno per riga: codice di uscita, secondi, esito del confronto con l'output atteso |
| `lora_12dic.log` | Il progetto LoRA dell'Appendice F (Prova F.7 ed esercizi EF.1-EF.3), eseguito a parte perché tre blocchi dipendono da lui: codice di uscita, secondi, picco di memoria |
| `numeri_citati_12dic.log` | 60 numeri citati nelle soluzioni degli esercizi e nei riquadri agentici, ricalcolati: scritto nel manuale e ottenuto |
| `intermedio_12dic.log` | Le 16 prove dell'intermedio che non scaricano modelli: confronto con i log dell'autore |
| `modelli_e_avanzato_12dic.json` | Le 3 prove dell'intermedio con un modello linguistico e le prove dell'avanzato (la A.6 con tre semi) |
| `ambiente_pulito_13dic.txt` | Il livello base rieseguito in un ambiente nuovo, con le librerie più recenti: ogni riga diversa dal manuale |

## Come leggerli

- `rc 0` vuol dire che il programma è arrivato in fondo senza errori. L'unico `rc 1` del livello base è voluto: è l'esempio della Prova 0.1 che provoca un errore apposta.
- «IDENTICO» o `"identico_byte": true`: l'output è uguale carattere per carattere.
- `"identico_salvo_tempi": true`: cambiano solo i secondi e la memoria, che dipendono dalla macchina.
- Nella Prova A.6 le 6 righe diverse sono righe vuote: il log dell'autore non le ha. I numeri coincidono.
- Le righe diverse che restano sono dichiarate nel manuale: i tempi, la memoria, l'identificativo dei processi e i due numeri delle Prove 4.5 e 6.4.

## Che cosa non c'è

- I prompt dei riquadri agentici non sono stati dati a un agente in questa verifica.
- Su macOS, e dentro Windows, il codice non è stato eseguito.
- Dopo il 12 dicembre i programmi dei livelli hanno ricevuto commenti e una nuova impaginazione, senza cambiare le istruzioni: il controllo è stato fatto sull'albero sintattico, e rieseguendo i programmi contro i loro log.

Per rifare tu la verifica: l'Appendice G del manuale spiega come eseguire ogni cosa sul tuo computer.
