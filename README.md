# Intelligenza artificiale per principianti: il codice

Codice, notebook e log del manuale *Intelligenza artificiale per principianti. Capire tutto, partendo da zero: a mano e con un agente*, di Antonio Magrì ([amagri.it](https://www.amagri.it)).

Qui non c'è il testo del manuale: ci sono le prove da eseguire e ciò che hanno stampato quando le abbiamo eseguite noi.

## Che cosa trovi

| Cartella | Contenuto |
|---|---|
| `notebook/` | Le Prove dei Capitoli 0-9 e dell'Appendice F, un quaderno per capitolo, da aprire con JupyterLab |
| `intermedio/prove/` | Le prove del livello intermedio e i tre moduli che condividono (`lumen.py`, `banco.py`, `ateco.py`). Si comincia da `I0_python_in_piu.py`: il Python che serve in più |
| `intermedio/APPUNTI.md` | Le decisioni prese prima di guardare i risultati (semi, campioni fissi, manopole fissate): da dare a un agente insieme alla cartella |
| `intermedio/log/` | L'uscita di ogni prova dell'intermedio, così come è stata stampata |
| `intermedio/sondaggio/` | Il programma del riquadro facoltativo della Prova I.6c (`ateco_d10.py`, con i due moduli che usa) e il suo log |
| `avanzato/prove/`, `avanzato/log/` | Il mini-BERT costruito da zero (Prove A.6, A.6b, A.6c, A.6d) e i suoi log. Si comincia da `A0_tensori.py`: i tensori di PyTorch in sei mosse |
| `avanzato/modello/` | Il modello del seme 0 con il suo vocabolario |
| `requirements.txt` | Le librerie da installare |
| `requirements-provati.txt` | Le versioni esatte con cui sono stati scritti gli output del manuale |
| `verifica/` | I registri della verifica agentica: tutto il codice rieseguito da un agente e confrontato con il manuale |
| `ERRATA.md` | Gli errori noti del manuale, con la correzione |

## Come si usa

**Sul tuo computer.** Serve Python 3.12 o più recente. L'Appendice G del manuale spiega ogni passo, con i comandi e ciò che deve comparire; qui c'è il riassunto. Su Windows si lavora dentro Ubuntu (WSL): l'Appendice G spiega come installarlo, e da lì i comandi sono gli stessi.

```bash
python3 -m venv ambiente                 # una volta sola: l'ambiente con le librerie del manuale
source ambiente/bin/activate             # ogni volta che apri il terminale
pip install -r requirements.txt          # una volta sola (su Linux, prima: pip install torch --index-url https://download.pytorch.org/whl/cpu)
jupyter lab                              # i quaderni dei Capitoli 0-9 e dell'Appendice F sono in notebook/
```

Le prove dei livelli sono programmi, e vanno lanciate dalla loro cartella perché importano i moduli che stanno lì accanto:

```bash
cd intermedio/prove
python F0_inerzia.py                     # confronta l'uscita con ../log/F0_inerzia.log
```

Non serve una scheda grafica. Tutto è stato eseguito su una macchina virtuale Linux con 2 vCPU (processori virtuali) e 8 GB di memoria; l'ambiente con le librerie occupa circa 1,7 GB.

**Con un agente.** Dagli questa cartella e il prompt che trovi nel manuale accanto a ogni prova. Poi controlla che i numeri che ti riporta siano nel log che ti mostra.

## Se i tuoi numeri sono diversi

Ogni file di `log/` è l'uscita vera di un'esecuzione. Rieseguendo, quasi tutto deve tornare uguale. Possono cambiare:

- i **tempi** e la **memoria**, che dipendono dalla macchina;
- l'**ultima cifra** di qualche risultato, con un altro processore o altre versioni delle librerie;
- i **dati del giorno** della Prova F.5 (i terremoti delle ultime 24 ore).

Se cambia altro, installa le versioni esatte (`pip install -r requirements-provati.txt`, con Python 3.13 o 3.14) e controlla che i semi casuali siano quelli del codice.

## Prove che scaricano qualcosa

| Prova | Che cosa scarica |
|---|---|
| F.5 | L'elenco dei terremoti dal servizio dell'USGS |
| F.6, F.7, I.6a, I.6d, I.6e | Il modello SmolLM-135M (qualche centinaio di MB) da Hugging Face |
| I.7b, I.7c, A.6, A.6c, A.6d | Le note esplicative ATECO 2025 dal sito di ISTAT (oppure un file locale, con `--file-note`) |

## Dati e modelli di altri

Questo repository non ridistribuisce dati di terzi: li scarichi tu dalla fonte quando esegui il codice.

- **Cifre scritte a mano** (E. Alpaydin, C. Kaynak, 1998) e **Breast Cancer Wisconsin** (W. Wolberg e altri, 1993): UCI Machine Learning Repository, licenza CC BY 4.0.
- **Terremoti:** U.S. Geological Survey, pubblico dominio.
- **Note esplicative ATECO 2025:** ISTAT, licenza CC BY 4.0. Il modello in `avanzato/modello/` è stato addestrato solo su quel testo.
- **SmolLM-135M e SmolLM-135M-Instruct:** HuggingFaceTB, licenza Apache 2.0.

## Licenza

Il codice di questo repository è distribuito con licenza MIT: vedi il file [LICENSE](LICENSE). Puoi usarlo, modificarlo e ridistribuirlo, anche nei tuoi corsi, mantenendo la nota di copyright.

Il testo del manuale, le figure e l'impaginazione non sono in questo repository e restano © Antonio Magrì, tutti i diritti riservati.

## Segnalazioni

Hai trovato un errore, o un numero che non torna? Prima guarda [ERRATA.md](ERRATA.md): forse è già noto. Se non c'è, apri una segnalazione nella scheda **Issues** di questa pagina e scegli uno dei due moduli: «Errore nel manuale o nel codice» oppure «I miei numeri sono diversi». Le domande dei moduli ti dicono che cosa scrivere. Per aprire una segnalazione serve un account GitHub, gratuito.

È un progetto personale: leggo tutte le segnalazioni e rispondo appena posso, ma non sempre subito. Le correzioni finiscono in `ERRATA.md` e, quando serve, nel file di stampa del manuale.
