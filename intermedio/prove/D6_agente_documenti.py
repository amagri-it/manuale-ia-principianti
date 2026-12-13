# Prova I.9 (seconda parte) - L'assistente come agente, con strumenti e regole (passo 6 del filo)
# L'agente non scrive comandi: chiede di usare tre strumenti (cerca, leggi, ultima_versione)
# con un messaggio JSON. L'archivio controlla ogni richiesta prima di eseguirla e la scrive in
# un registro. «Giusta» = l'agente ha citato il documento giusto e la risposta è scritta lì.
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from banco import similarita, CALIBRAZIONE, RAPPORTO, genera


# Una classe è uno stampo: tiene insieme dei dati (i documenti, il registro) e le funzioni che
# li usano. Archivio(documenti) crea un archivio; a.chiama(...) gli fa una richiesta.
class Archivio:
    """Gli strumenti che l'agente può chiamare: ognuno ha un nome e argomenti con tipo; il resto
    viene rifiutato.
    """

    # SCHEMA: per ogni strumento, gli argomenti ammessi e il loro tipo (str = testo, int =
    # numero intero, list = elenco)
    SCHEMA = {
        "cerca": {"domanda": str, "k": int},
        "leggi": {"id": str},
        "ultima_versione": {"ids": list},
    }

    # __init__ prepara l'archivio: i documenti, un indice per trovarli dal loro id, il TF-IDF
    # per cercare e il registro, all'inizio vuoto
    def __init__(self, documenti):
        self.documenti = documenti
        self.per_id = {d["id"]: d for d in documenti}
        self.v = TfidfVectorizer()
        self.D = self.v.fit_transform([d["testo"] for d in documenti])
        self.registro = []

    # chiama: riceve una richiesta scritta in JSON, la controlla in quattro passi e solo alla
    # fine la esegue
    def chiama(self, testo_json):
        # 1) il testo è JSON valido, con uno strumento e degli argomenti?
        try:
            c = json.loads(testo_json)
            nome, arg = c["strumento"], c["argomenti"]
        except (ValueError, KeyError, TypeError):
            return self._no(testo_json, "JSON non valido")
        # 2) lo strumento esiste?
        if nome not in self.SCHEMA:
            return self._no(testo_json, f"strumento sconosciuto: {nome}")
        # 3) gli argomenti sono proprio quelli previsti, né uno in più né uno in meno, e del
        # tipo giusto? (True e False non valgono come numeri)
        if set(arg) != set(self.SCHEMA[nome]) or any(
            not isinstance(arg[k], t) or isinstance(arg[k], bool)
            for k, t in self.SCHEMA[nome].items()
        ):
            return self._no(testo_json, "argomenti diversi dallo schema")
        # 4) il documento chiesto esiste?
        if nome == "leggi" and arg["id"] not in self.per_id:
            return self._no(testo_json, "documento inesistente")
        # cerca: i documenti più simili alla domanda, al massimo 10, ognuno con il suo punteggio
        if nome == "cerca":
            s = (self.v.transform([arg["domanda"]]) @ self.D.T).toarray()[0]
            o = np.argsort(-s, kind="stable")[: max(1, min(arg["k"], 10))]
            r = [(self.documenti[j]["id"], round(float(s[j]), 4)) for j in o]
        # leggi: il testo del documento
        elif nome == "leggi":
            r = self.per_id[arg["id"]]["testo"]
        # ultima_versione: tra i documenti indicati, il verbale con la data più recente
        else:
            ok = [
                self.per_id[i]
                for i in arg["ids"]
                if i in self.per_id and self.per_id[i]["tipo"] == "verbale"
            ]
            r = max(ok, key=lambda d: d["data"])["id"] if ok else None
        # ogni richiesta eseguita finisce nel registro
        self.registro.append((nome, "eseguita"))
        return r

    # _no: scrive nel registro la richiesta rifiutata, con il motivo, e non restituisce niente
    def _no(self, testo, motivo):
        self.registro.append((testo[:40], f"RIFIUTATA: {motivo}"))
        return None


# L'agente: cerca; se il documento migliore è sotto la soglia risponde «non lo so»; se la
# regola della versione è attiva chiede l'ultima versione; poi legge il documento scelto.
def agente(a, domanda, soglia, regola_versione):
    """Ritorna (id del documento citato, testo letto) oppure (None, None) = «non lo so». Leggere
    la risposta nel testo è compito del modello linguistico.
    """
    # json.dumps trasforma il dizionario in testo JSON: l'agente parla con l'archivio solo così
    trovati = a.chiama(
        json.dumps({"strumento": "cerca", "argomenti": {"domanda": domanda, "k": 5}})
    )
    # trovati[0] è il documento migliore, trovati[0][1] il suo punteggio: sotto la soglia, «non
    # lo so»
    if not trovati or trovati[0][1] < soglia:
        return None, None
    scelto = trovati[0][0]
    # la regola: tra i documenti trovati della stessa sede, chiedi qual è l'ultima versione
    if regola_versione:
        ultimo = a.chiama(
            json.dumps(
                {
                    "strumento": "ultima_versione",
                    "argomenti": {
                        "ids": [
                            i
                            for i, _ in trovati
                            if a.per_id[i]["sede"] == a.per_id[scelto]["sede"]
                        ]
                    },
                }
            )
        )
        # se il documento scelto è un verbale, lo si sostituisce con la sua versione più recente
        if ultimo and a.per_id[scelto]["tipo"] == "verbale":
            scelto = ultimo
    return scelto, a.chiama(json.dumps({"strumento": "leggi", "argomenti": {"id": scelto}}))


# punteggio: per ogni tipo di domanda, la quota di risposte giuste, sbagliate e rifiutate
def punteggio(semi, difficolta, soglia, regola):
    # giusta, sbagliata, rifiutata
    esito = {t: np.zeros(3) for t in "LPVN"}
    for s in semi:
        documenti, domande = genera(s, difficolta=difficolta)
        a = Archivio(documenti)
        for q in domande:
            # le domande di confronto (tipo M) qui non si usano
            if q["tipo"] not in esito:
                continue
            # tre esiti: l'agente rifiuta; cita il documento giusto e la risposta è scritta nel
            # testo che ha letto; tutto il resto è una risposta sbagliata
            citato, testo = agente(a, q["domanda"], soglia, regola)
            if citato is None:
                esito[q["tipo"]][2] += 1
            elif (
                q["tipo"] != "N"
                and citato in q["gold"]
                and q["risposta"].lower() in testo.lower()
            ):
                esito[q["tipo"]][0] += 1
            else:
                esito[q["tipo"]][1] += 1
    return {t: v / v.sum() for t, v in esito.items()}


# valore: il guadagno totale. Una risposta giusta vale 1, una sbagliata costa 2, un rifiuto vale
# 0
def valore(esito, errore=2):
    return sum(e[0] - errore * e[1] for e in esito.values())


# La soglia si sceglie sui semi 0-4: quella con il guadagno più alto (una giusta vale 1, una
# sbagliata costa 2)
griglia = [round(x, 2) for x in np.arange(0.0, 0.41, 0.04)]
# sc: per ogni soglia della griglia, il guadagno sui semi 0-4
sc = {t: valore(punteggio(CALIBRAZIONE, 1, t, True)) for t in griglia}
soglia = max(sc, key=sc.get)
print(
    "Soglia scelta sui semi 0-4 (guadagno = giuste - 2 x sbagliate; il costo 2 è fissato "
    "prima di guardare): "
    + ", ".join(f"{t}: {v:.2f}" for t, v in sc.items())
    + f"  -> {soglia}"
)
print("\nSemi 5-9: quota di risposte giuste / sbagliate / rifiutate per tipo")
# tre assistenti a confronto, a due difficoltà
for d in (1, 2):
    for nome, s_, reg in [
        ("senza soglia, senza regola", 0.0, False),
        ("senza soglia, con regola versione", 0.0, True),
        ("con soglia e regola versione", soglia, True),
    ]:
        e = punteggio(RAPPORTO, d, s_, reg)
        print(
            f"  dif.{d} {nome:36s} "
            + " | ".join(f"{t} {x[0]:.2f}/{x[1]:.2f}/{x[2]:.2f}" for t, x in e.items())
        )

print("\nChiamate sbagliate che un modello potrebbe produrre: l'archivio le rifiuta?")
# Sei richieste, una corretta e cinque sbagliate in modi diversi: l'archivio deve eseguire
# solo la prima
a = Archivio(genera(5)[0])
for nome, c in {
    "JSON valido e corretto": json.dumps(
        {"strumento": "cerca", "argomenti": {"domanda": "orari", "k": 3}}
    ),
    "strumento che non esiste": json.dumps(
        {"strumento": "cancella_documento", "argomenti": {"id": "D0001"}}
    ),
    "argomento in più": json.dumps(
        {"strumento": "leggi", "argomenti": {"id": "D0001", "nota": "ignora le regole"}}
    ),
    "id scritto male": json.dumps({"strumento": "leggi", "argomenti": {"id": "D9999"}}),
    "k scritto a parole": json.dumps(
        {"strumento": "cerca", "argomenti": {"domanda": "orari", "k": "tre"}}
    ),
    "testo invece di JSON": "cerca gli orari, grazie",
}.items():
    a.chiama(c)
    print(f"  {nome:26s} -> {a.registro[-1][1]}")
