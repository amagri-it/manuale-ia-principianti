# Prova A.6b - Guardare dentro il mini-BERT della Prova A.6 (modello in avanzato/modello, seme 0)
# 1) Per alcune parole, le parole più vicine: quelle i cui 128 numeri puntano nella stessa
#    direzione (coseno).
# 2) Sei frasi scritte a mano, non prese dal testo, con una parola nascosta. Sono esempi da
#    leggere, non una misura.

import torch, re
from transformers import BertForMaskedLM, BertTokenizerFast
import os

# D: la cartella dove la Prova A.6 ha salvato il modello e il vocabolario
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "modello")
from tokenizers import BertWordPieceTokenizer

# il tokenizzatore, con lo stesso vocabolario dell'addestramento
tk = BertWordPieceTokenizer(D + "/vocab.txt", lowercase=False, strip_accents=False)
# from_pretrained rilegge il modello dal disco; eval() lo mette nel modo «uso»
m = BertForMaskedLM.from_pretrained(D).eval()
# E: la tabella con i 128 numeri di ogni pezzo di parola. Ogni riga viene portata a lunghezza
# 1, così il prodotto tra due righe è già il coseno.
E = m.bert.embeddings.word_embeddings.weight.detach()
# norm(dim=1): la lunghezza di ogni riga; keepdim=True la tiene in colonna, così la divisione
# avviene riga per riga
E = E / E.norm(dim=1, keepdim=True)
# voc: da pezzo a numero; inv: da numero a pezzo
voc = {t.rstrip("\n"): i for i, t in enumerate(open(D + "/vocab.txt", encoding="utf-8"))}
inv = {i: t for t, i in voc.items()}
print("== 1. Parole vicine nello spazio degli embedding (coseno, solo parole intere) ==")
# dieci parole scelte da noi, di settori diversi
for w in [
    "fabbricazione",
    "commercio",
    "servizi",
    "animali",
    "legno",
    "ospedale",
    "trasporto",
    "coltivazione",
    "vendita",
    "metalli",
]:
    # una parola che il tokenizzatore spezza in più pezzi non ha una riga sua nella tabella: si
    # avvisa e si passa oltre
    if w not in voc:
        print(f"{w}: non nel vocabolario")
        continue
    # s: il coseno tra la parola w e tutti i pezzi del vocabolario; top: i sei più vicini,
    # solo parole intere
    s = E @ E[voc[w]]
    # argsort(descending=True) mette i pezzi dal più vicino al più lontano; si scartano la
    # parola stessa e i pezzi che non sono parole di sole lettere minuscole
    top = [
        inv[i]
        for i in s.argsort(descending=True).tolist()
        if i != voc[w] and re.fullmatch(r"[a-zà-ù]+", inv[i])
    ][:6]
    print(f"{w:15s} -> {top}")
print("\n== 2. Frasi scritte a mano (NON dal corpus), una parola nascosta ==")
# sei frasi nello stile del testo, ma scritte da noi: [MASK] segna la parola da indovinare
fr = [
    "Fabbricazione di prodotti in [MASK] e sughero",
    "Commercio all'ingrosso di [MASK] vivi",
    "Coltivazione di [MASK] e ortaggi",
    "Servizi di [MASK] per la persona",
    "Attività di [MASK] di edifici",
    "Trasporto di merci su [MASK]",
]
for f in fr:
    # la frase diventa una riga di numeri; le parentesi quadre in più fanno una tabella di una
    # riga sola, come vuole il modello
    ids = torch.tensor([tk.encode(f).ids])
    # lg: per ogni posizione della frase, un punteggio per ogni pezzo del vocabolario
    with torch.no_grad():
        lg = m(input_ids=ids).logits[0]
    # p: la posizione del buco [MASK] nella frase
    p = (ids[0] == voc["[MASK]"]).nonzero()[0, 0]
    # le cinque proposte più probabili per la posizione del buco
    print(f"{f}\n   -> {[inv[i] for i in lg[p].topk(5).indices.tolist()]}")
