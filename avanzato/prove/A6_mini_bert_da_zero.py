# Prova A.6 - Un mini-BERT costruito da zero, senza nessun modello esterno
# Testo: le note esplicative ATECO 2025 di ISTAT (licenza CC BY 4.0, fonte ISTAT).
# Sei passi: (1) alcune divisioni si tengono fuori come esame; (2) il tokenizzatore impara i
# suoi pezzi solo dal testo di studio; (3) nasce un modello da circa 0,8 milioni di manopole,
# tutte casuali; (4) lo si addestra a indovinare le parole nascoste; (5) lo si misura su testo
# mai visto, contro un riferimento banale; (6) si ripete con metà dei dati.
# Uso: python3 A6_mini_bert_da_zero.py [--file-note percorso.xlsx] [--seme 0] [--epoche 12]
#      [--salva cartella] [--vocab vocab.txt]

import sys, re, time, random, collections, os

# le prove dell'intermedio stanno in un'altra cartella: la aggiungiamo ai posti in cui Python
# cerca i moduli, per poter importare ateco
sys.path.insert(
    0,
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "intermedio", "prove"),
)
import numpy as np, torch

# il file condiviso delle prove su ATECO (Prova I.7b)
from ateco import leggi, costruisci
# tokenizers costruisce il tokenizzatore; transformers dà l'architettura BERT, vuota: nessun
# peso già addestrato
from tokenizers import BertWordPieceTokenizer
from transformers import BertConfig, BertForMaskedLM

# arg(nome, predefinito): legge un'opzione scritta dopo il nome del programma (per esempio
# --seme 1); se non c'è, vale il predefinito
arg = lambda n, d: (
    (type(d) if d is not None else str)(sys.argv[sys.argv.index(n) + 1]) if n in sys.argv else d
)
# le opzioni del programma, con i valori che valgono se non scrivi niente
SEME, EPOCHE, PERCORSO, SALVA = (
    arg("--seme", 0),
    arg("--epoche", 12),
    arg("--file-note", None),
    arg("--salva", None),
)
# vocabolario già pronto: l'addestramento del tokenizer non è ripetibile (anche con un solo
# thread)
VOCAB = arg("--vocab", None)
# un solo thread: i risultati sono ripetibili
torch.manual_seed(SEME)
random.seed(SEME)
np.random.seed(SEME)
torch.set_num_threads(1)
# chiede a PyTorch i calcoli che danno sempre lo stesso risultato; dove non esistono, avvisa
# soltanto
torch.use_deterministic_algorithms(True, warn_only=True)
# l'ora di partenza: serve alla fine, per stampare il tempo totale
T0 = time.time()

# 1. corpus e divisioni tenute fuori (le divisioni il cui codice a due cifre è multiplo di 7
# fanno l'esame)
righe, hash_file = leggi(PERCORSO)
docs, _ = costruisci(righe)
# frasi(t): taglia un testo dopo ogni punto, punto e virgola o due punti, e tiene i pezzi di
# almeno 4 parole
frasi = lambda t: [s.strip() for s in re.split(r"(?<=[.;:])\s+", t) if len(s.split()) >= 4]
studio, esame = [], []
# per ogni documento: le cifre con cui comincia il codice dicono la divisione (per esempio 28);
# -1 se non ce ne sono
for d in docs:
    m = re.match(r"\d+", d["id"])
    div = int(m.group()) if m else -1
    # le frasi vanno all'esame se la divisione è multipla di 7, altrimenti allo studio
    (esame if div > 0 and div % 7 == 0 else studio).extend(frasi(d["testo"]))
print(
    f"file ISTAT sha256 {hash_file}; frasi di studio {len(studio)}, frasi d'esame "
    f"{len(esame)} (divisioni multiple di 7)"
)
# un controllo di onestà: quante frasi d'esame sono uguali, parola per parola, a una frase di
# studio?
viste = set(studio)
nuove_esame = [s for s in esame if s not in viste]
print(
    f"nell'esame, frasi identiche a una frase di studio: {len(esame) - len(nuove_esame)} su "
    f"{len(esame)}"
)

# 2. tokenizer addestrato solo sul testo di studio
if VOCAB:
    # lowercase=False, strip_accents=False: maiuscole e accenti restano come sono nel testo
    tk = BertWordPieceTokenizer(VOCAB, lowercase=False, strip_accents=False)
    print(f"vocabolario letto da {VOCAB}")
else:
    # l'addestramento del tokenizzatore legge da un file: scriviamo lo studio in un file
    # provvisorio, cancellato subito dopo
    open("studio_tmp.txt", "w", encoding="utf-8").write("\n".join(studio))
    tk = BertWordPieceTokenizer(lowercase=False, strip_accents=False)
    # vocab_size=3000: al massimo 3000 pezzi; min_frequency=2: un pezzo deve comparire almeno
    # due volte; special_tokens: i cinque segni di servizio ([PAD] riempie, [UNK] sta per un
    # pezzo sconosciuto, [CLS] e [SEP] aprono e chiudono la frase, [MASK] nasconde)
    tk.train(
        ["studio_tmp.txt"],
        vocab_size=3000,
        min_frequency=2,
        special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"],
    )
    os.remove("studio_tmp.txt")
# V: quanti pezzi ha il vocabolario; PAD e MASK: i numeri che corrispondono ai segni [PAD] e
# [MASK]
V, PAD, MASK = tk.get_vocab_size(), tk.token_to_id("[PAD]"), tk.token_to_id("[MASK]")
# SPECIALI: i numeri dei cinque segni di servizio, che non vanno mai nascosti
SPECIALI = torch.tensor(
    [tk.token_to_id(x) for x in ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]]
)


# codifica: ogni frase diventa una riga di 64 numeri (gli id dei suoi pezzi); le frasi corte
# si riempiono con [PAD]
def codifica(lista, L=64):
    # encode_batch trasforma ogni frase nella lista dei numeri dei suoi pezzi; [:L] tiene i
    # primi 64
    ids = [e.ids[:L] for e in tk.encode_batch(lista)]
    # una tabella tutta di [PAD], una riga per frase; poi ogni riga riceve all'inizio i suoi
    # numeri
    X = torch.full((len(ids), L), PAD)
    for i, r in enumerate(ids):
        X[i, : len(r)] = torch.tensor(r)
    return X


# maschera: nasconde a caso il 15% dei pezzi (mai i riempitivi né i segni speciali). Xm = le
# frasi con i buchi, sel = dove sono i buchi.
def maschera(X, g):
    # torch.rand dà un numero a caso tra 0 e 1 per ogni casella: è sotto 0,15 circa una volta su
    # sette. & vuol dire «e», ~ vuol dire «non»: restano fuori i riempitivi e i segni speciali
    sel = (torch.rand(X.shape, generator=g) < 0.15) & (X != PAD) & ~torch.isin(X, SPECIALI)
    # una copia delle frasi, con [MASK] al posto dei pezzi scelti; l'originale X resta intatto:
    # serve per sapere la risposta
    Xm = X.clone()
    Xm[sel] = MASK
    return Xm, sel


print(
    f"vocabolario {V}; esempio: «{studio[0][:70]}» -> {tk.encode(studio[0][:70]).tokens[:12]}"
)


# 3. il modello: tutto casuale all'inizio
def nuovo_modello():
    # lo stesso seme prima di ogni nascita: i numeri casuali di partenza sono sempre gli stessi
    torch.manual_seed(SEME)
    # hidden_size=128: ogni pezzo è descritto da 128 numeri; num_hidden_layers=2: due strati;
    # num_attention_heads=4: quattro teste di attenzione per strato; intermediate_size=512: la
    # larghezza della rete dentro ogni strato; max_position_embeddings=64: frasi di 64 pezzi al
    # massimo
    return BertForMaskedLM(
        BertConfig(
            vocab_size=V,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
            max_position_embeddings=64,
        )
    )


# numel() conta i numeri di una tabella del modello: la somma di tutte le tabelle sono le
# manopole
print(f"parametri: {sum(p.numel() for p in nuovo_modello().parameters())/1e6:.2f} milioni")


# 4-5. addestramento e misura
# indovina: per ogni buco, le 5 proposte più probabili del modello
def indovina(m, X, sel, Xm):
    # no_grad: qui il modello si usa, non impara. logits: per ogni posizione, un punteggio per
    # ogni pezzo del vocabolario; [sel] tiene solo le posizioni nascoste
    with torch.no_grad():
        lg = m(input_ids=Xm, attention_mask=(Xm != PAD).long()).logits[sel]
    # topk(5): i cinque pezzi con il punteggio più alto, dal migliore
    return lg.topk(5, -1).indices


# misura: quante volte la parola giusta è la prima proposta (ok1) o tra le prime cinque (ok5).
# I buchi dell'esame sono sempre gli stessi (seme 123).
def misura(m, X, seme=123):
    # eval(): modo «uso» (Prova A.0); in fondo train() rimette il modo «studio»
    m.eval()
    g = torch.Generator().manual_seed(seme)
    Xm, sel = maschera(X, g)
    ok1 = ok5 = n = 0
    # 256 frasi per volta, per non riempire la memoria
    for i in range(0, len(X), 256):
        t5 = indovina(m, X[i : i + 256], sel[i : i + 256], Xm[i : i + 256])
        # y: le parole vere che stavano sotto i buchi
        y = X[i : i + 256][sel[i : i + 256]]
        # t5[:, 0] è la prima proposta. Nella riga dopo, y[:, None] mette le risposte in
        # colonna, per confrontarle con tutte e cinque le proposte: any(-1) è vero se almeno una
        # è giusta
        ok1 += (t5[:, 0] == y).sum().item()
        ok5 += (t5 == y[:, None]).any(-1).sum().item()
        n += len(y)
    m.train()
    return ok1 / n, ok5 / n, n


# addestra: il ciclo del Capitolo 2, a gruppi di 64 frasi. Per ogni gruppo: nascondi, fai
# indovinare, misura l'errore (loss), gira le manopole (opt.step).
def addestra(X, etichetta, mostra=()):
    m = nuovo_modello()
    m.train()
    # AdamW è il metodo che gira le manopole: lr=1e-3 è il passo (Capitolo 2); weight_decay=0.01
    # le tiene piccole
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.01)
    g = torch.Generator().manual_seed(SEME)
    t = time.time()
    # lunghezza: per ogni frase, quanti pezzi veri ha (senza il riempimento)
    lunghezza = (X != PAD).sum(1)
    for ep in range(1, EPOCHE + 1):
        # a ogni epoca le frasi si rimescolano: perm è il nuovo ordine
        perm = torch.randperm(len(X), generator=g)
        # frasi di lunghezza simile nello stesso gruppo
        gruppi = [
            sorted(perm[j : j + 3200].tolist(), key=lambda k: lunghezza[k].item())
            for j in range(0, len(perm), 3200)
        ]
        # ogni gruppo si divide in lotti da 64 frasi; poi i lotti si rimescolano tra loro
        lotti = [gr[i : i + 64] for gr in gruppi for i in range(0, len(gr), 64)]
        random.Random(SEME + ep).shuffle(lotti)
        for lotto in lotti:
            # si taglia il riempimento inutile: molto più veloce
            xb = X[lotto]
            xb = xb[:, : int((xb != PAD).sum(1).max())]
            # buchi nuovi a ogni passaggio: il modello non rivede mai la stessa frase con gli
            # stessi buchi
            Xm, sel = maschera(xb, g)
            # y: la parola vera dove c'è un buco, -100 altrove. -100 è il segnale convenuto per
            # «qui non contare l'errore»
            y = torch.where(sel, xb, torch.tensor(-100))
            # il modello prova a indovinare e calcola l'errore (loss); backward() calcola per
            # ogni manopola la freccia, cioè da che parte girarla (Capitolo 4)
            m(input_ids=Xm, attention_mask=(Xm != PAD).long(), labels=y).loss.backward()
            # step() gira le manopole di un passo; zero_grad() cancella le frecce, pronte per il
            # lotto dopo
            opt.step()
            opt.zero_grad()
        # alle epoche scelte, un controllo sull'esame
        if ep in mostra:
            a, b, n = misura(m, XESAME)
            print(
                f"  {etichetta}, epoca {ep:2d} ({time.time()-t:3.0f} s): esame primo {a:.3f}, "
                f"primi 5 {b:.3f} (su {n} parole nascoste)"
            )
    return m


# Il riferimento banale: proporre sempre le 5 parole più frequenti dello studio
Xs, XESAME = codifica(studio), codifica(esame)
# freq: quante volte compare ogni pezzo nello studio, esclusi riempitivi e segni speciali
freq = collections.Counter(Xs[(Xs != PAD) & ~torch.isin(Xs, SPECIALI)].tolist())
piu = [i for i, _ in freq.most_common(5)]
# gli stessi buchi che userà misura() (seme 123): il confronto è sulle stesse parole nascoste
g = torch.Generator().manual_seed(123)
Xm, sel = maschera(XESAME, g)
y = XESAME[sel]
print(
    f"\nriferimento banale (indovinare sempre le parole più frequenti dello studio): primo "
    f"{np.mean([v == piu[0] for v in y.tolist()]):.3f}, primi 5 "
    f"{np.mean([v in piu for v in y.tolist()]):.3f}; a caso: {1/V:.4f}"
)
print("\nA) mini-BERT addestrato su tutto lo studio")
# le epoche a cui stampare un controllo: 1, 2, 4, metà corsa e l'ultima
mostra = tuple(sorted({1, 2, 4, EPOCHE // 2, EPOCHE}))
modello = addestra(Xs, "tutto lo studio", mostra)
# facoltativo: salva modello e vocabolario per guardarli da vicino
if SALVA:
    os.makedirs(SALVA, exist_ok=True)
    modello.save_pretrained(SALVA)
    tk.save_model(SALVA)
    print(f"modello e vocabolario salvati in {SALVA}")

print("\nB) frasi già viste nello studio contro frasi nuove (stesso modello)")
for nome, lista in (
    ("identiche a una di studio", [s for s in esame if s in viste]),
    ("nuove", nuove_esame),
):
    if lista:
        a, b, n = misura(modello, codifica(lista))
        print(
            f"  {nome:26} ({len(lista):4d} frasi): primo {a:.3f}, primi 5 {b:.3f} su {n} "
            f"parole nascoste"
        )

print("\nC) esempi di frasi nuove dell'esame (una parola nascosta a caso, seme fisso)")
# Cinque frasi nuove, una parola intera nascosta in ciascuna: che cosa propone il modello?
r = random.Random(1)
modello.eval()
for s in r.sample(nuove_esame, 5):
    # parole intere
    e = tk.encode(s)
    tt = e.tokens
    # pos: le posizioni che contengono una parola intera di almeno 4 lettere (il pezzo dopo non
    # comincia con ##, quindi la parola non continua)
    pos = [
        i
        for i, t in enumerate(tt)
        if t.isalpha() and len(t) > 3 and (i + 1 == len(tt) or not tt[i + 1].startswith("##"))
    ]
    # frase senza parole adatte, o più lunga di 64 pezzi: si passa alla prossima
    if not pos or len(e.ids) > 64:
        continue
    # si sceglie una posizione a caso, si ricorda la parola vera e al suo posto si mette [MASK]
    p = r.choice(pos)
    x = torch.tensor([e.ids])
    vero = tk.id_to_token(e.ids[p])
    x[0, p] = MASK
    # le tre proposte più probabili per quella posizione
    with torch.no_grad():
        t3 = modello(input_ids=x).logits[0, p].topk(3).indices.tolist()
    print(
        f"  «{' '.join(t for t in tk.encode(s).tokens[:16] if t not in ('[CLS]','[SEP]'))} "
        f"...»  nascosta: {vero:12} proposte: {[tk.id_to_token(i) for i in t3]}"
    )
modello.train()

print("\nD) il costo della scala: metà delle frasi di studio contro tutte (stesse epoche)")
# Lo stesso addestramento con metà delle frasi, scelte a caso
metà = Xs[
    torch.randperm(len(Xs), generator=torch.Generator().manual_seed(SEME))[: len(Xs) // 2]
]
m2 = addestra(metà, "metà dello studio", (EPOCHE,))
print(f"\ntempo totale {time.time()-T0:.0f} s (limite del libro: 300 s su 2 CPU)")
