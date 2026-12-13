# Prova A.6d - Potare e quantizzare il mini-BERT della Prova A.6 (modello in avanzato/modello, seme 0)
# Potare = azzerare le manopole che pesano meno. Quantizzare = scrivere ogni manopola con meno bit.
# Cinque parti: A) dove stanno le manopole; B) potatura senza riaddestrare; C) quantizzazione,
# simulata e vera; D) riaddestrare dopo il taglio, con un controllo; E) quanto pesa il file.
# L'esame è quello della Prova A.6: le divisioni ATECO multiple di 7, mai viste in studio.
# Un solo thread, ripetibile. Uso: python3 A6d_potatura_quantizzazione.py [--file-note percorso.xlsx]

import sys, os, re, io, time, copy, random, warnings

# gli avvisi delle librerie qui non servono: li togliamo dall'output
warnings.filterwarnings("ignore")
import numpy as np, torch, torch.nn as nn
from tokenizers import BertWordPieceTokenizer
from transformers import BertForMaskedLM

QUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(QUI, "..", "..", "intermedio", "prove"))
from ateco import leggi, costruisci

# un solo thread e calcoli ripetibili, come nella Prova A.6
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True, warn_only=True)
T0 = time.time()
PERCORSO = sys.argv[sys.argv.index("--file-note") + 1] if "--file-note" in sys.argv else None

# --- dati, tokenizzatore e modello (stesse regole della Prova A.6)
righe, hash_file = leggi(PERCORSO)
docs, _ = costruisci(righe)
frasi = lambda t: [s.strip() for s in re.split(r"(?<=[.;:])\s+", t) if len(s.split()) >= 4]
studio, esame = [], []
for d in docs:
    m = re.match(r"\d+", d["id"])
    div = int(m.group()) if m else -1
    (esame if div > 0 and div % 7 == 0 else studio).extend(frasi(d["testo"]))
cartella = os.path.join(QUI, "..", "modello")
tk = BertWordPieceTokenizer(
    os.path.join(cartella, "vocab.txt"), lowercase=False, strip_accents=False
)
PAD, MASK = tk.token_to_id("[PAD]"), tk.token_to_id("[MASK]")
SPECIALI = torch.tensor(
    [tk.token_to_id(x) for x in ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]]
)


# codifica e maschera: le stesse funzioni della Prova A.6 (frasi in righe di 64 numeri; il 15%
# dei pezzi nascosto)
def codifica(lista, L=64):
    ids = [e.ids[:L] for e in tk.encode_batch(lista)]
    X = torch.full((len(ids), L), PAD)
    for i, r in enumerate(ids):
        X[i, : len(r)] = torch.tensor(r)
    return X


def maschera(X, g):
    sel = (torch.rand(X.shape, generator=g) < 0.15) & (X != PAD) & ~torch.isin(X, SPECIALI)
    Xm = X.clone()
    Xm[sel] = MASK
    return Xm, sel


# Xs: le frasi di studio; XE: le frasi d'esame
Xs, XE = codifica(studio), codifica(esame)


# misura: come nella Prova A.6. Quante volte la parola giusta è la prima proposta, e quante è
# tra le prime cinque, sugli stessi buchi (seme 123)
def misura(m, X=XE, seme=123):
    m.eval()
    g = torch.Generator().manual_seed(seme)
    Xm, sel = maschera(X, g)
    ok1 = ok5 = n = 0
    with torch.no_grad():
        for i in range(0, len(X), 256):
            lg = m(
                input_ids=Xm[i : i + 256], attention_mask=(Xm[i : i + 256] != PAD).long()
            ).logits[sel[i : i + 256]]
            y = X[i : i + 256][sel[i : i + 256]]
            t5 = lg.topk(5, -1).indices
            ok1 += (t5[:, 0] == y).sum().item()
            ok5 += (t5 == y[:, None]).any(-1).sum().item()
            n += len(y)
    return ok1 / n, ok5 / n


# carica: rilegge dal disco il modello della Prova A.6. Ogni esperimento parte da una copia
# intatta.
def carica():
    return BertForMaskedLM.from_pretrained(cartella).eval()


# peso_bytes: quanti byte occuperebbe il modello salvato in un file
def peso_bytes(m):
    # BytesIO è un file finto, in memoria: ci si salva il modello e si guarda quanto è lungo
    b = io.BytesIO()
    torch.save(m.state_dict(), b)
    return b.tell()


# base: il modello così com'è, e i suoi due voti di partenza
base = carica()
b1, b5 = misura(base)
print(
    f"file ISTAT sha256 {hash_file}; frasi di studio {len(studio)}, frasi d'esame {len(esame)}"
)
print(
    f"modello di partenza (A.6, seme 0): esame primo {b1:.3f}, primi 5 {b5:.3f}; file "
    f"{peso_bytes(base)/1e6:.2f} MB"
)


# --- A) dove stanno le manopole
# gruppo: a quale parte del modello appartiene una manopola (tabella dei pezzi, attenzione,
# rete interna...)
def gruppo(nome):
    if "word_embeddings" in nome:
        return "vettori dei pezzi di parola (tabella)"
    if "position_embeddings" in nome or "token_type" in nome or "embeddings.LayerNorm" in nome:
        return "posizioni e normalizzazione d'ingresso"
    if "attention" in nome:
        return "attenzione (2 strati)"
    if "encoder.layer" in nome:
        return "rete interna (2 strati)"
    return "testa che indovina la parola"


# named_parameters() dà ogni tabella di manopole con il suo nome; numel() ne conta i numeri
conta = {}
for n, p in base.named_parameters():
    conta[gruppo(n)] = conta.get(gruppo(n), 0) + p.numel()
tot = sum(conta.values())
print(
    "\nA) dove stanno le manopole (la tabella dei vettori è condivisa con l'uscita e contata "
    "una volta)"
)
for k, v in sorted(conta.items(), key=lambda x: -x[1]):
    print(f"  {k:42s} {v:8d}  {100*v/tot:5.1f}%")
print(f"  {'totale':42s} {tot:8d}")


# scelte: le matrici su cui lavorare, solo quelle dei due strati oppure tutte
def scelte(m, quali):
    out = []
    for n, p in m.named_parameters():
        # si lavora solo sulle matrici (tabelle a due dimensioni): le liste semplici di numeri
        # non si toccano
        if p.ndim != 2 or "token_type" in n:
            continue
        if quali == "strati" and "encoder.layer" in n:
            out.append((n, p))
        if quali == "tabella" and "word_embeddings" in n:
            out.append((n, p))
        if quali == "tutto":
            out.append((n, p))
    return out


# pota: azzera la quota indicata delle manopole più piccole in valore assoluto. Restituisce le
# maschere: 1 dove la manopola resta, 0 dove è stata azzerata.
def pota(m, quali, quota):
    # tutti: i valori assoluti di tutte le manopole scelte, in un'unica lista
    ps = scelte(m, quali)
    tutti = torch.cat([p.detach().abs().flatten() for _, p in ps])
    # soglia: il valore sotto cui cade la quota richiesta (kthvalue trova il k-esimo valore più
    # piccolo). Con quota 0 la soglia è -1: non si azzera niente
    soglia = (
        tutti.kthvalue(max(1, int(quota * len(tutti)))).values.item() if quota > 0 else -1.0
    )
    maschere = {}
    for n, p in ps:
        # mk: 1 dove la manopola supera la soglia, 0 dove no. mul_ moltiplica sul posto: le
        # manopole sotto soglia diventano zero
        mk = (p.detach().abs() > soglia).float()
        maschere[n] = mk
        with torch.no_grad():
            p.mul_(mk)
    return maschere


# azzerate: la quota di manopole a zero in tutto il modello
def azzerate(m):
    return sum((p == 0).sum().item() for _, p in m.named_parameters()) / sum(
        p.numel() for _, p in m.named_parameters()
    )


# --- B) potatura senza riaddestrare
print(
    "\nB) potatura senza riaddestrare: si azzera la quota indicata delle manopole più piccole "
    "(primo posto sull'esame / primi 5)"
)
# LIVELLI: le quote da azzerare. Per ogni scelta e ogni quota: un modello intatto, il taglio, la
# misura
LIVELLI = (0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95)
print(f"  {'quota azzerata':16s}" + "".join(f"{int(q*100):>13d}%" for q in LIVELLI))
for quali, etichetta in (
    ("strati", "solo i 2 strati"),
    ("tabella", "solo la tabella"),
    ("tutto", "tutte le matrici"),
):
    r = []
    for q in LIVELLI:
        m = carica()
        pota(m, quali, q)
        a, b = misura(m)
        r.append(f"{a:.3f}/{b:.3f}")
    print(f"  {etichetta:16s}" + "".join(f"{x:>14s}" for x in r))


# --- C) quantizzazione
# quantizza (simulata): ogni manopola viene arrotondata al più vicino di pochi livelli. I
# numeri restano scritti a 32 bit: cambia il valore, non lo spazio.
def quantizza(m, bit, quali):
    for n, p in scelte(m, quali):
        with torch.no_grad():
            # con b bit i valori possibili vanno da -livelli a +livelli (con 8 bit: da -127 a
            # 127); s è la distanza tra due valori vicini
            livelli = 2 ** (bit - 1) - 1
            s = p.abs().max() / livelli
            # ogni manopola va al valore permesso più vicino: si divide per s, si arrotonda, si
            # rimoltiplica
            p.copy_(torch.round(p / s).clamp(-livelli, livelli) * s)


print(
    "\nC) quantizzazione simulata (ogni matrice è arrotondata a 2^bit - 1 valori simmetrici "
    "attorno allo zero, poi usata come numero normale; nessun risparmio di memoria)"
)
# BIT: con quanti bit scrivere ogni manopola. Per ogni scelta: un modello intatto,
# l'arrotondamento, la misura
BIT = (8, 6, 4, 3, 2)
print(f"  {'bit':16s}" + "".join(f"{b:>14d}" for b in BIT))
for quali, etichetta in (("strati", "solo i 2 strati"), ("tutto", "tutte le matrici")):
    r = []
    for b in BIT:
        m = carica()
        quantizza(m, b, quali)
        a, c = misura(m)
        r.append(f"{a:.3f}/{c:.3f}")
    print(f"  {etichetta:16s}" + "".join(f"{x:>14s}" for x in r))
print(
    "\n   quantizzazione vera: i livelli lineari di PyTorch scritti con numeri interi a 8 bit "
    "(le tabelle di vettori restano a 32 bit)"
)
# quantize_dynamic converte davvero i livelli lineari in numeri interi a 8 bit. try/except: se
# questa versione di PyTorch non lo sa fare, si stampa l'errore e si va avanti
try:
    q = torch.ao.quantization.quantize_dynamic(carica(), {nn.Linear}, dtype=torch.qint8)
    a, c = misura(q)
    print(
        f"  esame primo {a:.3f}, primi 5 {c:.3f}; file {peso_bytes(q)/1e6:.2f} MB (prima "
        f"{peso_bytes(base)/1e6:.2f} MB)"
    )
except Exception as e:
    print(f"  ERRORE: {type(e).__name__}: {e}")


# --- D) riaddestrare dopo il taglio (la maschera resta fissa; passo fissato prima: un terzo
# di quello di A.6)
# riaddestra: qualche giro di addestramento in più. Dopo ogni passo le manopole azzerate
# tornano a zero: il taglio resta.
def riaddestra(m, maschere, epoche, lr=3e-4, seme=0):
    # anche la casualità interna del modello (dropout) è fissata
    torch.manual_seed(seme)
    m.train()
    # lo stesso ciclo della Prova A.6 (lotti da 64 frasi di lunghezza simile), con un passo più
    # piccolo
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    g = torch.Generator().manual_seed(seme)
    lung = (Xs != PAD).sum(1)
    # P: le tabelle di manopole per nome, per ritrovare quelle da rimettere a zero
    P = dict(m.named_parameters())
    for ep in range(1, epoche + 1):
        perm = torch.randperm(len(Xs), generator=g)
        gruppi = [
            sorted(perm[j : j + 3200].tolist(), key=lambda k: lung[k].item())
            for j in range(0, len(perm), 3200)
        ]
        lotti = [gr[i : i + 64] for gr in gruppi for i in range(0, len(gr), 64)]
        random.Random(seme + ep).shuffle(lotti)
        for lotto in lotti:
            xb = Xs[lotto]
            xb = xb[:, : int((xb != PAD).sum(1).max())]
            Xm, sel = maschera(xb, g)
            y = torch.where(sel, xb, torch.tensor(-100))
            m(input_ids=Xm, attention_mask=(Xm != PAD).long(), labels=y).loss.backward()
            opt.step()
            opt.zero_grad()
            with torch.no_grad():
                # le manopole potate restano a zero
                for n, mk in maschere.items():
                    P[n].mul_(mk)
    return m.eval()


print(
    "\nD) riaddestrare dopo il taglio: 3 giri sul testo di studio, con le manopole azzerate "
    "tenute a zero"
)
# il controllo: gli stessi 3 giri senza nessun taglio (maschere vuote). Dice quanto migliora il
# modello solo perché studia ancora
m = carica()
t = time.time()
riaddestra(m, {}, 3)
a, c = misura(m)
print(
    f"  {'controllo: senza tagliare':32s} 3 giri in più con lo stesso passo: {a:.3f}/{c:.3f} "
    f"({time.time()-t:.0f} s)"
)
for quali, etichetta, q in (
    ("strati", "2 strati, 80% azzerato", 0.8),
    ("tutto", "tutte le matrici, 80% azzerato", 0.8),
):
    m = carica()
    # si taglia, si misura subito (a0, c0), si riaddestra tenendo fermo il taglio, si misura di
    # nuovo
    mk = pota(m, quali, q)
    a0, c0 = misura(m)
    t = time.time()
    riaddestra(m, mk, 3)
    a, c = misura(m)
    print(
        f"  {etichetta:32s} subito dopo il taglio {a0:.3f}/{c0:.3f}; dopo 3 giri "
        f"{a:.3f}/{c:.3f} ({time.time()-t:.0f} s); manopole a zero {100*azzerate(m):.1f}%"
    )

# --- E) dimensioni: azzerare non accorcia il file finché i numeri sono scritti uno per uno
m = carica()
pota(m, "tutto", 0.8)
# nz: le manopole diverse da zero; tot_n: tutte
nz = sum((p != 0).sum().item() for p in m.parameters())
tot_n = sum(p.numel() for p in m.parameters())
print(
    f"\nE) dimensioni. Con l'80% delle matrici azzerato il file resta di "
    f"{peso_bytes(m)/1e6:.2f} MB (prima {peso_bytes(base)/1e6:.2f} MB): gli zeri occupano "
    f"posto come gli altri numeri."
)
print(
    f"   Manopole diverse da zero: {nz} su {tot_n}. Scrivere solo quelle, con il loro indice "
    f"a 4 byte, servirebbe circa {nz*8/1e6:.2f} MB (stima per calcolo: 4 byte il valore + 4 "
    f"byte l'indice)."
)
print(f"\ntempo totale {time.time()-T0:.0f} s")
