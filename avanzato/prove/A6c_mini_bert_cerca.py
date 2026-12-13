# Prova A.6c - Il mini-BERT usato per cercare, contro TF-IDF e BM25
# Le stesse 150 domande di esclusione delle Prove I.7b e I.7c. Il mini-BERT non è nato per
# cercare: lo mettiamo alla prova lo stesso. Due modi di ricavare un vettore da una frase,
# fissati PRIMA di guardare i risultati e riportati tutti e due:
#   statici     = la media dei 128 numeri di ogni pezzo (Prova A.6b), senza guardare il contesto
#   contestuali = la media dell'ultimo strato del modello, dove ogni pezzo tiene conto degli altri
# Un documento è la media dei vettori delle sue frasi (il modello legge al massimo 64 pezzi
# per volta). Uso: python3 A6c_mini_bert_cerca.py [--file-note percorso.xlsx]

import sys, os, re, json, hashlib
import numpy as np, torch
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from tokenizers import BertWordPieceTokenizer
from transformers import BertForMaskedLM

# QUI: la cartella di questo programma. Da qui si raggiungono le prove dell'intermedio (per
# importare ateco) e il modello salvato
QUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(QUI, "..", "..", "intermedio", "prove"))
from ateco import leggi, costruisci, domande_esclusione

torch.set_num_threads(1)

# il file di ISTAT: quello indicato dopo --file-note; senza l'opzione, leggi() lo scarica dal
# sito di ISTAT
percorso = sys.argv[sys.argv.index("--file-note") + 1] if "--file-note" in sys.argv else None
righe, hash_file = leggi(percorso)
docs, note = costruisci(righe)
dom = domande_esclusione(docs, note)
# tre liste: i codici dei documenti, le domande, i testi dei documenti
ids = [d["id"] for d in docs]
qs = [q["domanda"] for q in dom]
testi = [d["testo"] for d in docs]
# impronta: l'hash delle 150 domande. Se è lo stesso, le domande sono le stesse.
impronta = hashlib.sha256(
    json.dumps(dom, ensure_ascii=False, sort_keys=True).encode()
).hexdigest()[:12]
print(
    f"file ISTAT sha256 {hash_file}; {len(docs)} documenti; {len(dom)} domande; "
    f"hash del campione {impronta}"
)

# --- i due riferimenti, ricalcolati qui con le stesse formule delle Prove I.7b e I.7c
# TF-IDF: fit_transform impara il vocabolario dai documenti e li trasforma in vettori; transform
# fa lo stesso con le domande. Il prodotto @ dà una tabella: una riga per domanda, una colonna
# per documento
tf = TfidfVectorizer(sublinear_tf=True)
S_tfidf = (tf.fit_transform(testi) @ tf.transform(qs).T).T.toarray()
# BM25, con le due manopole fissate prima (Prova I.7c). F: quante volte ogni parola compare in
# ogni documento
K1, B = 1.5, 0.75
cv = CountVectorizer()
F = cv.fit_transform(testi).tocsc().astype(float)
# N: quanti documenti; df: in quanti documenti compare ogni parola; idf: le parole rare pesano
# di più; lung: la lunghezza di ogni documento
N = F.shape[0]
df = np.asarray((F > 0).sum(axis=0)).ravel()
idf = np.log(1 + (N - df + 0.5) / (df + 0.5))
lung = np.asarray(F.sum(axis=1)).ravel()
# tocoo(): la tabella scritta come elenco di (riga, colonna, valore), per calcolare il peso di
# ogni casella non vuota
F = F.tocoo()
# W: il peso BM25 di ogni parola in ogni documento. Una parola ripetuta conta di più, ma sempre
# meno (K1); un documento lungo viene penalizzato (B)
W = csr_matrix(
    (
        idf[F.col]
        * F.data
        * (K1 + 1)
        / (F.data + K1 * (1 - B + B * lung[F.row] / lung.mean())),
        (F.row, F.col),
    ),
    shape=F.shape,
)
# della domanda conta solo quali parole contiene (> 0): il punteggio di un documento è la somma
# dei pesi di quelle parole
S_bm25 = (((cv.transform(qs) > 0).astype(float)) @ W.T).toarray()

# --- il mini-BERT
# il modello e il vocabolario salvati dalla Prova A.6
cartella = os.path.join(QUI, "..", "modello")
tk = BertWordPieceTokenizer(
    os.path.join(cartella, "vocab.txt"), lowercase=False, strip_accents=False
)
# il modello legge al massimo 64 pezzi: il resto di una frase più lunga si taglia
tk.enable_truncation(64)
modello = BertForMaskedLM.from_pretrained(cartella).eval()
# modello.bert: il modello senza la testa che indovina le parole; qui servono solo i vettori
bert = modello.bert
SPECIALI = {tk.token_to_id(x) for x in ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]")}


# vettori: un vettore per frase, nel modo scelto. x = gli id dei pezzi, m = quali posizioni
# sono vere e quali riempimento.
def vettori(frasi, modo, lotto=256):
    out = []
    for i in range(0, len(frasi), lotto):
        # un lotto di frasi diventa liste di numeri; L è la lunghezza della più lunga
        enc = [tk.encode(f).ids for f in frasi[i : i + lotto]]
        L = max(len(e) for e in enc)
        # le liste corte si allungano con zeri fino a L (0 è il numero di [PAD]); m segna con 1
        # le posizioni vere e con 0 il riempimento
        x = torch.tensor([e + [0] * (L - len(e)) for e in enc])
        m = torch.tensor([[1] * len(e) + [0] * (L - len(e)) for e in enc])
        # util: le posizioni che entrano nella media
        util = m.clone()
        # niente [CLS], [SEP], [PAD], [UNK] nella media
        for s in SPECIALI:
            util[x == s] = 0
        with torch.no_grad():
            # h: i vettori dei pezzi. Statici: la riga della tabella per ogni pezzo.
            # Contestuali: l'uscita dell'ultimo strato, dove ogni pezzo ha già «guardato» gli
            # altri
            h = (
                bert.embeddings.word_embeddings(x)
                if modo == "statici"
                else bert(input_ids=x, attention_mask=m).last_hidden_state
            )
        # la media sulle sole posizioni utili: si azzerano le altre (h * u), si somma lungo la
        # frase e si divide per quante sono. clamp(min=1) evita la divisione per zero
        u = util.unsqueeze(-1).float()
        out.append(((h * u).sum(1) / u.sum(1).clamp(min=1)))
    return torch.cat(out)


# vettori_documenti: ogni documento si divide in frasi; il suo vettore è la media dei vettori
# delle frasi
def vettori_documenti(modo):
    frasi, idx = [], []
    # idx ricorda, per ogni frase, da quale documento viene
    for j, t in enumerate(testi):
        parti = [s.strip() for s in re.split(r"(?<=[.;:])\s+", t) if s.strip()] or [t]
        frasi += parti
        idx += [j] * len(parti)
    v = vettori(frasi, modo)
    idx = torch.tensor(idx)
    # index_add_ somma i vettori delle frasi nella riga del loro documento; bincount conta le
    # frasi di ogni documento. Somma diviso numero = media
    somma = torch.zeros(len(testi), v.shape[1]).index_add_(0, idx, v)
    return somma / torch.bincount(idx, minlength=len(testi)).unsqueeze(1)


# norm: porta ogni vettore a lunghezza 1, così il prodotto tra due vettori è il coseno
norm = lambda v: v / v.norm(dim=1, keepdim=True).clamp(min=1e-9)
S, VD = {}, {}
# per ciascun modo: VD sono i vettori dei documenti; S è la tabella delle somiglianze, una riga
# per domanda e una colonna per documento
for modo in ("statici", "contestuali"):
    VD[modo] = norm(vettori_documenti(modo))
    S[modo] = (norm(vettori(qs, modo)) @ VD[modo].T).numpy()


# misure: esatta, top-3 e MRR sulle domande scelte (tutte, se quali è None)
def misure(Sx, quali=None):
    rg = []
    for i in (range(len(dom)) if quali is None else quali):
        # ordine: i codici dei documenti dal più simile al meno simile; poi la posizione (da 1)
        # del codice giusto
        ordine = [ids[j] for j in np.argsort(-Sx[i], kind="stable")]
        rg.append(ordine.index(dom[i]["gold"][0]) + 1)
    r = np.array(rg)
    # esatta: il giusto è primo; top-3: è tra i primi tre; MRR: la media di 1/posizione
    return np.mean(r == 1), np.mean(r <= 3), np.mean(1 / r), len(r)


# Le domande si dividono in due gruppi: quelle il cui codice giusto sta in una divisione mai
# letta in studio (multipla di 7) e le altre
# diviso(i): la divisione (le prime cifre) del codice giusto della domanda i
diviso = lambda i: int(re.match(r"\d+", dom[i]["gold"][0]).group())
mai_visti = [i for i in range(len(dom)) if diviso(i) % 7 == 0]
visti = [i for i in range(len(dom)) if diviso(i) % 7 != 0]
print(
    f"\nSistemi a confronto (risposta = codice a cui rimanda la nota). A caso: esatta "
    f"{1/len(docs):.4f}"
)
print(
    f"{'':32s}  tutte le 150            codice in una divisione NON letta ({len(mai_visti)})  "
    f" codice in una divisione letta ({len(visti)})"
)
for nome, Sx in (
    ("TF-IDF", S_tfidf),
    ("BM25", S_bm25),
    ("mini-BERT, vettori statici", S["statici"]),
    ("mini-BERT, vettori contestuali", S["contestuali"]),
):
    # tre misure per ogni metodo: tutte le domande, quelle su divisioni mai lette, quelle su
    # divisioni lette
    t, m, v = misure(Sx), misure(Sx, mai_visti), misure(Sx, visti)
    print(
        f"{nome:32s}  esatta {t[0]:.2f}, top-3 {t[1]:.2f}, MRR {t[2]:.2f}   esatta "
        f"{m[0]:.2f}, top-3 {m[1]:.2f}   esatta {v[0]:.2f}, top-3 {v[1]:.2f}"
    )

# --- controllo di buon funzionamento: se la domanda è una frase PRESA DAL DOCUMENTO stesso
# (testo letto in studio), il metodo deve ritrovarlo
import random

# Per il controllo: 150 documenti letti in studio e, per ciascuno, una sua frase usata come
# domanda
r = random.Random(1)
# letti: i documenti delle divisioni lette in studio (non multiple di 7)
letti = [
    j
    for j in range(len(docs))
    if re.match(r"\d+", ids[j]) and int(re.match(r"\d+", ids[j]).group()) % 7 != 0
]
scelti = r.sample(letti, 150)
frasi_c = []
for j in scelti:
    parti = [
        x.strip() for x in re.split(r"(?<=[.;:])\s+", testi[j]) if len(x.split()) >= 4
    ] or [testi[j]]
    # per ogni documento scelto, la frase a metà del testo fa da domanda
    frasi_c.append(parti[len(parti) // 2])


# rango_c: per ogni domanda di controllo, la posizione (da 1) del suo documento nella classifica
def rango_c(Sx):
    return np.array(
        [
            (np.argsort(-Sx[i], kind="stable") == scelti[i]).nonzero()[0][0] + 1
            for i in range(len(scelti))
        ]
    )


# Sc: le tabelle delle somiglianze per le domande di controllo, una per metodo
Sc = {
    "TF-IDF": (tf.transform(frasi_c) @ tf.transform(testi).T).toarray(),
    "BM25": (((cv.transform(frasi_c) > 0).astype(float)) @ W.T).toarray(),
}
for modo in ("statici", "contestuali"):
    Sc["mini-BERT, vettori " + modo] = (norm(vettori(frasi_c, modo)) @ VD[modo].T).numpy()
print(
    "\nControllo: la domanda è una frase presa dal documento (150 documenti di divisioni "
    "lette). Il documento giusto è il primo?"
)
for nome, Sx in Sc.items():
    rg = rango_c(Sx)
    print(f"{nome:32s}  esatta {np.mean(rg == 1):.2f}, top-10 {np.mean(rg <= 10):.2f}")
