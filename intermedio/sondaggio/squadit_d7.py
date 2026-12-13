# -*- coding: utf-8 -*-
"""squadit_d7.py - D7: il problema è algoritmico? Embedding multilingue (recupero) e BERT italiano (lettore) su SQuAD-it.

Usa SOLO le righe dello split «test»: il lettore BERT è addestrato sul train di SQuAD-it, e valutarlo su paragrafi del train gonfierebbe i numeri.
Uso: python squadit_d7.py           (scarica dati e modelli)
     python squadit_d7.py --finto   (prova del codice con sostituti banali: nessun numero è valido)
"""
import sys, time, platform, hashlib, re, string
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
import squadit_prove as sp
from squadit_prove import p, costruisci

FINTO = "--finto" in sys.argv
EMBEDDING = ["intfloat/multilingual-e5-small", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"]   # nomi dalla memoria dell'autore: da verificare
LETTORE = "antoniocappiello/bert-base-italian-uncased-squad-it"                                                  # visto nei risultati di ricerca dell'autore

def carica_embedding():
    if FINTO:
        from sklearn.decomposition import TruncatedSVD
        class Finto:
            nome = "FINTO (SVD su TF-IDF)"
            def codifica(self, testi, tipo):
                if not hasattr(self, "v"): self.v = TfidfVectorizer().fit(testi); self.s = TruncatedSVD(20, random_state=0).fit(self.v.transform(testi))
                x = self.s.transform(self.v.transform(testi)); return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)
        return Finto()
    from sentence_transformers import SentenceTransformer
    for nome in EMBEDDING:
        try:
            m = SentenceTransformer(nome, device="cpu")
            class E5:
                def __init__(s, m, nome): s.m, s.nome, s.e5 = m, nome, "e5" in nome
                def codifica(s, testi, tipo):
                    pre = ("query: " if tipo == "q" else "passage: ") if s.e5 else ""
                    return s.m.encode([pre + t for t in testi], batch_size=32, normalize_embeddings=True, show_progress_bar=False)
            return E5(m, nome)
        except Exception as e: p(f"[embedding] {nome} non caricato: {type(e).__name__}: {str(e)[:150]}")
    raise RuntimeError("nessun modello di embedding disponibile")

ELECTRA = "anakin87/electra-italian-xxl-cased-squad-it"       # indicato dall'autore (scheda: EM 66,0 / F1 77,5 secondo gli autori del modello)

def lettore_a_mano(modello, tokenizer, max_len=384, stride=128, max_risposta=30):
    """Lettore estrattivo scritto a mano: la funzione «question-answering» di transformers è stata rimossa (log 2).
    Spezza il paragrafo in finestre, calcola per ogni parola la probabilità di essere l'inizio e la fine della risposta,
    sceglie la coppia (inizio, fine) più probabile; ritorna (testo della risposta, probabilità della coppia)."""
    import torch
    modello.eval()
    def lettore(domanda, contesto):
        enc = tokenizer(domanda, contesto, truncation="only_second", max_length=max_len, stride=stride,
                        return_overflowing_tokens=True, return_offsets_mapping=True, padding=True, return_tensors="pt")
        offs = enc["offset_mapping"]; chiavi = [k for k in ("input_ids", "attention_mask", "token_type_ids") if k in enc]
        with torch.no_grad(): out = modello(**{k: enc[k] for k in chiavi})
        migliore = ("", 0.0)
        for w in range(enc["input_ids"].shape[0]):
            ctx = [i for i, sid in enumerate(enc.sequence_ids(w)) if sid == 1]          # posizioni dei token del paragrafo
            if not ctx: continue
            ps = torch.softmax(out.start_logits[w][ctx], dim=0); pe = torch.softmax(out.end_logits[w][ctx], dim=0)
            for i in torch.topk(ps, min(20, len(ctx))).indices.tolist():
                for j in torch.topk(pe, min(20, len(ctx))).indices.tolist():
                    if i <= j < i + max_risposta and float(ps[i] * pe[j]) > migliore[1]:
                        migliore = (contesto[int(offs[w][ctx[i]][0]):int(offs[w][ctx[j]][1])], float(ps[i] * pe[j]))
        return migliore
    return lettore

def carica_lettori():
    """Prova a caricare tutti i lettori candidati; ritorna la lista di (nome, funzione). I fallimenti sono scritti nel log."""
    if FINTO:
        def lettore(domanda, contesto):
            frasi = [f for f in re.split(r"(?<=[.!?])\s+", contesto) if f]; q = set(re.findall(r"\w+", domanda.lower()))
            sc = [len(q & set(re.findall(r"\w+", f.lower()))) / (len(q) + 1) for f in frasi]; i = int(np.argmax(sc)); return frasi[i], float(sc[i])
        return [("FINTO", lettore)]
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer, BertConfig, BertForQuestionAnswering
    def bert_esplicito():
        # il config.json del modello non ha la chiave model_type (primo log): si dichiara a mano che è un BERT
        mod = BertForQuestionAnswering.from_pretrained(LETTORE, config=BertConfig.from_pretrained(LETTORE))
        try: tok = AutoTokenizer.from_pretrained(LETTORE)
        except Exception as e: p(f"[lettore] tokenizer del modello non caricato ({type(e).__name__}); uso dbmdz/bert-base-italian-uncased, la base indicata nella scheda"); tok = AutoTokenizer.from_pretrained("dbmdz/bert-base-italian-uncased")
        return lettore_a_mano(mod, tok)
    def automatico(nome): return lambda: lettore_a_mano(AutoModelForQuestionAnswering.from_pretrained(nome), AutoTokenizer.from_pretrained(nome))
    candidati = [(LETTORE + " (BERT esplicito)", bert_esplicito), (ELECTRA + " (ELECTRA)", automatico(ELECTRA))]
    ok = []
    for nome, f in candidati:
        try:
            lettore = f(); lettore("Quando?", "Il fatto avvenne nel 1863 a Roma."); ok.append((nome, lettore))     # prova a vuoto
        except Exception as e: p(f"[lettore] {nome} non caricato: {type(e).__name__}: {str(e)[:250]}")
    if not ok: raise RuntimeError("nessun lettore disponibile")
    return ok

def norm(s):
    s = s.lower(); s = "".join(c for c in s if c not in string.punctuation); return " ".join(s.split())
def f1(a, b):
    a, b = norm(a).split(), norm(b).split()
    if not a or not b: return float(a == b)
    com = sum(min(a.count(w), b.count(w)) for w in set(a)); 
    if com == 0: return 0.0
    pr, rc = com / len(a), com / len(b); return 2 * pr * rc / (pr + rc)

def punteggi(righe, seme, emb):
    docs, L, N = costruisci(righe, seme); dom = [q for q, _ in L] + N
    v = TfidfVectorizer(); D = v.fit_transform(docs); lex = (v.transform(dom) @ D.T).toarray()
    den = emb.codifica(dom, "q") @ emb.codifica(docs, "d").T
    return docs, L, N, lex, den

def mm(x): lo, hi = x.min(axis=1, keepdims=True), x.max(axis=1, keepdims=True); return (x - lo) / (hi - lo + 1e-9)

def metriche(S, L):
    g = np.array([g for _, g in L]); o = np.argsort(-S[:len(L)], axis=1, kind="stable"); pos = np.array([int(np.where(o[i] == g[i])[0][0]) + 1 for i in range(len(L))])
    return np.mean(pos == 1), np.mean(pos <= 3), np.mean(1 / pos)

def d7a(righe, emb, pesi):
    p("\n=== D7a: recupero. Peso dell'embedding scelto sui semi 0-4, risultati sui semi 5-9 ===")
    cal = {w: [] for w in pesi}
    for s in range(5):
        docs, L, N, lex, den = punteggi(righe, s, emb)
        for w in pesi: cal[w].append(metriche((1 - w) * mm(lex) + w * mm(den), L)[2])
    mrr_cal = {w: float(np.mean(v)) for w, v in cal.items()}; wsc = max(mrr_cal, key=mrr_cal.get)
    p("MRR sui semi 0-4 per peso dell'embedding: " + ", ".join(f"{w}: {v:.3f}" for w, v in mrr_cal.items()) + f"  -> scelto {wsc}")
    rapporto = {w: [] for w in (0.0, 1.0, wsc)}; segn = []
    for s in range(5, 10):
        docs, L, N, lex, den = punteggi(righe, s, emb)
        for w in rapporto: rapporto[w].append(metriche((1 - w) * mm(lex) + w * mm(den), L))
        for nome, S in (("lex", lex), ("emb", den)):
            top = np.sort(S, axis=1)[:, ::-1]; segn.append((nome, top[:, 0], top[:, 0] - top[:, 1], len(L)))
    for w, nome in ((0.0, "TF-IDF"), (1.0, "solo embedding"), (wsc, f"miscela (peso {wsc})")):
        a = np.array(rapporto[w]); p(f"  {nome:22s} esatta {a[:,0].mean():.2f} ± {a[:,0].std(ddof=1):.2f}   nei primi 3: {a[:,1].mean():.2f}   MRR {a[:,2].mean():.2f}")
    for nome in ("lex", "emb"):
        sm = np.concatenate([s[1] for s in segn if s[0] == nome]); mg = np.concatenate([s[2] for s in segn if s[0] == nome])
        y = np.concatenate([[1] * s[3] + [0] * (len(s[1]) - s[3]) for s in segn if s[0] == nome])
        p(f"  AUC L contro N ({'TF-IDF' if nome=='lex' else 'embedding'}): massimo di similarità {roc_auc_score(y, sm):.3f}, margine {roc_auc_score(y, mg):.3f}")
    return wsc

def d7b(righe, emb, wsc):
    p("\n=== D7b: il lettore sul primo paragrafo trovato (20 domande con risposta e 20 senza per seme, semi 5-9) ===")
    lettori = carica_lettori(); riga = {r["domanda"]: r["risposta"] for r in righe}
    corpora = []
    for s in range(5, 10):
        docs, L, N, lex, den = punteggi(righe, s, emb); corpora.append((docs, L, N, (1 - wsc) * mm(lex) + wsc * mm(den)))
    p(f"recupero con peso dell'embedding {wsc}; le stesse domande per tutti i lettori")
    for nome_l, lettore in lettori:
        em, ff, em_ok, ff_ok, conf, t_lett = [], [], [], [], [], []
        for docs, L, N, S in corpora:
            for i, (q, g) in enumerate(L[:20] + [(x, None) for x in N[:20]]):
                idx = i if g is not None else len(L) + (i - 20)
                top = int(np.argmax(S[idx])); t1 = time.perf_counter(); risp, sc = lettore(q, docs[top]); t_lett.append(time.perf_counter() - t1)
                if g is None: conf.append((0, sc)); continue
                conf.append((1, sc)); att = riga[q]; e, f = float(norm(risp) == norm(att)), f1(risp, att)
                em.append(e); ff.append(f)
                if top == g: em_ok.append(e); ff_ok.append(f)
        p(f"\n  lettore: {nome_l}")
        p(f"    risposte esatte (EM) {np.mean(em):.2f}, F1 {np.mean(ff):.2f} su {len(em)} domande; solo quando il paragrafo trovato è giusto: EM {np.mean(em_ok):.2f}, F1 {np.mean(ff_ok):.2f} su {len(em_ok)}")
        y, c = zip(*conf); p(f"    AUC della confidenza, domande con risposta contro senza risposta: {roc_auc_score(y, c):.3f}")
        p(f"    tempo: {np.mean(t_lett)*1000:.0f} ms per domanda (mediana {np.median(t_lett)*1000:.0f})")
        es = [(q, riga[q]) for q in [x for x, _ in corpora[0][1][:3]]]
        for q, att in es[:2]:
            docs, L, N, S = corpora[0]; i = [x for x, _ in L].index(q); r, sc_ = lettore(q, docs[int(np.argmax(S[i]))]); p(f"    esempio: {q!r} -> {r!r} (attesa {att!r}, p={sc_:.2f})")

if __name__ == "__main__":
    import sklearn
    p(f"data {time.strftime('%Y-%m-%dT%H:%M:%S')} | python {platform.python_version()} | numpy {np.__version__} | scikit-learn {sklearn.__version__}" + (" | MODALITÀ FINTA" if FINTO else ""))
    righe, origine = sp.carica(FINTO)
    if not FINTO: righe = [r for r in righe if r.get("split") == "test"]
    sp.assegna_titoli(righe); p(f"origine: {origine} | righe usate (solo test): {len(righe)} | paragrafi distinti: {len({r['contesto'] for r in righe})}")
    t0 = time.time(); emb = carica_embedding(); p(f"embedding: {emb.nome} (caricato in {time.time()-t0:.1f} s)")
    wsc = 0.7                         # peso scelto sui semi 0-4 nel primo log: usato se si salta D7a
    for nome, f in (("D7a", lambda: d7a(righe, emb, [0.0, 0.3, 0.5, 0.7, 1.0])), ("D7b", None)):
        try:
            if nome == "D7a" and "--solo-lettore" not in sys.argv: wsc = f()
            if nome == "D7b": d7b(righe, emb, wsc)
        except Exception as e: p(f"\nERRORE in {nome}: {type(e).__name__}: {str(e)[:400]}")
    open("squadit_d7_log.txt", "w", encoding="utf-8").write("\n".join(sp.LOG) + "\n")
    p("\nlog scritto in squadit_d7_log.txt, sha256 " + hashlib.sha256(open("squadit_d7_log.txt", "rb").read()).hexdigest()[:16])
