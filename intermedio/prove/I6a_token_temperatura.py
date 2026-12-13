# Prova I.6a - Token e temperatura sul modello vero (SmolLM-135M-Instruct)
# Serve internet per scaricare il modello (qualche centinaio di MB). Tre parti:
# (1) come il modello spezza due frasi in token; (2) le cinque parole più probabili dopo una
# frase, a tre temperature; (3) 200 estrazioni a sorte per ogni temperatura.
import time, resource, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

t0 = time.time()
NOME = "HuggingFaceTB/SmolLM-135M-Instruct"
# numeri a precisione piena (float32): le probabilità non dipendono da arrotondamenti
tok = AutoTokenizer.from_pretrained(NOME)
mod = AutoModelForCausalLM.from_pretrained(NOME, dtype=torch.float32).eval()
print(
    f"Caricamento: {time.time()-t0:.1f} s | picco "
    f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f} MB"
)
print("Tipo dei numeri del modello:", next(mod.parameters()).dtype)
# la revisione (commit) si legge dalla cartella della cache: scarica solo config.json
from huggingface_hub import hf_hub_download
import os

print(
    "Revisione del modello (commit):",
    os.path.basename(os.path.dirname(hf_hub_download(NOME, "config.json"))),
)
# 1. I token di due frasi che dicono la stessa cosa, in inglese e in italiano
for frase in (
    "The temperature rises faster every day.",
    "La temperatura sale ogni giorno più in fretta.",
):
    ids = tok(frase)["input_ids"]
    print(f"{len(ids):2d} token | {[tok.decode([i]) for i in ids]}")
# 2. I punteggi (logits) che il modello dà a ogni parola possibile dopo la frase
prompt = "The capital of France is"
ids = tok(prompt, return_tensors="pt")["input_ids"]
with torch.no_grad():
    logits = mod(ids).logits[0, -1]
for T in (0.2, 1.0, 2.0):
    p = torch.softmax(logits / T, dim=-1)
    # La softmax con temperatura del Capitolo 6 è la riga sopra: punteggi divisi per T,
    # poi trasformati in probabilità. top = le cinque più alte.
    top = torch.topk(p, 5)
    print(f"\nT = {T} | prossima parola dopo '{prompt}'")
    for pr, i in zip(top.values, top.indices):
        print(f"   {pr.item()*100:6.2f}%  {tok.decode([int(i)])!r}")
    print(
        f"   somma delle prime 5: {top.values.sum().item()*100:.1f}% | entropia "
        f"{-(p*torch.log(p+1e-12)).sum().item():.2f}"
    )
for T in (0.2, 1.0, 2.0):
    torch.manual_seed(0)
    # 3. Estraiamo a sorte 200 volte la parola successiva e contiamo quante parole diverse
    # escono
    conta = {}
    p = torch.softmax(logits / T, dim=-1)
    for _ in range(200):
        w = tok.decode([int(torch.multinomial(p, 1))]).strip()
        conta[w] = conta.get(w, 0) + 1
    print(
        f"T = {T} | 200 estrazioni (seme 0): parole diverse = {len(conta)} | più frequenti: "
        f"{sorted(conta.items(), key=lambda x:-x[1])[:3]}"
    )
print(
    f"Tempo totale {time.time()-t0:.1f} s | picco "
    f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f} MB"
)
