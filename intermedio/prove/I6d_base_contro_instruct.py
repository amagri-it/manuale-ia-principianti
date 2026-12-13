# Prova I.6d - Base contro instruct
# Lo stesso modello piccolo prima (base) e dopo (instruct) l'addestramento sulle istruzioni.
# Tre domande, ciascuna data in tre modi: al base, all'instruct come testo semplice,
# all'instruct dentro il suo «modulo» (chat template).
# Serve internet per scaricare i due modelli.
import time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

t0 = time.time()
torch.manual_seed(0)
NOMI = {"base": "HuggingFaceTB/SmolLM-135M", "instruct": "HuggingFaceTB/SmolLM-135M-Instruct"}
# numeri a precisione piena (float32), uguale per i due modelli
mod = {
    k: AutoModelForCausalLM.from_pretrained(n, dtype=torch.float32).eval()
    for k, n in NOMI.items()
}
tok = {k: AutoTokenizer.from_pretrained(n) for k, n in NOMI.items()}
# la revisione (commit) si legge dalla cartella della cache: scarica solo config.json
from huggingface_hub import hf_hub_download
import os

for k, n in NOMI.items():
    print(
        f"Revisione di {k} (commit):",
        os.path.basename(os.path.dirname(hf_hub_download(n, "config.json"))),
    )
print(
    "Tipo dei numeri dei modelli:", {k: str(next(m.parameters()).dtype) for k, m in mod.items()}
)
print(
    {
        k: f"{sum(p.numel() for p in m.parameters())/1e6:.0f} milioni di manopole"
        for k, m in mod.items()
    }
)


# scrivi(k, testo): il modello k continua il testo per 40 token, scegliendo ogni volta la
# parola più probabile. Si stampa solo la parte nuova; ⏎ segna un a capo.
def scrivi(k, testo, nuovi=40):
    ids = tok[k](testo, return_tensors="pt")["input_ids"]
    # sceglie sempre la parola più probabile
    with torch.no_grad():
        out = mod[k].generate(
            ids, max_new_tokens=nuovi, do_sample=False, pad_token_id=tok[k].eos_token_id
        )
    return tok[k].decode(out[0][ids.shape[1] :], skip_special_tokens=True).replace("\n", " ⏎ ")


# il modello instruct vuole la domanda dentro il suo «modulo» (chat template)
def chat(k, domanda):
    return tok[k].apply_chat_template(
        [{"role": "user", "content": domanda}], tokenize=False, add_generation_prompt=True
    )


# Le tre domande, in inglese perché il modello è stato addestrato su testo inglese
domande = [
    "What is the capital of France?",
    "Write one sentence about the sea.",
    "Translate 'good morning' into Italian.",
]
for d in domande:
    print(f"\n### {d}")
    print(f"  base, testo così com'è      : {scrivi('base', d)}")
    print(f"  instruct, testo così com'è  : {scrivi('instruct', d)}")
    print(f"  instruct, nel suo modulo    : {scrivi('instruct', chat('instruct', d))}")
print(f"\nTempo totale {time.time()-t0:.1f} s")
