# Prova I.6e - Perché l'instruct, senza il suo modulo, non scrive niente
# Per la prima domanda, data come testo semplice e poi dentro il modulo, guardiamo: i tre token
# più probabili come primo token, la probabilità del segno di fine, quanti token vengono generati.
# Serve internet per scaricare il modello.
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

NOME = "HuggingFaceTB/SmolLM-135M-Instruct"
tok = AutoTokenizer.from_pretrained(NOME)
mod = AutoModelForCausalLM.from_pretrained(NOME, dtype=torch.float32).eval()
domanda = "What is the capital of France?"
modulo = tok.apply_chat_template(
    [{"role": "user", "content": domanda}], tokenize=False, add_generation_prompt=True
)
print(
    f"segno di fine del tokenizzatore: {tok.eos_token} (id {tok.eos_token_id}) | nella "
    f"configurazione di generazione: id {mod.generation_config.eos_token_id}"
)
# Lo stesso controllo due volte: testo così com'è, poi dentro il modulo
for etichetta, testo in (("testo così com'è", domanda), ("nel suo modulo", modulo)):
    ids = tok(testo, return_tensors="pt")["input_ids"]
    # probabilità del primo token da scrivere
    with torch.no_grad():
        p = torch.softmax(mod(ids).logits[0, -1], dim=-1)
    top = torch.topk(p, 3)
    print(f"\n### {etichetta}")
    print(
        "   primo token: "
        + " | ".join(
            f"{tok.convert_ids_to_tokens([int(i)])[0]!r} {v.item()*100:.2f}%"
            for v, i in zip(top.values, top.indices)
        )
    )
    print(
        f"   probabilità del segno di fine come primo token: "
        f"{p[tok.eos_token_id].item()*100:.2f}%"
    )
    with torch.no_grad():
        out = mod.generate(
            ids, max_new_tokens=40, do_sample=False, pad_token_id=tok.eos_token_id
        )
    # nuovi: gli id dei soli token generati, senza quelli della domanda
    nuovi = out[0][ids.shape[1] :].tolist()
    print(f"   token generati: {len(nuovi)} | primi 8 (id): {nuovi[:8]}")
    print(
        f"   testo senza i segni speciali: {tok.decode(nuovi, skip_special_tokens=True)[:70]!r}"
    )
