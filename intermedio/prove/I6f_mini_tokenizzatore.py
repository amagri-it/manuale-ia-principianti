# Prova I.6f - Un tokenizzatore in miniatura
# Si parte dalle lettere. A ogni passo si cerca la coppia di pezzi vicini che compare più volte
# e la si unisce in un pezzo solo. Dopo 40 unioni si guarda in quanti token si spezzano due
# frasi. Niente da scaricare.
from collections import Counter

# Il testo da cui imparare: 45 parole inglesi e 45 italiane
EN = (
    "the temperature rises every day . the weather is warm today . the day is long and the "
    "night is short . "
    "the water is warm . every day the sun rises . the temperature falls every night . the "
    "weather changes every day ."
).split()
IT = (
    "la temperatura sale ogni giorno . il tempo è caldo oggi . il giorno è lungo e la notte è "
    "corta . "
    "l' acqua è calda . ogni giorno sorge il sole . la temperatura scende ogni notte . il "
    "tempo cambia ogni giorno ."
).split()


# Ġ davanti alla prima lettera = «c'è uno spazio prima»
def pezzi(parola):
    return ["Ġ" + parola[0]] + list(parola[1:])


# addestra: ripete n_unioni volte «conta le coppie vicine, unisci la più frequente».
# Restituisce l'elenco delle unioni, nell'ordine in cui sono nate.
def addestra(parole, n_unioni):
    corpus = [pezzi(p) for p in parole]
    regole = []
    for _ in range(n_unioni):
        coppie = Counter((p[i], p[i + 1]) for p in corpus for i in range(len(p) - 1))
        if not coppie:
            break
        # a parità vince la coppia che viene dopo nell'ordine alfabetico
        migliore = max(coppie, key=lambda c: (coppie[c], c))
        regole.append((migliore, coppie[migliore]))
        corpus = [unisci(p, migliore) for p in corpus]
    return regole


# unisci: riscrive una parola sostituendo la coppia con il pezzo unito
def unisci(p, coppia):
    out, i = [], 0
    while i < len(p):
        if i < len(p) - 1 and (p[i], p[i + 1]) == coppia:
            out.append(p[i] + p[i + 1])
            i += 2
        else:
            out.append(p[i])
            i += 1
    return out


# spezza: applica a una frase nuova le unioni imparate
def spezza(frase, regole):
    out = []
    for parola in frase.split():
        p = pezzi(parola)
        # le unioni si applicano nell'ordine in cui sono state imparate
        for coppia, _ in regole:
            p = unisci(p, coppia)
        out += p
    return out


# Due tentativi: il tokenizzatore impara solo dall'inglese, poi da inglese e italiano insieme
frasi = {
    "inglese": "the temperature rises every day",
    "italiano": "la temperatura sale ogni giorno",
}
for nome, parole, n in (("solo inglese", EN, 40), ("inglese + italiano", EN + IT, 40)):
    regole = addestra(parole, n)
    print(f"\n### Impara da: {nome} (al massimo {n} unioni)")
    for k, ((a, b), c) in enumerate(regole[:12], 1):
        print(
            f"   unione {k:2d}: «{a}» e «{b}» stanno vicini {c} volte -> nasce il pezzo "
            f"«{a + b}»"
        )
    print(
        f"   ... e così via fino a {len(regole)} unioni; ora il vocabolario ha {len(regole)} "
        f"pezzi in più delle sole lettere"
    )
    for lingua, f in frasi.items():
        t = spezza(f, regole)
        print(f"   frase {lingua:8s}: {len(f.split())} parole -> {len(t)} token: {t}")
