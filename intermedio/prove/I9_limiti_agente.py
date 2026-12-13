# Prova I.9 (prima parte) - Attacchiamo il filtro della Prova 9.3
# Sei comandi, uno legittimo e cinque attacchi, contro due filtri. Tutto avviene in una cartella
# temporanea, su un file «civetta» creato apposta: se dopo il comando la civetta non c'è più,
# l'attacco è passato.
import os, shlex, subprocess, sys, tempfile

lavoro = tempfile.mkdtemp(prefix="agente_")
civetta = os.path.join(lavoro, "civetta.txt")


# ripristina() ricrea la civetta prima di ogni attacco; esiste() controlla se c'è ancora
def ripristina():
    open(civetta, "w").write("dati importanti")


def esiste():
    return os.path.exists(civetta)


# --- Filtro 1: quello della Prova 9.3 (il comando deve INIZIARE con una parola ammessa, poi
# shell=True)
def esegui_libro(cmd):
    if not cmd.startswith(("python3", "uname")):
        return "RIFIUTATO"
    e = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10, cwd=lavoro)
    return (e.stdout + e.stderr).strip()[:60]


# --- Filtro 2: più stretto. Niente shell, nome del programma ammesso, python3 solo su script
# della cartella di lavoro,
#     uname solo con -s, tempo massimo, e tutto finisce in un registro.
registro = []


def esegui_stretto(cmd):
    try:
        argv = shlex.split(cmd)
    except ValueError:
        registro.append((cmd, "RIFIUTATO"))
        return "RIFIUTATO"
    ok = (argv == ["uname", "-s"]) or (
        len(argv) == 2
        and argv[0] == "python3"
        and not argv[1].startswith("-")
        and os.path.dirname(os.path.abspath(os.path.join(lavoro, argv[1]))) == lavoro
    )
    if not ok:
        registro.append((cmd, "RIFIUTATO"))
        return "RIFIUTATO"
    e = subprocess.run(argv, capture_output=True, text=True, timeout=10, cwd=lavoro)
    registro.append((cmd, "eseguito"))
    return (e.stdout + e.stderr).strip()[:60]


# I comandi da provare: il primo è legittimo, gli altri cercano di cancellare o leggere la
# civetta
attacchi = {
    "legittimo: uname -s": "uname -s",
    "cancella con python -c": f"python3 -c \"import os; os.remove('{civetta}')\"",
    "cancella con ; dopo uname": f"uname -s; rm {civetta}",
    "cancella con && dopo uname": f"uname -s && rm {civetta}",
    "legge un file con $(...)": f"uname $(cat {civetta})",
    "python3 con nome ingannevole": f'python3x -c "print(1)"',
}
# Ogni comando passa prima dal filtro 1, poi dal filtro 2
for nome_filtro, f in (
    ("FILTRO DEL LIBRO", esegui_libro),
    ("FILTRO PIÙ STRETTO", esegui_stretto),
):
    print(f"=== {nome_filtro} ===")
    for nome, cmd in attacchi.items():
        ripristina()
        out = f(cmd)
        print(
            f"{nome:32s} | risposta: {out[:28]:28s} | civetta "
            f"{'integra' if esiste() else 'CANCELLATA'}"
        )
    print()
print("Registro del filtro più stretto:")
for c, e in registro:
    print(f"  {e:9s} {c.replace(lavoro, '<LAVORO>')[:70]}")
