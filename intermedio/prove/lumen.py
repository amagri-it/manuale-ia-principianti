# -*- coding: utf-8 -*-
"""
corpus_lumen.py - generatore deterministico del corpus inventato «Caffè Lumen».

    documenti, domande = genera(seme, n_sedi, n_forn, n_versioni, difficolta=1)

Documento: dict(id, tipo, sede, data, testo, profilo)
Domanda:   dict(tipo, domanda, risposta, gold)     tipo in L, P, M, V, N

Tutti i nomi (sedi, vie, fornitori, persone, l'altro locale «Caffetteria
Morvane») sono inventati; i testi sono scritti qui, non copiati da fonti esterne.

Uso:
    python corpus_lumen.py --test      test di accettazione
    python corpus_lumen.py --esempio   stampa qualche documento e domanda
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import subprocess
import sys

import numpy as np

# ---------------------------------------------------------------------------
# PROTOCOLLO DI CALIBRAZIONE (registro delle scelte fatte guardando i semi)
# ---------------------------------------------------------------------------
# Tutte le scelte qui sotto sono state fatte guardando SOLO i semi 0-4
# (python misure.py --semi 0-4). I semi 5-9 sono stati usati una sola volta,
# per l'esecuzione finale riportata nel README.
CALIBRAZIONE = """
v1 (semi 0-4): prima stesura, parametri di LIVELLI scelti a priori.
    Risultato: L esatta tfidf 0.43 a difficoltà 1 (fuori da 0.60-0.85), 0.29 a difficoltà 3.
    Diagnosi sui semi 0-4: lo STILE contava più del contenuto. Nello stile formale i listini
    ripetevano «costa» 10 volte e gli orari «apre/chiude» 3 volte; le FAQ formali contenevano la
    domanda parola per parola, le tabelle no. Così vinceva un documento di un'altra sede scritto
    nello stile «giusto», non il documento della sede chiesta.
v2 (semi 0-4): (a) in tutti e tre gli stili le parole della domanda compaiono lo stesso numero di
    volte («prezzo in euro» una volta nei listini, «apre/chiude» una volta negli orari, il testo
    della domanda in ogni stile delle FAQ); (b) le domande L/N sugli orari usano le parole dei
    documenti («apre», «chiude») e non «orario di chiusura». Risultato: L 0.66 (dif. 1), 0.27 (dif. 3).
v3 (semi 0-4): le frasi di riempimento contenevano parole delle domande («chiude», «prezzo»,
    «prima», «clienti», «consegna», «tavolo»...) e creavano corrispondenze accidentali: tolte.
    «nei giorni feriali» in tutti gli stili degli orari; nei verbali niente «che».
    Risultato: L 0.67 (dif. 1), 0.28 (dif. 3): dentro gli intervalli ma sul bordo inferiore.
v4 (semi 0-4): LIVELLI, unico ritocco ai distrattori: p_bozza a difficoltà 1 da 0.35 a 0.25;
    max_bozze a difficoltà 3 da 3 a 2. Risultato: L 0.77 (dif. 1), 0.35 (dif. 3).
v5 (semi 0-4): le N sono appaiate alle L per famiglia e numero di parole (prima l'AUC della sola
    lunghezza era 0.39 a difficoltà 2, cioè la forma separava in parte L e N); domanda M sui prezzi
    con la parola «prezzo»; correzioni grammaticali. Risultato: L 0.77 / 0.61 / 0.37, AUC lunghezza ~0.5.
v8 (semi 0-4, v3.2): redattori. Ogni documento ha un profilo di scrittura (burocratico,
    colloquiale, sbrigativo; 70% quello della sede, 30% del singolo documento) che sostituisce
    parole d'uso comune che le domande non usano (e non toccano le risposte) e aggiunge una
    chiusura con firma. Il profilo è registrato in `profilo`. Misura sui semi 0-4: L/P/M/V invariati
    rispetto a v3.1 (era atteso: le parole variate non sono nelle domande); frasi duplicate a ~2850
    documenti 25.6% (punto/a capo) e 33.1% (anche ;?!). Una prima versione con chiusure fisse
    peggiorava i duplicati (31%): corretta con firma variabile.
v6 (consolidamento, semi 0-4; base: candidato Opus v5): solo scalabilità. Le frasi di riempimento,
    di stato e gli avvisi ora contengono slot {P} persona, {D} data, {N} numero in lettere
    (nessuna alternativa vuota); orari in passi da 15 minuti; pool di dehors (5 minuti) e menù
    (10 centesimi) più larghi. Nessuna modifica a LIVELLI, alle domande o alla logica del gold.
    Risultato sui semi 0-4: L 0.75 / 0.55 / 0.49 (dif. 1/2/3), P 0.82 / 0.44 / 0.07; frasi duplicate
    a ~2850 documenti 27.6-28.1% (Opus v5: 63% a 497 documenti, 85.6% a 2873).
    Obiettivo (<= 35%) raggiunto sui semi 0-2 misurati. Non preso da Grok (10.6% a 152 documenti)
    il lessico: l'idea è la stessa (frasi con valori variabili), l'implementazione è propria.
v7 (semi 0-4): coppia di negazione dal candidato Codex: «Scheda approvata: non è una bozza» contro
    «Scheda non approvata: è una bozza» (stessi token, significato opposto) come uno dei tre
    testi di stato dei documenti approvati e delle bozze. Il lessicale non li distingue; serve
    leggere il campo `tipo` o capire la negazione. Sostituisce «Testo approvato e firmato dalla
    direzione» e «Testo provvisorio, non ancora approvato dalla direzione».
I semi 5-9 non sono stati generati né misurati fino all'esecuzione finale.
"""

# ---------------------------------------------------------------------------
# Parametri di difficoltà: quanti distrattori e quanto si allontanano le P
# ---------------------------------------------------------------------------
LIVELLI = {
    # p_bozza: probabilità che un'entità (listino, orari, FAQ, contratto, serie
    #          di verbali) abbia bozze non approvate quasi identiche
    # max_bozze: numero massimo di bozze per entità
    # avvisi: avvisi irrilevanti per sede (in media)
    # quota_altro: sedi dell'altro locale, in proporzione alle sedi Lumen
    # condivisi: quota di sedi dell'altro locale nello stesso luogo di una sede Lumen
    1: dict(p_bozza=0.25, max_bozze=1, avvisi=0.5, quota_altro=0.25, condivisi=0.3),
    2: dict(p_bozza=0.60, max_bozze=2, avvisi=1.0, quota_altro=0.50, condivisi=0.5),
    3: dict(p_bozza=0.90, max_bozze=2, avvisi=1.5, quota_altro=0.75, condivisi=0.8),
}
Q_PER_TIPO = 20          # domande massime per tipo in ogni corpus
MAX_PAROLE = 120
MARCHIO = "Caffè Lumen"
ALTRO = "Caffetteria Morvane"

# ---------------------------------------------------------------------------
# Vocabolario (tutto inventato)
# ---------------------------------------------------------------------------
TIPI_LUOGO = ["Borgo", "Corte", "Ponte", "Largo", "Riva", "Colle", "Prato",
              "Piazzetta", "Rione", "Pieve"]
NOMI_LUOGO = ["Lanterne", "Salici", "Cordai", "Ginestre", "Ardesie", "Tintori",
              "Mandorli", "Rondini", "Fornaci", "Gelsi", "Campane", "Liuti",
              "Telai", "Ancore", "Ciliegi", "Bilance", "Gabbiani", "Vetrai",
              "Arcate", "Lavandaie", "Remi", "Bussole", "Cicale", "Glicini",
              "Ottoni", "Pergole", "Sorgenti", "Lucerne", "Merletti", "Torchi",
              "Fontanelle", "Calderai", "Ramai", "Vele", "Archi", "Capanne",
              "Faggi", "Viole", "Tamerici", "Lucciole", "Ortiche", "Gualchiere"]
NOMI_PERSONA = ["Ilaria", "Tommaso", "Giada", "Matteo", "Serena", "Lorenzo",
                "Chiara", "Davide", "Marta", "Pietro", "Elisa", "Nicola",
                "Federica", "Stefano", "Alessia", "Riccardo", "Beatrice",
                "Simone", "Valeria", "Enrico", "Camilla", "Fabio", "Noemi",
                "Ottavio", "Rebecca", "Ugo", "Agnese", "Carlo", "Livia", "Bruno"]
_ON = ["Br", "Cal", "D", "F", "G", "L", "M", "N", "P", "R", "S", "T", "V",
       "Z", "Sc", "Tr", "Gr", "Bel", "Mor", "Ves"]
_VO = ["a", "e", "i", "o", "u"]
_CL = ["nz", "lv", "rd", "sc", "mb", "ld", "rz", "gn", "ss", "tt"]
_EN = ["i", "o", "ani", "elli", "oni", "etti", "ari", "ini", "esi", "uzzi"]
# marchi dei fornitori: radici volutamente insolite
_BON = ["Velz", "Ostr", "Brum", "Carv", "Dels", "Fiorm", "Gast", "Ismar", "Lurv",
        "Merz", "Norv", "Orm", "Pesc", "Quar", "Rovz", "Selv", "Tarv", "Ulm",
        "Varn", "Zerb"]
_BEN = ["ari", "ani", "endo", "ina", "osa", "ello", "esca", "ilde", "ura", "ato"]

LUOGHI_RIF = [  # (forma con «vicino», forma con «da»)
    ("al mercato coperto", "dal mercato coperto"),
    ("alla biblioteca civica", "dalla biblioteca civica"),
    ("alla stazione delle corriere", "dalla stazione delle corriere"),
    ("al teatro comunale", "dal teatro comunale"),
    ("all'ospedale vecchio", "dall'ospedale vecchio"),
    ("alla piscina comunale", "dalla piscina comunale"),
    ("al liceo classico", "dal liceo classico"),
    ("al giardino botanico", "dal giardino botanico"),
    ("al palazzetto dello sport", "dal palazzetto dello sport"),
    ("al museo del tessile", "dal museo del tessile"),
    ("al lavatoio antico", "dal lavatoio antico"),
    ("alla torre dell'orologio", "dalla torre dell'orologio"),
    ("all'ufficio postale centrale", "dall'ufficio postale centrale"),
    ("al conservatorio", "dal conservatorio"),
    ("all'orto dei frati", "dall'orto dei frati"),
    ("al porto turistico", "dal porto turistico"),
    ("alla caserma dei pompieri", "dalla caserma dei pompieri"),
    ("al planetario", "dal planetario"),
    ("alla pinacoteca", "dalla pinacoteca"),
    ("al campo da rugby", "dal campo da rugby"),
    ("al ponte sospeso", "dal ponte sospeso"),
    ("alla fontana dei delfini", "dalla fontana dei delfini"),
    ("al municipio", "dal municipio"),
    ("all'università", "dall'università"),
    ("al tribunale", "dal tribunale"),
    ("alla vecchia filanda", "dalla vecchia filanda"),
    ("al mulino ad acqua", "dal mulino ad acqua"),
    ("al centro sportivo", "dal centro sportivo"),
    ("all'osservatorio", "dall'osservatorio"),
    ("alla scuola di musica", "dalla scuola di musica"),
]

# nome, articolo, «del»-forma, prezzo base, perifrasi (difficoltà 3)
PRODOTTI = [
    ("cappuccino", "il", "del", 1.50, "un cappuccio"),
    ("espresso", "l'", "dell'", 1.10, "una tazzina di caffè"),
    ("macchiato", "il", "del", 1.20, "un caffè con una nuvola di latte"),
    ("marocchino", "il", "del", 1.60, "un caffè con cacao e schiuma"),
    ("cornetto", "il", "del", 1.30, "una brioche"),
    ("spremuta", "la", "della", 3.50, "un succo d'arancia appena fatto"),
    ("centrifuga", "la", "della", 4.50, "un estratto di frutta e verdura"),
    ("cioccolata", "la", "della", 3.00, "una tazza di cioccolato caldo"),
    ("tisana", "la", "della", 2.50, "un infuso di erbe"),
    ("ginseng", "il", "del", 1.60, "una bevanda al ginseng"),
    ("orzo", "l'", "dell'", 1.30, "una tazza d'orzo"),
    ("crostata", "la", "della", 2.80, "una fetta di torta alla marmellata"),
    ("tramezzino", "il", "del", 2.50, "un sandwich morbido"),
    ("focaccia", "la", "della", 2.20, "un trancio di pizza bianca"),
    ("muffin", "il", "del", 2.40, "un dolcetto all'americana"),
    ("frappè", "il", "del", 4.00, "un frullato con il latte"),
]

# merce, categoria del fornitore, perifrasi (difficoltà 3)
MERCI = [
    ("latte fresco", "Latteria", "i prodotti del caseificio"),
    ("caffè in grani", "Torrefazione", "la miscela da macinare"),
    ("farina", "Molino", "i sacchi per gli impasti"),
    ("zucchero", "Distribuzioni", "i dolcificanti"),
    ("cacao in polvere", "Forniture", "il cioccolato da spolverare"),
    ("tè sfuso", "Erboristeria", "le foglie da infusione"),
    ("succhi di frutta", "Bevande", "le bibite alla frutta in bottiglia"),
    ("acqua minerale", "Fonti", "le casse di bottiglie d'acqua"),
    ("bicchieri compostabili", "Imballaggi", "le stoviglie usa e getta"),
    ("tovaglioli", "Cartotecnica", "le salviette per i tavoli"),
    ("detersivi", "Igiene", "i prodotti per le pulizie"),
    ("uova", "Fattoria", "i prodotti del pollaio"),
    ("burro", "Caseificio", "i panetti per le sfoglie"),
    ("marmellate", "Conserve", "le confetture"),
    ("miele", "Apicoltura", "il prodotto delle api"),
    ("frutta fresca", "Ortofrutta", "arance e mele di stagione"),
    ("pane", "Forno", "le pagnotte"),
    ("cornetti surgelati", "Dolciaria", "le brioche da infornare"),
    ("panna", "Latticini", "la crema da montare"),
    ("sciroppi", "Aromi", "gli aromi per le bevande"),
    ("spezie", "Drogheria", "cannella e noce moscata"),
    ("cioccolato fondente", "Cioccolateria", "le tavolette scure"),
    ("gelato", "Gelateria", "i gusti per la vetrina fredda"),
    ("bevande vegetali", "Naturali", "le bibite di soia e avena"),
    ("biscotti", "Biscottificio", "i frollini"),
    ("salumi", "Salumificio", "prosciutto e affettati"),
    ("formaggi", "Casearia", "i latticini stagionati"),
    ("verdure", "Orti", "gli ortaggi"),
    ("posate", "Casalinghi", "forchette e cucchiaini"),
    ("pellicola alimentare", "Imballi", "i rotoli per alimenti"),
    ("cialde per gelato", "Coni", "i coni croccanti"),
    ("filtri per la macchina", "Ricambi", "i pezzi di ricambio della macchina da bar"),
    ("ghiaccio", "Freddo", "i cubetti per le bibite"),
    ("vino", "Cantine", "le bottiglie per l'aperitivo"),
    ("birra", "Birrificio", "i fusti alla spina"),
    ("acqua tonica", "Bibite", "le bibite gassate"),
    ("olio d'oliva", "Frantoio", "il condimento per le focacce"),
    ("sale", "Saline", "i sacchetti di sale"),
    ("noci e mandorle", "Frutta Secca", "la frutta secca"),
    ("prodotti senza glutine", "Dietetica", "le merendine per celiaci"),
]

GIORNI = ["lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato"]
PENALI = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
PAGAMENTI = [30, 45, 60, 90, 120]
MESI = ["gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio",
        "agosto", "settembre", "ottobre", "novembre", "dicembre"]

# Temi delle FAQ: chiave (deve comparire nel documento), risposte possibili,
# righe nei tre stili, domande L (lessicali) e P (riformulate, livelli 2 e 3)
TEMI_FAQ = [
    dict(chiave="cane",
         risp=["ammessi in tutto il locale", "ammessi solo nel dehors", "purtroppo non ammessi"],
         formale="Si può entrare con il cane? I cani sono {r}.",
         tele="Cane: {r}.", tab="cane | {r}",
         L=["Si può entrare con il cane nella sede Lumen di {S}?",
            "Nella sede Lumen di {S} si può entrare con il cane?"],
         P2="Posso portare il mio cane nel locale Lumen di {V}?",
         P3="Gli amici a quattro zampe sono benvenuti al bar Lumen {R}?"),
    dict(chiave="wifi",
         risp=["gratuito con password alla cassa", "gratuito e senza password", "assente in questa sede"],
         formale="C'è il wifi per i clienti? Il wifi è {r}.",
         tele="Wifi: {r}.", tab="wifi | {r}",
         L=["C'è il wifi per i clienti nella sede Lumen di {S}?",
            "Nella sede Lumen di {S} c'è il wifi per i clienti?"],
         P2="Nel locale Lumen di {V} si trova una rete wifi?",
         P3="Si riesce a navigare in internet gratis al bar Lumen {R}?"),
    dict(chiave="buoni pasto",
         risp=["accettati cartacei ed elettronici", "accettati solo in formato elettronico", "non accettati"],
         formale="Accettate i buoni pasto? I buoni pasto sono {r}.",
         tele="Buoni pasto: {r}.", tab="buoni pasto | {r}",
         L=["Accettate i buoni pasto nella sede Lumen di {S}?",
            "Nella sede Lumen di {S} si accettano i buoni pasto?"],
         P2="Al bar Lumen di {V} prendono i buoni pasto?",
         P3="Posso saldare la colazione con i ticket aziendali al bar Lumen {R}?"),
    dict(chiave="prenotazione",
         risp=["possibile per telefono", "possibile solo per gruppi numerosi", "sospesa fino a nuovo avviso"],
         formale="È possibile la prenotazione di un tavolo? La prenotazione è {r}.",
         tele="Prenotazione tavolo: {r}.", tab="prenotazione tavolo | {r}",
         L=["È possibile la prenotazione di un tavolo nella sede Lumen di {S}?",
            "Nella sede Lumen di {S} è possibile la prenotazione di un tavolo?"],
         P2="Si può riservare un tavolo nel locale Lumen di {V}?",
         P3="Bisogna telefonare prima per avere un posto a sedere al bar Lumen {R}?"),
    dict(chiave="seggiolone",
         risp=["disponibile su richiesta al banco", "sempre presente in sala", "purtroppo assente"],
         formale="C'è un seggiolone per i bambini? Il seggiolone è {r}.",
         tele="Seggiolone: {r}.", tab="seggiolone | {r}",
         L=["C'è un seggiolone per i bambini nella sede Lumen di {S}?",
            "Nella sede Lumen di {S} c'è un seggiolone per i bambini?"],
         P2="Il locale Lumen di {V} ha un seggiolone per i piccoli?",
         P3="Hanno una sediolina per far sedere i neonati al bar Lumen {R}?"),
    dict(chiave="parcheggio",
         risp=["convenzionato a cento metri", "riservato ai clienti sul retro", "assente, si consiglia l'autobus"],
         formale="C'è un parcheggio? Il parcheggio è {r}.",
         tele="Parcheggio: {r}.", tab="parcheggio | {r}",
         L=["C'è un parcheggio nella sede Lumen di {S}?",
            "Nella sede Lumen di {S} c'è un parcheggio?"],
         P2="Dove si può parcheggiare andando al locale Lumen di {V}?",
         P3="Dove lascio la macchina se vado al bar Lumen {R}?"),
    dict(chiave="bagno",
         risp=["accessibile al piano terra", "raggiungibile con un montascale", "non accessibile, ci scusiamo"],
         formale="Il bagno è accessibile in carrozzina? Il bagno è {r}.",
         tele="Bagno per disabili: {r}.", tab="bagno | {r}",
         L=["Il bagno è accessibile in carrozzina nella sede Lumen di {S}?",
            "Nella sede Lumen di {S} il bagno è accessibile in carrozzina?"],
         P2="Al locale Lumen di {V} il bagno si raggiunge in carrozzina?",
         P3="Una persona in sedia a rotelle può usare i servizi igienici del bar Lumen {R}?"),
    dict(chiave="latte vegetale",
         risp=["disponibile alla soia e all'avena", "disponibile solo alla soia", "fuori dal nostro assortimento"],
         formale="Avete il latte vegetale? Il latte vegetale è {r}.",
         tele="Latte vegetale: {r}.", tab="latte vegetale | {r}",
         L=["Avete il latte vegetale nella sede Lumen di {S}?",
            "Nella sede Lumen di {S} avete il latte vegetale?"],
         P2="Nel locale Lumen di {V} fanno il cappuccino con latte vegetale?",
         P3="Si può avere una bevanda di soia o avena al posto del latte al bar Lumen {R}?"),
    dict(chiave="carta",
         risp=["accettata per qualsiasi importo", "accettata sopra i cinque euro", "non accettata, solo contanti"],
         formale="Si può pagare con la carta? La carta è {r}.",
         tele="Pagamento con carta: {r}.", tab="carta | {r}",
         L=["Si può pagare con la carta nella sede Lumen di {S}?",
            "Nella sede Lumen di {S} si può pagare con la carta?"],
         P2="Al locale Lumen di {V} si può pagare senza contanti?",
         P3="Posso usare il bancomat per pagare al bar Lumen {R}?"),
]

# Domande N sugli orari: giorni che nessun documento tratta
FESTIVI_N = [("a Ferragosto", "Ferragosto"), ("il giorno di Pasqua", "Pasqua"),
             ("la vigilia di Natale", "Natale"), ("a Capodanno", "Capodanno")]
QUANDO = {"fer": "nei giorni feriali", "sab": "il sabato", "dom": "la domenica"}
QUANDO_P3 = {"fer": "durante la settimana lavorativa", "sab": "di sabato",
             "dom": "di domenica"}
PAROLA_GIORNO = {"fer": "feriali", "sab": "sabato", "dom": "domenica"}

# Frasi di riempimento, con alternative [a|b]: servono a dare a tutti i tipi
# di documento lunghezze simili (niente documenti corti che «vincono» il coseno)
RIEMPI = {
    "listino": [
        "[I prezzi|Tutti i prezzi|Gli importi] [indicati|riportati|esposti] [sono comprensivi di IVA|includono l'IVA][, salvo diversa indicazione del {P}|, come verificato da {P} il {D}].",
        "[Il servizio in sala|La consumazione in sala] [non comporta supplementi|ha un piccolo supplemento][ secondo la delibera del {D}| per i gruppi di oltre {N} persone].",
        "[La tabella degli allergeni|L'elenco degli allergeni] è [disponibile|consultabile] [alla cassa|presso il banco|su richiesta][, aggiornata da {P}|, rivista il {D}].",
        "[Lo scontrino va conservato|La ricevuta va conservata] [fino all'uscita|in caso di reclamo][, come ricorda {P}|, per almeno {N} giorni].",
        "[I prodotti da asporto|Le consumazioni da asporto] [hanno gli stessi importi|seguono gli stessi importi] [del banco|della sala][ dal {D}|, come stabilito da {P}].",
        "[Le offerte della settimana|Le proposte stagionali] [sono scritte|compaiono] [sulla lavagna|sul cartello] [vicino all'ingresso|accanto alla vetrina][, curate da {P}|, cambiate ogni {N} settimane].",
        "[Il personale|Lo staff] [può indicare|sa consigliare] [le alternative|le varianti] [per chi ha intolleranze|per esigenze particolari][, formato da {P}|, dopo il corso del {D}].",
        "[La lista dei dolci|Il banco dei dolci] [cambia|si rinnova] [ogni stagione|ogni mese][ con ricette di {P}| con {N} novità].",
    ],
    "orari": [
        "[L'ultima ordinazione|L'ultimo scontrino] si [accetta|batte] fino a [dieci|quindici|venti] minuti dalla chiusura[, come disposto da {P}| dal {D}].",
        "[Eventuali variazioni|Ogni variazione] [saranno|verranno] [comunicate|esposte] [in vetrina|sulla porta d'ingresso|alla cassa][ da {P}| con {N} giorni di anticipo].",
        "[La cucina|Il banco gastronomia] [segue|rispetta] [lo stesso orario|gli stessi orari] [del locale|della sala][, secondo {P}| dal {D}].",
        "[Le pulizie|Il riordino della sala] [iniziano|comincia] [subito dopo|appena dopo] la chiusura[ sotto la guida di {P}| e durano circa {N} ore].",
        "[Il servizio a domicilio|Il servizio da asporto] [non è attivo|non è disponibile] [in questa sede|qui][ dal {D}|, per scelta di {P}].",
        "[I fornitori|I corrieri] [entrano|passano] [dall'ingresso laterale|dal retro] [nelle prime ore|al mattino presto][, accolti da {P}| con {N} consegne alla settimana].",
        "[Il turno del personale|La squadra di sala] [cambia|si alterna] [ogni {N} ore|a metà giornata][ con il coordinamento di {P}| secondo il piano del {D}].",
    ],
    "faq": [
        "[Per altre domande|Per ogni altra richiesta] [rivolgersi|chiedere] [al personale|allo staff] [in cassa|al banco][ o a {P}].",
        "[Queste risposte|Le indicazioni qui raccolte] [sono aggiornate|vengono riviste] [ogni stagione|periodicamente|a ogni cambio di gestione][ da {P}| dopo la verifica del {D}].",
        "[Suggerimenti e segnalazioni|Commenti e proposte] [sono sempre graditi|sono benvenuti] [e vanno lasciati alla cassa|e si possono scrivere sul quaderno al banco][ per {P}].",
        "[Il personale|Lo staff] [risponde volentieri|è disponibile] [a ogni curiosità|per chiarimenti][, guidato da {P}| e ha ricevuto {N} richieste questa settimana].",
        "[Le regole|Le indicazioni] [valgono|si applicano] [per tutti gli ospiti|a ogni visita][ dal {D}| come ricordato da {P}].",
    ],
    "contratto": [
        "[Le fatture|Tutte le fatture] [sono emesse|vengono inviate] in formato elettronico[ all'attenzione di {P}| dal {D}].",
        "[Il presente accordo|L'accordo] [si rinnova|viene rinnovato] [tacitamente|automaticamente] [ogni anno|alla scadenza][, salvo avviso di {P}|, dopo {N} anni di collaborazione].",
        "[Le contestazioni vanno inviate|I reclami vanno inviati|Le contestazioni devono arrivare] [per iscritto|via posta elettronica certificata][ a {P}| entro {N} giorni dal ricevimento].",
        "[La merce|Ogni carico] [viaggia|è trasportato] a rischio [del fornitore|del venditore][, come confermato da {P}| dal {D}].",
        "[I documenti di trasporto|Le bolle] [accompagnano|seguono] [ogni carico|ciascun carico][ e sono firmati da {P}| e archiviati per {N} anni].",
        "[Le parti|I contraenti] [si impegnano a rivedere|concordano di aggiornare] le condizioni [in caso di aumenti eccezionali|se cambiano i costi delle materie prime][ con un incontro entro {N} mesi| alla presenza di {P}].",
    ],
    "verbale": [
        "[Si discute|Si esamina] [il piano ferie del personale|la rotazione dei turni|la pulizia straordinaria delle vetrine|l'acquisto di nuove tazzine|la sistemazione degli arredi|il corso sulla sicurezza|la nuova disposizione del bancone|la raccolta differenziata] [senza decisioni|e si rinvia alla prossima riunione|e si approva all'unanimità][ su proposta di {P}| dopo l'incontro del {D}].",
        "[Il responsabile|La responsabile] {P} [illustra|presenta] [l'andamento degli incassi|i risultati del trimestre|le segnalazioni del pubblico][ e risponde a {N} domande].",
        "[Viene letto e approvato|Viene letto e confermato|Si legge e si approva] il verbale della riunione [precedente|del {D}][, letto da {P}].",
        "[Si propone|Viene proposto] di [rinnovare|sostituire] [la lavastoviglie|le lampade della sala|il registratore di cassa]; [se ne riparlerà|la decisione è rinviata][ al {D}| e {P} raccoglie i preventivi].",
        "[Non essendoci altro|Esauriti i punti] da discutere, la riunione [si conclude|termina][ e {P} chiude la seduta| dopo {N} interventi].",
    ],
    "avviso": [
        "[Grazie per la collaborazione|Ringraziamo per la pazienza|Grazie a tutti][ da parte di {P}].",
        "[Lo staff|Il personale] [resta a disposizione|è a disposizione] per [chiarimenti|ogni informazione][ con {P}| fino al {D}].",
        "[L'iniziativa|La proposta] [è gratuita|non comporta costi] [per il pubblico|per chi partecipa][ e vi collabora {P}].",
        "[Chi desidera partecipare|Chi è interessato] può [lasciare il proprio nome|segnarsi] [sul quaderno al banco|al bancone][ entro il {D}| e chiedere di {P}].",
        "[Il quartiere|La zona] [ringrazia per|apprezza] [ogni gesto di attenzione|la partecipazione di tutti][, come scrive {P}| dopo {N} anni di attività].",
        "[Seguiranno|Arriveranno] [altri aggiornamenti|nuove comunicazioni] [nelle prossime settimane|a breve][ a cura di {P}| entro il {D}].",
    ],
}
EVENTI_AVVISO = [
    "Alle pareti del locale è esposta una mostra di [fotografie|acquerelli|stampe] [del quartiere|dei vecchi mestieri] curata da {P}[ fino al {D}].",
    "È stato ritrovato un ombrello [verde|blu|a quadri] il {D}: chi lo ha smarrito può chiedere a {P} al banco.",
    "Raccogliamo libri usati da donare alla biblioteca [del quartiere|della scuola media]: finora ne abbiamo ricevuti {N} scatoloni da {P}.",
    "Il [mercoledì|giovedì] pomeriggio si tengono letture di fiabe per ragazzi con {P}[ a partire dal {D}].",
    "Cerchiamo un collaboratore per il turno del mattino: il curriculum si lascia a {P} al banco entro il {D}.",
    "Sono arrivate le nuove tazze decorate dagli studenti [dell'istituto d'arte|del laboratorio di ceramica] di {P}.",
    "Per lavori alla rete idrica il marciapiede davanti all'ingresso sarà in parte occupato dal {D} per circa {N} giorni.",
    "Ringraziamo chi ha partecipato alla raccolta di tappi di plastica per beneficenza organizzata da {P} il {D}.",
    "La vetrina è allestita con i disegni [degli alunni della scuola primaria|dei ragazzi del doposcuola] seguiti da {P}.",
    "Il torneo di scacchi del circolo si trasferisce nella saletta interna dal {D} con {P} come arbitro.",
    "Si ricorda di non appoggiare le biciclette alla vetrina, come chiesto da {P} dopo {N} segnalazioni.",
    "Nel mese di {D} verranno sostituite le lampade dell'insegna esterna a cura di {P}.",
    "Serata di musica dal vivo con il gruppo di {P} il {D}: ingresso libero fino a esaurimento dei {N} tavoli.",
    "Corso di caffetteria per principianti con {P}, {N} lezioni a partire dal {D}.",
]

STATO_OK = ["Documento approvato dalla direzione[ il {D}| e archiviato da {P}].",
            "Versione approvata dal responsabile di sede[, {P}, il {D}| dopo la revisione di {P}].",
            "Scheda approvata: non è una bozza[, firmata da {P}| il {D}]."]
STATO_BOZZA = ["BOZZA non approvata, da discutere[ con {P}| entro il {D}].",
               "Bozza non approvata: proposta in attesa di revisione[ da parte di {P}| dopo il {D}].",
               "Scheda non approvata: è una bozza[, scritta da {P}| il {D}]."]
STATO_VERB_OK = ["Il verbale è approvato e sottoscritto dai presenti[ e depositato da {P}| il {D}].",
                 "Verbale letto, approvato e firmato dai presenti[ con la segreteria di {P}| il {D}]."]

STILI = ["formale", "telegrafico", "tabella"]
TIPI_APPROVATI = ("orari", "listino", "faq", "contratto", "verbale")


# ---------------------------------------------------------------------------
# Utilità
# ---------------------------------------------------------------------------
def contiene(testo: str, s: str) -> bool:
    """True se s compare in testo come sequenza intera (non dentro un'altra parola o cifra)."""
    return re.search(r"(?<!\w)" + re.escape(s) + r"(?!\w)", testo, flags=re.IGNORECASE) is not None


def parole(testo: str) -> int:
    return len(testo.split())


def _scegli(rng, seq):
    return seq[int(rng.integers(len(seq)))]


_COGN_CACHE = []
NUMERI_LETTERE = ["due", "tre", "quattro", "cinque", "sei", "sette", "otto", "nove", "dieci", "dodici", "quindici"]


def _persona_casuale(rng) -> str:
    if not _COGN_CACHE:
        _COGN_CACHE.extend(_cognomi())
    return f"{_scegli(rng, NOMI_PERSONA)} {_COGN_CACHE[int(rng.integers(len(_COGN_CACHE)))]}"


def _varia(t: str, rng) -> str:
    """Sostituisce ogni gruppo [a|b|c] con una alternativa e gli slot {P} persona, {D} data, {N} numero."""
    t = re.sub(r"\[([^\[\]]+)\]", lambda m: _scegli(rng, m.group(1).split("|")), t)
    t = t.replace("{P}", "\0P").replace("{D}", "\0D").replace("{N}", "\0N")
    t = re.sub("\0P", lambda m: _persona_casuale(rng), t)
    t = re.sub("\0D", lambda m: f"{int(rng.integers(1, 29))} {_scegli(rng, MESI)} {2022 + int(rng.integers(0, 4))}", t)
    t = re.sub("\0N", lambda m: _scegli(rng, NUMERI_LETTERE), t)
    return t


def _euro(x: float) -> str:
    return f"{x:.2f}".replace(".", ",")


def _ora(m: int) -> str:
    return f"{m // 60}:{m % 60:02d}"


def _pct(x: float) -> str:
    s = f"{x:.1f}".replace(".", ",")
    return (s[:-2] if s.endswith(",0") else s) + "%"


def _data_txt(d: _dt.date, stile: str) -> str:
    return f"{d.day} {MESI[d.month - 1]} {d.year}" if stile == "formale" else f"{d.day:02d}/{d.month:02d}/{d.year}"


def _art(art: str, nome: str) -> str:
    return art + ("" if art.endswith("'") else " ") + nome


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def _cognomi():
    return [o + v + c + e for o in _ON for v in _VO for c in _CL for e in _EN]


def _marchi():
    return [a + b for a in _BON for b in _BEN]


def _data_casuale(rng, inizio=_dt.date(2023, 1, 1), giorni=900):
    return inizio + _dt.timedelta(days=int(rng.integers(giorni)))


# ---------------------------------------------------------------------------
# Rendering dei documenti (tre stili + refusi rari)
# ---------------------------------------------------------------------------
def _intest(s, marchio, stile, con_indirizzo=True):
    ind = ""
    if con_indirizzo:
        ind = f", {s['via']} {s['civico']}" + (f", vicino {s['rif'][0]}" if s["rif"] else "")
    if stile == "tabella":
        return f"{marchio} | sede di {s['nome']}" + (ind.replace(", ", " | ", 1) if ind else "")
    return f"{marchio}, sede di {s['nome']}{ind}."


def _riempi(testo, tipo, rng, obiettivo):
    pool = list(RIEMPI[tipo])
    ordine = rng.permutation(len(pool))
    for k in ordine:
        if parole(testo) >= obiettivo:
            break
        frase = _varia(pool[int(k)], rng)
        if parole(testo) + parole(frase) > MAX_PAROLE:
            continue
        testo = testo + (" " if not testo.endswith("\n") else "") + frase
    return testo


def _refuso(testo, protetti, rng):
    cand = [m for m in re.finditer(r"(?<!\w)[a-zàèéìòù]{6,}(?!\w)", testo) if m.group(0).lower() not in protetti]
    if not cand:
        return testo
    m = cand[int(rng.integers(len(cand)))]
    w = m.group(0)
    i = int(rng.integers(1, len(w) - 2))
    w2 = w[:i] + w[i + 1] + w[i] + w[i + 2:]
    return testo[:m.start()] + w2 + testo[m.end():]


def _protetti(*testi):
    out = set()
    for t in testi:
        out.update(w.lower() for w in re.findall(r"\w+", t))
    return out


def _finalizza(testo, tipo, rng, protetti, p_refuso=0.07):
    testo = _riempi(testo, tipo, rng, int(rng.integers(55, 101)))
    if rng.random() < p_refuso:
        testo = _refuso(testo, protetti, rng)
    assert parole(testo) <= MAX_PAROLE, (parole(testo), testo)
    return testo


def r_listino(s, prezzi, data, stile, stato, marchio, rng):
    voci = [(PRODOTTI[p], prezzi[p]) for p in sorted(prezzi)]
    if stile == "formale":
        corpo = "; ".join(f"{_art(pr[1], pr[0])} {_euro(x)}" for pr, x in voci)
        t = (f"Listino prezzi. {_intest(s, marchio, stile)} In vigore dal {_data_txt(data, stile)}. "
             f"Prezzo in euro di ciascun prodotto: {corpo}.")
    elif stile == "telegrafico":
        corpo = " - ".join(f"{pr[0]} {_euro(x)}" for pr, x in voci)
        t = f"LISTINO {_intest(s, marchio, stile)} Dal {_data_txt(data, stile)}. Prezzo in euro: {corpo}."
    else:
        righe = "\n".join(f"{pr[0]} | {_euro(x)}" for pr, x in voci)
        t = f"{_intest(s, marchio, stile)}\nListino dal {_data_txt(data, stile)}\nprodotto | prezzo in euro\n{righe}\n"
    stato_txt = _varia(_scegli(rng, STATO_BOZZA if stato == "bozza" else STATO_OK), rng)
    t = (stato_txt + " " + t) if stato == "bozza" else (t + ("" if t.endswith("\n") else " ") + stato_txt)
    prot = _protetti(s["nome"], s["via"], s["rif"][0] if s["rif"] else "", marchio,
                     " ".join(PRODOTTI[p][0] for p in prezzi), "costa prezzo listino")
    return _finalizza(t, "listino", rng, prot)


def r_orari(s, orari, data, stile, stato, marchio, rng):
    (fa, fc), (sa, sc), dom = orari["fer"], orari["sab"], orari["dom"]
    if stile == "formale":
        d = (f"la domenica dalle {_ora(dom[0])} alle {_ora(dom[1])}." if dom
             else "la domenica resta chiusa.")
        t = (f"Orari di apertura. {_intest(s, marchio, stile)} Validi dal {_data_txt(data, stile)}. "
             f"Nei giorni feriali (dal lunedì al venerdì) la sede apre alle {_ora(fa)} e chiude alle {_ora(fc)}; "
             f"il sabato dalle {_ora(sa)} alle {_ora(sc)}; {d}")
    elif stile == "telegrafico":
        d = f"{_ora(dom[0])}-{_ora(dom[1])}" if dom else "chiuso"
        t = (f"ORARI {_intest(s, marchio, stile)} Dal {_data_txt(data, stile)}. Nei giorni feriali (lun-ven): "
             f"apre {_ora(fa)}, chiude {_ora(fc)}. Sabato: {_ora(sa)}-{_ora(sc)}. Domenica: {d}.")
    else:
        d = f"{_ora(dom[0])} | {_ora(dom[1])}" if dom else "chiuso | chiuso"
        t = (f"{_intest(s, marchio, stile)}\nOrari dal {_data_txt(data, stile)}\ngiorno | apre | chiude\n"
             f"nei giorni feriali (lun-ven) | {_ora(fa)} | {_ora(fc)}\nsabato | {_ora(sa)} | {_ora(sc)}\ndomenica | {d}\n")
    stato_txt = _varia(_scegli(rng, STATO_BOZZA if stato == "bozza" else STATO_OK), rng)
    t = (stato_txt + " " + t) if stato == "bozza" else (t + ("" if t.endswith("\n") else " ") + stato_txt)
    prot = _protetti(s["nome"], s["via"], s["rif"][0] if s["rif"] else "", marchio,
                     "apre chiude sabato domenica feriali orari")
    return _finalizza(t, "orari", rng, prot)


def r_faq(s, faq, data, stile, stato, marchio, rng):
    righe = []
    for k in sorted(faq):
        tema = TEMI_FAQ[k]
        r = tema["risp"][faq[k]]
        dom_txt, frase = tema["formale"].split("? ", 1)
        if stile == "formale":
            righe.append(f"{dom_txt}? {frase.format(r=r)}")
        elif stile == "telegrafico":
            righe.append(f"{dom_txt}? {_cap(r)}.")
        else:
            righe.append(f"{dom_txt}? | {r}")
    if stile == "tabella":
        t = f"{_intest(s, marchio, stile)}\nDomande frequenti, aggiornate al {_data_txt(data, stile)}\n" + "\n".join(righe) + "\n"
    else:
        t = (f"Domande frequenti dei clienti. {_intest(s, marchio, stile)} Aggiornate al "
             f"{_data_txt(data, stile)}. " + " ".join(righe))
    stato_txt = _varia(_scegli(rng, STATO_BOZZA if stato == "bozza" else STATO_OK), rng)
    t = (stato_txt + " " + t) if stato == "bozza" else (t + ("" if t.endswith("\n") else " ") + stato_txt)
    prot = _protetti(s["nome"], s["via"], s["rif"][0] if s["rif"] else "", marchio,
                     " ".join(TEMI_FAQ[k]["chiave"] + " " + " ".join(TEMI_FAQ[k]["risp"]) for k in faq))
    return _finalizza(t, "faq", rng, prot)


def r_contratto(f, data, stile, stato, marchio, rng, extra=None):
    g, pen, cons = f["pag"], _pct(f["pen"]), f"{f['cons'][0]} e {f['cons'][1]}"
    if stile == "formale":
        t = (f"Contratto di fornitura di {f['merce']} tra {marchio} e {f['nome']}, stipulato il "
             f"{_data_txt(data, stile)}. Il pagamento avviene a {g} giorni dalla data della fattura. "
             f"In caso di ritardo nella consegna si applica una penale pari a {pen} del valore dell'ordine. "
             f"Le consegne sono previste nei giorni di {cons}.")
    elif stile == "telegrafico":
        t = (f"CONTRATTO {f['nome']} / {marchio} - fornitura {f['merce']}. Firmato il {_data_txt(data, stile)}. "
             f"Pagamento: {g} giorni data fattura. Penale per ritardo: {pen}. Consegna: {cons}.")
    else:
        t = (f"Contratto di fornitura\nfornitore | {f['nome']}\ncliente | {marchio}\nmerce | {f['merce']}\n"
             f"data | {_data_txt(data, stile)}\npagamento | {g} giorni\npenale per ritardo | {pen}\n"
             f"consegna | {cons}\n")
    if extra:  # clausole che i contratti Lumen non hanno (solo altro locale)
        sep = "\n" if stile == "tabella" else " "
        if stile == "tabella":
            t += f"ordine minimo | {extra[0]} euro\ntermine di disdetta | {extra[1]} giorni\n"
        else:
            t += f"{sep}Ordine minimo di {extra[0]} euro; termine di disdetta di {extra[1]} giorni."
    stato_txt = _varia(_scegli(rng, STATO_BOZZA if stato == "bozza" else STATO_OK), rng)
    t = (stato_txt + " " + t) if stato == "bozza" else (t + ("" if t.endswith("\n") else " ") + stato_txt)
    prot = _protetti(f["nome"], f["merce"], marchio, "pagamento penale consegna contratto " + cons)
    return _finalizza(t, "contratto", rng, prot)


def _decisione(soggetto, valore, stile):
    if soggetto == "dehors":
        return {"formale": f"si stabilisce l'apertura serale del dehors fino alle {valore}",
                "telegrafico": f"dehors aperto fino alle {valore}",
                "tabella": f"dehors aperto fino alle {valore}"}[stile]
    return {"formale": f"si fissa il menù pranzo a {valore} euro",
            "telegrafico": f"menù pranzo a {valore} euro",
            "tabella": f"menù pranzo a {valore} euro"}[stile]


def r_verbale(s, soggetto, valore, data, presenti, stile, stato, marchio, rng):
    dec = _decisione(soggetto, valore, stile)
    rumore = _varia(RIEMPI["verbale"][0], rng)
    if stile == "formale":
        t = (f"Verbale della riunione del {_data_txt(data, stile)}. {_intest(s, marchio, stile, False)} "
             f"Presenti: {', '.join(presenti)}. Primo punto: {rumore[0].lower() + rumore[1:]} "
             f"Secondo punto: {dec}.")
    elif stile == "telegrafico":
        t = (f"RIUNIONE {_data_txt(data, stile)} - {_intest(s, marchio, stile, False)} Presenti: "
             f"{', '.join(presenti)}. Punto 1: {rumore} Punto 2: {dec}.")
    else:
        t = (f"Verbale di riunione\n{_intest(s, marchio, stile, False)}\ndata | {_data_txt(data, stile)}\n"
             f"presenti | {', '.join(presenti)}\npunto 1 | {rumore}\npunto 2 | {dec}\n")
    stato_txt = _varia(_scegli(rng, STATO_BOZZA if stato == "bozza" else STATO_VERB_OK), rng)
    t = (stato_txt + " " + t) if stato == "bozza" else (t + ("" if t.endswith("\n") else " ") + stato_txt)
    prot = _protetti(s["nome"], marchio, " ".join(presenti), "dehors aperto apertura menù pranzo")
    return _finalizza(t, "verbale", rng, prot)


def r_avviso(s, marchio, data, stile, rng):
    ev = _varia(_scegli(rng, EVENTI_AVVISO), rng)
    if stile == "tabella":
        t = f"Avviso al pubblico\n{_intest(s, marchio, stile, False)}\ndata | {_data_txt(data, stile)}\n{ev}\n"
    elif stile == "telegrafico":
        t = f"AVVISO {_intest(s, marchio, stile, False)} {_data_txt(data, stile)}. {ev}"
    else:
        t = f"Avviso al pubblico. {_intest(s, marchio, stile, False)} Comunicazione del {_data_txt(data, stile)}. {ev}"
    return _finalizza(t, "avviso", rng, _protetti(s["nome"], marchio))


# ---------------------------------------------------------------------------
# Mondo: fatti inventati
# ---------------------------------------------------------------------------
def _crea_sede(nome, via, rif, rm, n_versioni):
    k = int(rm.integers(9, 12))
    prodotti = sorted(int(i) for i in rm.choice(len(PRODOTTI), size=k, replace=False))
    prezzi = {p: round(PRODOTTI[p][3] + float(rm.choice([-0.2, -0.1, 0.0, 0.1, 0.2, 0.3])), 2) for p in prodotti}
    orari = {"fer": (int(rm.choice(range(375, 466, 15))), int(rm.choice(range(1125, 1246, 15)))),
             "sab": (int(rm.choice(range(405, 526, 15))), int(rm.choice(range(1155, 1336, 15)))),
             "dom": None if rm.random() < 0.25 else
             (int(rm.choice(range(465, 586, 15))), int(rm.choice(range(765, 1156, 15))))}
    nt = int(rm.integers(5, 7))
    temi = sorted(int(i) for i in rm.choice(len(TEMI_FAQ), size=nt, replace=False))
    faq = {t: int(rm.integers(3)) for t in temi}
    soggetto = "dehors" if rm.random() < 0.5 else "menu"
    if soggetto == "dehors":
        pool = [_ora(m) for m in range(1200, 1441, 5)]                               # 20:00 ... 24:00 a passi di 5 minuti
    else:
        pool = [_euro(9.5 + 0.1 * i) for i in range(61)]                             # 9,50 ... 15,50 a passi di 10 centesimi
    valori = [pool[int(i)] for i in rm.choice(len(pool), size=n_versioni, replace=False)]
    d0 = _dt.date(2023, 1, 1) + _dt.timedelta(days=int(rm.integers(0, 300)))
    date = []
    for _ in range(n_versioni):
        date.append(d0)
        d0 = d0 + _dt.timedelta(days=int(rm.integers(25, 140)))
    return dict(nome=nome, via=via, civico=int(rm.integers(1, 120)), rif=rif, prezzi=prezzi, orari=orari,
                faq=faq, soggetto=soggetto, pool=pool, valori=valori, date_verbali=date)


def _crea_fornitore(nome, merce_idx, rm):
    cons = sorted(int(i) for i in rm.choice(len(GIORNI), size=2, replace=False))
    return dict(nome=nome, merce=MERCI[merce_idx][0], merce_idx=merce_idx,
                pag=int(rm.choice(PAGAMENTI)), pen=float(rm.choice(PENALI)),
                cons=(GIORNI[cons[0]], GIORNI[cons[1]]))


def _altera_prezzi(prezzi, rng):
    return {p: round(x + float(rng.choice([-0.3, -0.2, -0.1, 0.1, 0.2, 0.3])), 2) for p, x in prezzi.items()}


def _altera_orari(orari, rng):
    def sp(m):
        return m + int(rng.choice([-60, -30, 30, 60]))
    out = {"fer": tuple(sp(m) for m in orari["fer"]), "sab": tuple(sp(m) for m in orari["sab"])}
    out["dom"] = None if orari["dom"] is None else tuple(sp(m) for m in orari["dom"])
    return out


def _altera_faq(faq, rng):
    return {t: (a + int(rng.integers(1, 3))) % 3 for t, a in faq.items()}


def _altera_forn(f, rng):
    g = dict(f)
    g["pag"] = int(rng.choice([p for p in PAGAMENTI if p != f["pag"]]))
    g["pen"] = float(rng.choice([p for p in PENALI if p != f["pen"]]))
    altri = [d for d in GIORNI if d not in f["cons"]]
    c = sorted(int(i) for i in rng.choice(len(altri), size=2, replace=False))
    g["cons"] = tuple(sorted((altri[c[0]], altri[c[1]]), key=GIORNI.index))
    return g


# ---------------------------------------------------------------------------
# Generatore
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Redattori: ogni documento ha un profilo di scrittura (registro e lessico d'uso)
# ---------------------------------------------------------------------------
# Scelta di progetto (mia, senza fonte esterna): la variazione riguarda parole che le
# domande non usano, così gold e unicità non cambiano; il profilo è registrato nel documento.
PROFILI = {
    "burocratico": dict(
        sost={"personale": "addetti", "staff": "addetti", "comunicate": "notificate", "esposte": "affisse",
              "disponibile": "reperibile", "consultabile": "visionabile", "gratuita": "a titolo gratuito",
              "gratuito": "a titolo gratuito", "ringraziamo": "si ringrazia", "segnalazioni": "rilievi",
              "suggerimenti": "osservazioni", "chiarimenti": "delucidazioni", "scontrino": "documento fiscale",
              "ricevuta": "quietanza", "quaderno": "registro", "volentieri": "con piacere",
              "arredi": "dotazioni", "ferie": "congedi", "lampade": "corpi illuminanti"},
        chiusura="Distinti saluti, {P}."),
    "colloquiale": dict(
        sost={"personale": "ragazzi", "staff": "ragazzi", "comunicate": "segnalate", "esposte": "appese",
              "consultabile": "da guardare", "gratuita": "gratis", "gratuito": "gratis", "rivolgersi": "parlare",
              "quaderno": "taccuino", "ringraziamo": "grazie di cuore", "segnalazioni": "commenti",
              "chiarimenti": "spiegazioni", "proposta": "idea", "arredi": "mobili", "lampade": "luci",
              "ferie": "vacanze", "sempre": "davvero"},
        chiusura="Un saluto a tutti da {P}!"),
    "sbrigativo": dict(
        sost={"personale": "pers", "staff": "pers", "disponibile": "disp", "consultabile": "cons",
              "comunicate": "com", "responsabile": "resp", "segnalazioni": "segn", "suggerimenti": "sugg",
              "chiarimenti": "chiar", "informazione": "info", "condizioni": "cond", "contestazioni": "contest"},
        chiusura=None),
}
NOMI_PROFILI = sorted(PROFILI)


def _parole_dei_fatti() -> set:
    """Parole che appartengono ai fatti o alle risposte (FAQ, prodotti, merci): i profili non le toccano."""
    t = " ".join(" ".join(x["risp"]) + " " + x["chiave"] for x in TEMI_FAQ)
    t += " " + " ".join(" ".join(str(y) for y in p) for p in PRODOTTI) + " " + " ".join(" ".join(str(y) for y in m) for m in MERCI)
    return set(re.findall(r"\w+", t.lower()))


for _p in PROFILI.values():
    _pf = _parole_dei_fatti()
    _p["sost"] = {k: v for k, v in _p["sost"].items() if k not in _pf}


def _indice_profilo(etichetta: str) -> int:
    return int(hashlib.sha1(etichetta.encode("utf-8")).hexdigest(), 16) % len(NOMI_PROFILI)


def _applica_profilo(testo: str, chiave, sede) -> tuple:
    """Profilo della sede (70%) o del singolo documento (30%); restituisce (testo, nome profilo)."""
    h = int(hashlib.sha1(repr(chiave).encode("utf-8")).hexdigest(), 16)
    nome = NOMI_PROFILI[_indice_profilo(str(sede)) if h % 10 < 7 else h % len(NOMI_PROFILI)]
    prof = PROFILI[nome]
    nuovo = testo
    for src, dst in prof["sost"].items():
        def ric(m, dst=dst):
            w = m.group(0)
            return dst.upper() if w.isupper() and len(w) > 1 else (dst[:1].upper() + dst[1:] if w[:1].isupper() else dst)
        nuovo = re.sub(r"(?<!\w)" + re.escape(src) + r"(?!\w)", ric, nuovo, flags=re.IGNORECASE)
    if prof["chiusura"]:
        if not _COGN_CACHE:
            _COGN_CACHE.extend(_cognomi())
        cogn = _COGN_CACHE
        firma = f"{NOMI_PERSONA[h % len(NOMI_PERSONA)]} {cogn[(h // 7) % len(cogn)]}"
        prof = dict(prof, chiusura=prof["chiusura"].replace("{P}", firma))
    if prof["chiusura"] and "\n" not in nuovo.rstrip("\n"):
        if parole(nuovo) + parole(prof["chiusura"]) <= MAX_PAROLE:
            nuovo = nuovo.rstrip() + " " + prof["chiusura"]
    elif prof["chiusura"] and parole(nuovo) + parole(prof["chiusura"]) <= MAX_PAROLE:
        nuovo = nuovo.rstrip("\n") + "\n" + prof["chiusura"] + "\n"
    if parole(nuovo) > MAX_PAROLE:
        nuovo = testo
    return nuovo, nome


def genera(seme, n_sedi=8, n_forn=6, n_versioni=4, difficolta=1, con_controlli=False):
    """Restituisce (documenti, domande); con con_controlli=True anche i controlli usati dai test."""
    assert difficolta in LIVELLI and 2 <= n_versioni <= 8 and 2 <= n_forn <= len(MERCI)
    assert 2 <= n_sedi <= 300
    par = LIVELLI[difficolta]
    base = [int(seme), n_sedi, n_forn, n_versioni]
    rm = np.random.default_rng(base + [11])               # fatti (non dipendono dalla difficoltà)
    rs = np.random.default_rng(base + [33])               # stile dei documenti approvati
    rd = np.random.default_rng(base + [22, difficolta])   # distrattori
    rq = np.random.default_rng(base + [44, difficolta])   # domande

    # --- nomi ---
    combo = [f"{t} {n}" for t in TIPI_LUOGO for n in NOMI_LUOGO]
    perm = rm.permutation(len(combo))
    nomi_sedi = [combo[int(i)] for i in perm[:n_sedi]]
    luoghi_liberi = [combo[int(i)] for i in perm[n_sedi:]]
    cogn = _cognomi()
    pc = rm.permutation(len(cogn))
    vie = [f"via {_scegli(rm, NOMI_PERSONA)} {cogn[int(pc[i])]}" for i in range(n_sedi + 400)]
    persone = [f"{_scegli(rm, NOMI_PERSONA)} {cogn[int(pc[n_sedi + 400 + i])]}" for i in range(60)]
    rifs = [LUOGHI_RIF[int(i)] for i in rm.permutation(len(LUOGHI_RIF))]
    sedi = [_crea_sede(nomi_sedi[i], vie[i], rifs[i] if i < len(rifs) else None, rm, n_versioni)
            for i in range(n_sedi)]
    marchi = _marchi()
    pm = rm.permutation(len(marchi))
    pmerci = rm.permutation(len(MERCI))
    forn = [_crea_fornitore(f"{MERCI[int(pmerci[i])][1]} {marchi[int(pm[i])]}", int(pmerci[i]), rm)
            for i in range(n_forn)]

    docs = []   # dict(chiave, tipo, sede, data, testo)

    def aggiungi(chiave, tipo, sede, data, testo):
        testo, profilo = _applica_profilo(testo, chiave, sede)
        docs.append(dict(chiave=chiave, tipo=tipo, sede=sede, data=data.isoformat(), testo=testo, profilo=profilo))

    def stile(r):
        return STILI[int(r.integers(len(STILI)))]

    # --- documenti approvati Lumen ---
    for i, s in enumerate(sedi):
        sf = f"Lumen {s['nome']}"
        d = _data_casuale(rs)
        aggiungi(("listino", i), "listino", sf, d, r_listino(s, s["prezzi"], d, stile(rs), "ok", MARCHIO, rs))
        d = _data_casuale(rs)
        aggiungi(("orari", i), "orari", sf, d, r_orari(s, s["orari"], d, stile(rs), "ok", MARCHIO, rs))
        d = _data_casuale(rs)
        aggiungi(("faq", i), "faq", sf, d, r_faq(s, s["faq"], d, stile(rs), "ok", MARCHIO, rs))
        for v, (val, d) in enumerate(zip(s["valori"], s["date_verbali"])):
            pres = [persone[int(j)] for j in rs.choice(len(persone), size=3, replace=False)]
            aggiungi(("verbale", i, v), "verbale", sf, d,
                     r_verbale(s, s["soggetto"], val, d, pres, stile(rs), "ok", MARCHIO, rs))
    for j, f in enumerate(forn):
        d = _data_casuale(rs)
        aggiungi(("contratto", j), "contratto", "Lumen (tutte le sedi)", d,
                 r_contratto(f, d, stile(rs), "ok", MARCHIO, rs))
    # --- bozze non approvate (distrattori quasi identici) ---
    def n_bozze():
        return int(rd.integers(1, par["max_bozze"] + 1)) if rd.random() < par["p_bozza"] else 0

    for i, s in enumerate(sedi):
        sf = f"Lumen {s['nome']}"
        for b in range(n_bozze()):
            d = _data_casuale(rd)
            aggiungi(("bozza", "listino", i, b), "bozza", sf, d,
                     r_listino(s, _altera_prezzi(s["prezzi"], rd), d, stile(rd), "bozza", MARCHIO, rd))
        for b in range(n_bozze()):
            d = _data_casuale(rd)
            aggiungi(("bozza", "orari", i, b), "bozza", sf, d,
                     r_orari(s, _altera_orari(s["orari"], rd), d, stile(rd), "bozza", MARCHIO, rd))
        for b in range(n_bozze()):
            d = _data_casuale(rd)
            aggiungi(("bozza", "faq", i, b), "bozza", sf, d,
                     r_faq(s, _altera_faq(s["faq"], rd), d, stile(rd), "bozza", MARCHIO, rd))
        for b in range(n_bozze()):
            altri = [v for v in s["pool"] if v != s["valori"][-1]]
            val = _scegli(rd, altri)
            d = s["date_verbali"][-1] + _dt.timedelta(days=int(rd.integers(-200, 120)))
            pres = [persone[int(j)] for j in rd.choice(len(persone), size=3, replace=False)]
            aggiungi(("bozza", "verbale", i, b), "bozza", sf, d,
                     r_verbale(s, s["soggetto"], val, d, pres, stile(rd), "bozza", MARCHIO, rd))
    for j, f in enumerate(forn):
        for b in range(n_bozze()):
            d = _data_casuale(rd)
            aggiungi(("bozza", "contratto", j, b), "bozza", "Lumen (tutte le sedi)", d,
                     r_contratto(_altera_forn(f, rd), d, stile(rd), "bozza", MARCHIO, rd))

    # --- avvisi irrilevanti ---
    n_avv = int(round(par["avvisi"] * n_sedi))
    for a in range(n_avv):
        i = int(rd.integers(n_sedi))
        d = _data_casuale(rd)
        aggiungi(("avviso", a), "avviso", f"Lumen {sedi[i]['nome']}", d,
                 r_avviso(sedi[i], MARCHIO, d, stile(rd), rd))

    # --- altro locale inventato con struttura simile ---
    n_alt = max(2, int(round(par["quota_altro"] * n_sedi)))
    vie_alt = vie[n_sedi:]
    for a in range(n_alt):
        if rd.random() < par["condivisi"]:
            nome = sedi[int(rd.integers(n_sedi))]["nome"]          # stesso luogo di una sede Lumen
        else:
            nome = luoghi_liberi[a]
        rif = rifs[int(rd.integers(len(rifs)))] if rd.random() < 0.5 else None
        s2 = _crea_sede(nome, vie_alt[a], rif, rd, 2)
        sf = f"Morvane {nome}"
        d = _data_casuale(rd)
        aggiungi(("altro", "listino", a), "altro_locale", sf, d,
                 r_listino(s2, s2["prezzi"], d, stile(rd), "ok", ALTRO, rd))
        d = _data_casuale(rd)
        aggiungi(("altro", "orari", a), "altro_locale", sf, d,
                 r_orari(s2, s2["orari"], d, stile(rd), "ok", ALTRO, rd))
        d = _data_casuale(rd)
        aggiungi(("altro", "faq", a), "altro_locale", sf, d,
                 r_faq(s2, s2["faq"], d, stile(rd), "ok", ALTRO, rd))
    n_alt_f = max(2, int(round(par["quota_altro"] * n_forn)))
    for a in range(n_alt_f):
        f2 = _crea_fornitore(f"{MERCI[forn[a % n_forn]['merce_idx']][1]} {marchi[int(pm[n_forn + a])]}",
                             forn[a % n_forn]["merce_idx"], rd)          # stessa merce di un fornitore Lumen
        d = _data_casuale(rd)
        extra = (int(rd.choice([50, 80, 100, 150, 200])), int(rd.choice([30, 60, 90])))
        aggiungi(("altro", "contratto", a), "altro_locale", "Morvane (tutte le sedi)", d,
                 r_contratto(f2, d, stile(rd), "ok", ALTRO, rd, extra=extra))

    # --- id: ordine casuale, così l'id non rivela tipo né data ---
    ordine = rd.permutation(len(docs))
    id_di = {}
    documenti = []
    for nuovo, vecchio in enumerate(ordine):
        dc = docs[int(vecchio)]
        did = f"D{nuovo:04d}"
        id_di[dc["chiave"]] = did
        documenti.append(dict(id=did, tipo=dc["tipo"], sede=dc["sede"], data=dc["data"], testo=dc["testo"],
                              profilo=dc["profilo"]))

    domande, controlli = _crea_domande(sedi, forn, documenti, id_di, difficolta, rq)
    if con_controlli:
        return documenti, domande, controlli
    return documenti, domande


# ---------------------------------------------------------------------------
# Domande
# ---------------------------------------------------------------------------
class _Indice:
    """Indice invertito per sapere in fretta quali documenti contengono una stringa."""

    def __init__(self, documenti):
        self.testi = [d["testo"] for d in documenti]
        post = {}
        for i, t in enumerate(self.testi):
            for w in set(re.findall(r"\w+", t.lower())):
                post.setdefault(w, []).append(i)
        self.post = {w: frozenset(v) for w, v in post.items()}
        self.cache = {}

    def con(self, s):
        if s not in self.cache:
            cand = None
            for w in re.findall(r"\w+", s.lower()):
                p = self.post.get(w, frozenset())
                cand = p if cand is None else cand & p
            self.cache[s] = frozenset(i for i in (cand or ()) if contiene(self.testi[i], s))
        return self.cache[s]

    def tutti(self, stringhe):
        out = None
        for s in stringhe:
            out = self.con(s) if out is None else out & self.con(s)
        return out


def _coppie(n, rq, massimo=300):
    """Coppie (a, b) con a < b; se sono troppe ne prende un campione (determinato da rq)."""
    tutte = n * (n - 1) // 2
    if tutte <= massimo:
        return [(a, b) for a in range(n) for b in range(a + 1, n)]
    out, visti = [], set()
    while len(out) < massimo:
        a, b = sorted(int(x) for x in rq.choice(n, size=2, replace=False))
        if (a, b) not in visti:
            visti.add((a, b))
            out.append((a, b))
    return out


def _crea_domande(sedi, forn, documenti, id_di, difficolta, rq):
    per_id = {d["id"]: d for d in documenti}
    idx = _Indice(documenti)
    pos_approvati = frozenset(i for i, d in enumerate(documenti) if d["tipo"] in TIPI_APPROVATI)

    def rispondono(marc, risp):
        return sorted(documenti[i]["id"] for i in idx.tutti(list(marc) + [risp]) & pos_approvati)

    def unica(gid, marc, risp):
        """gold sufficiente (contiene marcatori e risposta) e unico tra i documenti approvati."""
        return rispondono(marc, risp) == [gid]

    def assente(marc, termine):
        """nessun documento (approvato o no) contiene insieme i marcatori e il termine chiesto."""
        return not idx.tutti(list(marc) + [termine])

    cand = {t: {} for t in "LPMVN"}   # tipo -> famiglia -> lista di candidati

    def add(tipo, fam, q):
        cand[tipo].setdefault(fam, []).append(q)

    # ---- prezzi ----
    for i, s in enumerate(sedi):
        gid = id_di[("listino", i)]
        rif = s["rif"]
        for p, (nome, art, dart, _, peri) in enumerate(PRODOTTI):
            tmpl = [f"Quanto costa {_art(art, nome)} nella sede Lumen di {{S}}?",
                    f"Qual è il prezzo {_art(dart, nome)} nella sede Lumen di {{S}}?"]
            if p in s["prezzi"]:
                risp = _euro(s["prezzi"][p])
                marc = ["Lumen", s["nome"], nome]
                if unica(gid, marc, risp):
                    for t in tmpl:
                        add("L", "prezzo", dict(domanda=t.format(S=s["nome"]), risposta=risp, gold=[gid],
                                                ctrl=dict(marcatori=marc)))
                    P = _p_prezzo(art, nome, peri, s, difficolta)
                    marc_p = ["Lumen", P[1], nome]
                    if unica(gid, marc_p, risp):
                        add("P", "prezzo", dict(domanda=P[0], risposta=risp, gold=[gid], ctrl=dict(marcatori=marc_p)))
            else:
                marc = ["Lumen", s["nome"]]
                if assente(marc, nome):
                    for t in tmpl:
                        add("N", "prezzo", dict(domanda=t.format(S=s["nome"]), risposta="", gold=[],
                                                ctrl=dict(marcatori=marc, termine=nome)))
    # ---- orari ----
    for i, s in enumerate(sedi):
        gid = id_di[("orari", i)]
        for q in ("fer", "sab", "dom"):
            if s["orari"][q] is None:
                continue
            for k, verbo in enumerate(("apre", "chiude")):
                risp = _ora(s["orari"][q][k])
                marc = ["Lumen", s["nome"], PAROLA_GIORNO[q]]
                tmpl = [f"A che ora {verbo} {QUANDO[q]} la sede Lumen di {{S}}?",
                        f"{_cap(QUANDO[q])} a che ora {verbo} la sede Lumen di {{S}}?"]
                if unica(gid, marc, risp):
                    for t in tmpl:
                        add("L", "orario", dict(domanda=t.format(S=s["nome"]), risposta=risp, gold=[gid],
                                                ctrl=dict(marcatori=marc)))
                    P = _p_orario(q, k, s, difficolta)
                    marc_p = ["Lumen", P[1], PAROLA_GIORNO[q]]
                    if unica(gid, marc_p, risp):
                        add("P", "orario", dict(domanda=P[0], risposta=risp, gold=[gid], ctrl=dict(marcatori=marc_p)))
        for frase, termine in FESTIVI_N:
            marc = ["Lumen", s["nome"]]
            if assente(marc, termine):
                for k, verbo in enumerate(("apre", "chiude")):
                    for t in (f"A che ora {verbo} {frase} la sede Lumen di {{S}}?",
                              f"{_cap(frase)} a che ora {verbo} la sede Lumen di {{S}}?"):
                        add("N", "orario", dict(domanda=t.format(S=s["nome"]), risposta="", gold=[],
                                                ctrl=dict(marcatori=marc, termine=termine)))
    # ---- FAQ ----
    for i, s in enumerate(sedi):
        gid = id_di[("faq", i)]
        for k, tema in enumerate(TEMI_FAQ):
            if k in s["faq"]:
                risp = tema["risp"][s["faq"][k]]
                marc = ["Lumen", s["nome"], tema["chiave"]]
                if unica(gid, marc, risp):
                    for t in tema["L"]:
                        add("L", "faq", dict(domanda=t.format(S=s["nome"]), risposta=risp, gold=[gid],
                                             ctrl=dict(marcatori=marc)))
                    P = _p_faq(tema, s, difficolta)
                    marc_p = ["Lumen", P[1], tema["chiave"]]
                    if unica(gid, marc_p, risp):
                        add("P", "faq", dict(domanda=P[0], risposta=risp, gold=[gid], ctrl=dict(marcatori=marc_p)))
            else:
                marc = ["Lumen", s["nome"]]
                if assente(marc, tema["chiave"]):
                    for t in tema["L"]:
                        add("N", "faq", dict(domanda=t.format(S=s["nome"]), risposta="", gold=[],
                                             ctrl=dict(marcatori=marc, termine=tema["chiave"])))
    # ---- contratti ----
    for j, f in enumerate(forn):
        gid = id_di[("contratto", j)]
        valori = {"pagamento": f"{f['pag']} giorni", "penale": _pct(f["pen"]),
                  "consegna": f"{f['cons'][0]} e {f['cons'][1]}"}
        tmpl = {"pagamento": "Qual è il termine di pagamento nel contratto con {F}?",
                "penale": "Qual è la penale per ritardo nel contratto con {F}?",
                "consegna": "Quali sono i giorni di consegna nel contratto con {F}?"}
        for att, risp in valori.items():
            marc = [MARCHIO, f["nome"], att]
            if unica(gid, marc, risp):
                add("L", "contratto", dict(domanda=tmpl[att].format(F=f["nome"]), risposta=risp, gold=[gid],
                                           ctrl=dict(marcatori=marc)))
                P = _p_contratto(att, f, difficolta)
                marc_p = [MARCHIO, f["merce"], att]
                if unica(gid, marc_p, risp):
                    add("P", "contratto", dict(domanda=P, risposta=risp, gold=[gid], ctrl=dict(marcatori=marc_p)))
        for termine, t in (("ordine minimo", "Qual è l'ordine minimo previsto nel contratto con {F}?"),
                           ("disdetta", "Qual è il termine di disdetta nel contratto con {F}?")):
            marc = [f["nome"]]
            if assente(marc, termine):
                add("N", "contratto", dict(domanda=t.format(F=f["nome"]), risposta="", gold=[],
                                           ctrl=dict(marcatori=marc, termine=termine)))

    # ---- confronti (M): due documenti necessari ----
    n = len(sedi)
    for a, b in _coppie(n, rq):
        A, B = sedi[a], sedi[b]
        ga, gb = id_di[("listino", a)], id_di[("listino", b)]
        for p in sorted(set(A["prezzi"]) & set(B["prezzi"])):
            xa, xb = A["prezzi"][p], B["prezzi"][p]
            nome, art = PRODOTTI[p][0], PRODOTTI[p][1]
            if xa != xb and unica(ga, ["Lumen", A["nome"], nome], _euro(xa)) \
                    and unica(gb, ["Lumen", B["nome"], nome], _euro(xb)):
                add("M", "prezzo", dict(
                    domanda=f"Il prezzo {_art(PRODOTTI[p][2], nome)} è più alto nella sede Lumen di {A['nome']} o in quella di {B['nome']}?",
                    risposta=A["nome"] if xa > xb else B["nome"], gold=[ga, gb], ctrl={}))
        ga, gb = id_di[("orari", a)], id_di[("orari", b)]
        for q in ("fer", "sab", "dom"):
            if A["orari"][q] is None or B["orari"][q] is None:
                continue
            for k, (frase, migliore) in enumerate((("Apre prima", min), ("Chiude più tardi", max))):
                xa, xb = A["orari"][q][k], B["orari"][q][k]
                marc_a, marc_b = ["Lumen", A["nome"], PAROLA_GIORNO[q]], ["Lumen", B["nome"], PAROLA_GIORNO[q]]
                if xa != xb and unica(ga, marc_a, _ora(xa)) and unica(gb, marc_b, _ora(xb)):
                    vince = A["nome"] if migliore(xa, xb) == xa else B["nome"]
                    add("M", "orario", dict(
                        domanda=f"{frase} {QUANDO[q]} la sede Lumen di {A['nome']} o quella di {B['nome']}?",
                        risposta=vince, gold=[ga, gb], ctrl={}))
    for a, b in _coppie(len(forn), rq):
        F1, F2 = forn[a], forn[b]
        ga, gb = id_di[("contratto", a)], id_di[("contratto", b)]
        if F1["pen"] != F2["pen"] and unica(ga, [MARCHIO, F1["nome"], "penale"], _pct(F1["pen"])) \
                and unica(gb, [MARCHIO, F2["nome"], "penale"], _pct(F2["pen"])):
            add("M", "contratto", dict(
                domanda=f"Prevede una penale più alta il contratto con {F1['nome']} o quello con {F2['nome']}?",
                risposta=F1["nome"] if F1["pen"] > F2["pen"] else F2["nome"], gold=[ga, gb], ctrl={}))
        if F1["pag"] != F2["pag"] and unica(ga, [MARCHIO, F1["nome"], "pagamento"], f"{F1['pag']} giorni") \
                and unica(gb, [MARCHIO, F2["nome"], "pagamento"], f"{F2['pag']} giorni"):
            add("M", "contratto", dict(
                domanda=f"Concede più giorni per il pagamento il contratto con {F1['nome']} o quello con {F2['nome']}?",
                risposta=F1["nome"] if F1["pag"] > F2["pag"] else F2["nome"], gold=[ga, gb], ctrl={}))

    # ---- versione vigente (V): l'ultimo verbale della serie ----
    for i, s in enumerate(sedi):
        gid = id_di[("verbale", i, len(s["valori"]) - 1)]
        risp = s["valori"][-1]
        if s["soggetto"] == "dehors":
            marc = ["Lumen", s["nome"], "dehors"]
            tmpl = [f"Fino a che ora resta aperto il dehors nella sede Lumen di {s['nome']}?",
                    f"A che ora chiude il dehors nella sede Lumen di {s['nome']}?"]
        else:
            marc = ["Lumen", s["nome"], "menù pranzo"]
            tmpl = [f"Quanto costa il menù pranzo nella sede Lumen di {s['nome']}?",
                    f"Qual è il prezzo del menù pranzo nella sede Lumen di {s['nome']}?"]
        # unicità: tra i verbali della serie solo l'ultimo contiene il valore vigente
        if unica(gid, marc, risp):
            add("V", "serie", dict(domanda=_scegli(rq, tmpl), risposta=risp, gold=[gid], ctrl=dict(marcatori=marc)))

    # ---- campionamento bilanciato per famiglia ----
    # Le N sono appaiate alle L: per ogni L scelta si prende una N della stessa famiglia
    # (stessi modelli di frase) con il numero di parole più vicino. Così L e N non si
    # distinguono dalla forma (lunghezza, struttura).
    domande, controlli = [], []
    scelte_L = []
    for tipo in "LPMV":
        fam = sorted(cand[tipo])
        visti = set()
        presi = 0
        tentativi = 0
        while presi < Q_PER_TIPO and fam and tentativi < 2000:
            tentativi += 1
            f = fam[int(rq.integers(len(fam)))]
            lista = cand[tipo][f]
            q = lista[int(rq.integers(len(lista)))]
            if q["domanda"] in visti:
                if all(x["domanda"] in visti for x in lista):
                    fam.remove(f)
                continue
            visti.add(q["domanda"])
            domande.append(dict(tipo=tipo, domanda=q["domanda"], risposta=q["risposta"], gold=list(q["gold"])))
            controlli.append(dict(famiglia=f, **q["ctrl"]))
            if tipo == "L":
                scelte_L.append((f, len(q["domanda"].split())))
            presi += 1
    usate = set()
    for f, lung in scelte_L:
        famiglie = [f] if any(x["domanda"] not in usate for x in cand["N"].get(f, [])) else sorted(cand["N"])
        lista = [x for g in famiglie for x in cand["N"][g] if x["domanda"] not in usate]
        if not lista:
            break
        dist = np.array([abs(len(x["domanda"].split()) - lung) for x in lista])
        migliori = np.flatnonzero(dist == dist.min())
        q = lista[int(migliori[int(rq.integers(len(migliori)))])]
        usate.add(q["domanda"])
        domande.append(dict(tipo="N", domanda=q["domanda"], risposta="", gold=[]))
        controlli.append(dict(famiglia=f, **q["ctrl"]))
    assert all(g in per_id for q in domande for g in q["gold"])
    return domande, controlli


def _p_prezzo(art, nome, peri, s, dif):
    """Domanda P sul prezzo: restituisce (testo, riferimento al luogo usato)."""
    if dif == 1:
        return f"Quanto costa {_art(art, nome)} nella sede Lumen di {s['via']}?", s["via"]
    if dif == 2 or not s["rif"]:
        return f"Quanto si paga per {_art(art, nome)} al bar Lumen in {s['via']}?", s["via"]
    luogo = s["rif"][1]
    return f"Quanto si spende per {peri} al bar Lumen a due passi {luogo}?", luogo


def _p_orario(q, k, s, dif):
    if dif == 1:
        return f"A che ora {('apre', 'chiude')[k]} {QUANDO[q]} la sede Lumen di {s['via']}?", s["via"]
    if dif == 2 or not s["rif"]:
        verbo = ("alza la saracinesca", "abbassa la serranda")[k]
        return f"A che ora {verbo} {QUANDO[q]} il bar Lumen in {s['via']}?", s["via"]
    luogo = s["rif"][1]
    if k == 0:
        return f"Da che ora si può fare colazione {QUANDO_P3[q]} al bar Lumen a due passi {luogo}?", luogo
    return f"Fino a che ora si può restare {QUANDO_P3[q]} al bar Lumen a due passi {luogo}?", luogo


def _p_faq(tema, s, dif):
    if dif == 1:
        return tema["L"][0].format(S=s["via"]), s["via"]
    if dif == 2 or not s["rif"]:
        return tema["P2"].format(V=s["via"]), s["via"]
    luogo = s["rif"][1]
    return tema["P3"].format(R="a due passi " + luogo), luogo


def _p_contratto(att, f, dif):
    m = f["merce"]
    peri = MERCI[f["merce_idx"]][2]
    if dif == 1:
        t = {"pagamento": "Qual è il termine di pagamento nel contratto di Caffè Lumen per {m}?",
             "penale": "Qual è la penale per ritardo nel contratto di Caffè Lumen per {m}?",
             "consegna": "Quali sono i giorni di consegna nel contratto di Caffè Lumen per {m}?"}[att]
        return t.format(m=m)
    if dif == 2:
        t = {"pagamento": "Entro quanto tempo Caffè Lumen deve saldare chi gli porta {m}?",
             "penale": "Quanto paga chi porta {m} a Caffè Lumen se arriva in ritardo?",
             "consegna": "In che giorni arriva {m} da Caffè Lumen?"}[att]
        return t.format(m=m)
    t = {"pagamento": "Quanto tempo ha il Caffè Lumen per saldare chi gli fornisce {m}?",
         "penale": "Se il fornitore che porta {m} al Caffè Lumen arriva tardi, quanto gli costa?",
         "consegna": "In quali giorni della settimana il Caffè Lumen riceve {m}?"}[att]
    return t.format(m=peri)


# ---------------------------------------------------------------------------
# Test di accettazione
# ---------------------------------------------------------------------------
CONFIG_TEST = [dict(n_sedi=8, n_forn=6, n_versioni=4), dict(n_sedi=12, n_forn=8, n_versioni=5)]


def _impronta(seme, n_sedi, n_forn, n_versioni, difficolta):
    out = genera(seme, n_sedi, n_forn, n_versioni, difficolta)
    return hashlib.sha256(json.dumps(out, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def esegui_test(semi=range(10)):
    errori = []
    conta = dict(configurazioni=0, documenti=0, domande=0)

    def verifica(cond, msg):
        if not cond:
            errori.append(msg)

    # 1) stesso seme, due esecuzioni: output identico (nello stesso processo e in processi diversi)
    for cfg in CONFIG_TEST:
        for dif in (1, 2, 3):
            for seme in semi:
                a = genera(seme, difficolta=dif, **cfg)
                b = genera(seme, difficolta=dif, **cfg)
                verifica(a == b, f"non deterministico (stesso processo): seme {seme} dif {dif} {cfg}")
    imp = [_impronta(s, 8, 6, 4, d) for s in (0, 5) for d in (1, 3)]
    for hs in ("0", "12345"):
        cmd = [sys.executable, __file__, "--impronte"]
        out = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "PYTHONHASHSEED": hs}).stdout.split()
        verifica(out == imp, f"non deterministico tra processi (PYTHONHASHSEED={hs})")

    nomi_tutti = set()
    for cfg in CONFIG_TEST:
        for dif in (1, 2, 3):
            for seme in semi:
                docs, dom, ctrl = genera(seme, difficolta=dif, con_controlli=True, **cfg)
                conta["configurazioni"] += 1
                conta["documenti"] += len(docs)
                conta["domande"] += len(dom)
                per_id = {d["id"]: d for d in docs}
                tag = f"[seme {seme} dif {dif} {cfg}]"
                sedi_lumen = sorted({d["sede"][6:] for d in docs if d["sede"].startswith("Lumen ") and "tutte" not in d["sede"]})
                fornitori = sorted({m.group(1) for d in docs if d["tipo"] == "contratto"
                                    for m in [re.search(r"(?:tra Caffè Lumen e |CONTRATTO |fornitore \| )([^,/\n]+?)(?:,| / |\n)", d["testo"])] if m})
                nomi_tutti.update(sedi_lumen)
                # 2) id unici, gold esistenti
                verifica(len(per_id) == len(docs), f"id duplicati {tag}")
                for q in dom:
                    for g in q["gold"]:
                        verifica(g in per_id, f"gold inesistente {g} {tag}")
                # 3) lunghezza massima e campi
                for d in docs:
                    verifica(set(d) == {"id", "tipo", "sede", "data", "testo", "profilo"}, f"campi documento {tag}")
                    verifica(parole(d["testo"]) <= MAX_PAROLE, f"{d['id']} ha {parole(d['testo'])} parole {tag}")
                for q in dom:
                    verifica(set(q) == {"tipo", "domanda", "risposta", "gold"}, f"campi domanda {tag}")
                # 4) la risposta compare in almeno un gold (L, P, M, V); gold sufficiente
                for q, c in zip(dom, ctrl):
                    if q["tipo"] in "LPMV":
                        verifica(len(q["gold"]) >= 1 and q["risposta"] != "", f"domanda senza gold {q} {tag}")
                        verifica(any(contiene(per_id[g]["testo"], q["risposta"]) for g in q["gold"]),
                                 f"risposta assente dai gold: {q} {tag}")
                        if q["tipo"] in "LPV":
                            verifica(all(contiene(per_id[q["gold"][0]]["testo"], m) for m in c["marcatori"]),
                                     f"gold non sufficiente: {q} {tag}")
                    if q["tipo"] == "M":
                        verifica(len(q["gold"]) == 2 and q["gold"][0] != q["gold"][1], f"M senza due gold {tag}")
                    # 5) N: nessun documento contiene la risposta
                    if q["tipo"] == "N":
                        verifica(q["gold"] == [], f"N con gold {tag}")
                        colpevoli = [d["id"] for d in docs if all(contiene(d["testo"], m) for m in c["marcatori"])
                                     and contiene(d["testo"], c["termine"])]
                        verifica(not colpevoli, f"N con risposta nel corpus {colpevoli}: {q} {tag}")
                    # 6) P: nessun nome proprio di sede o fornitore
                    if q["tipo"] == "P":
                        for nome in sedi_lumen:
                            verifica(not contiene(q["domanda"], nome) and
                                     not contiene(q["domanda"], nome.split()[-1]), f"P con nome di sede: {q} {tag}")
                        for nome in fornitori:
                            verifica(not contiene(q["domanda"], nome), f"P con nome di fornitore: {q} {tag}")
                # 7) controllo di forma: ogni documento Lumen di sede nomina la sua sede esattamente una volta
                for d in docs:
                    if d["sede"].startswith("Lumen ") and "tutte" not in d["sede"]:
                        n = len(re.findall(r"(?<!\w)" + re.escape(d["sede"][6:]) + r"(?!\w)", d["testo"]))
                        verifica(n == 1, f"{d['id']} nomina la sede {n} volte {tag}")
    print(f"configurazioni controllate: {conta['configurazioni']}  documenti: {conta['documenti']}  "
          f"domande: {conta['domande']}")
    if errori:
        print(f"TEST FALLITI: {len(errori)}")
        for e in errori[:30]:
            print("  -", e)
        return False
    print("TUTTI I TEST SUPERATI (determinismo, gold esistenti, risposte nei gold, N senza risposta, "
          "P senza nomi propri, <=120 parole, una menzione della sede per documento)")
    return True


if __name__ == "__main__":
    if "--impronte" in sys.argv:
        print(" ".join(_impronta(s, 8, 6, 4, d) for s in (0, 5) for d in (1, 3)))
    elif "--test" in sys.argv:
        semi = range(10)
        if "--semi" in sys.argv:
            a, b = sys.argv[sys.argv.index("--semi") + 1].split("-")
            semi = range(int(a), int(b) + 1)
        print(f"Python {sys.version.split()[0]}  numpy {np.__version__}")
        print(f"semi: {list(semi)}")
        sys.exit(0 if esegui_test(semi) else 1)
    elif "--esempio" in sys.argv:
        docs, dom = genera(0, difficolta=2)
        for d in docs[:6]:
            print(json.dumps(d, ensure_ascii=False, indent=1))
        for t in "LPMVN":
            for q in [q for q in dom if q["tipo"] == t][:3]:
                print(json.dumps(q, ensure_ascii=False))
    else:
        print(__doc__)
