"""Konstanten: Netz, Training, Instanzen, Zufalls-Seeds je Zweck, Marken der Verdikte, Regler-Grenzen, Farben und Presets.

Die Namen und Werte der Netz- und Trainingskonstanten (C_CLIP, BATCH, LERNRATE, Zwecke) sind Schnittstelle: die Folge-Demos der Reihe führen eine eigene
Datei mit denselben Namen und Werten."""

# ---------------------------------------------------------------- Netz und Training
C_CLIP = 10.0                              # Beschneidung der Zeigerwerte: u = C tanh(s / sqrt(d))
BATCH = 120                                # Touren je Trainingsschritt (feste Konstante der Demo)
LERNRATE = 1e-3                            # Adam, feste Konstante (nur für das volle Netz bei n = 20 aus drei Werten gewählt, sonst nicht abgestimmt, siehe README)
ADAM_B1, ADAM_B2, ADAM_EPS = 0.9, 0.999, 1e-8
NORM_BEGRENZUNG = 1.0                      # Euklid-Norm des Gradienten wird auf 1 begrenzt
SCHRITTE_STUFEN = (100, 250, 500, 1000, 1500)
SCHRITTE_MAX = 1500                        # Obergrenze des Trainings in der App
ZEITWAECHTER_SEKUNDEN = 100.0              # danach bricht das Training in der App ab, das Zwischenmodell bleibt nutzbar
EVAL_ALLE = 100                            # Messpunkt der Validierungskurve in der App (Schritte)
EVAL_ALLE_FROZEN = 250                     # Messpunkt der eingefrorenen Lernkurven
LETZTE_MESSPUNKTE = 3                      # Endwert der Lernkurve = Mittel der letzten drei Messpunkte

# ---------------------------------------------------------------- Netzvarianten
VARIANTEN = ("voll", "einbettung", "attention", "vorwaerts")   # Schlüssel in den Dateinamen
VARIANTE_ATTN_FFN = {"voll": (True, True), "einbettung": (False, False), "attention": (True, False), "vorwaerts": (False, True)}
VARIANTE_ANZEIGE = {
    "voll": "Eine Schicht (Attention + Vorwärtsnetz)",
    "einbettung": "Nur Einbettung",
    "attention": "Nur Attention",
    "vorwaerts": "Nur Vorwärtsnetz",
}
D_STUFEN = (2, 16, 32)                     # 2: nur das Mini-Netz des Handbeispiels
D_STANDARD = 32
N_STUFEN = (5, 10, 20)                     # 5: nur das Handbeispiel (Instanz 0)
N_HAND = 5

# ---------------------------------------------------------------- Instanzen (Quelle: hyperheuristik-demo, hhw_scenario)
FAMILIEN = ("gleich", "cluster", "gitter")  # Index = Schlüssel der Zufalls-Seeds
FAMILIE_HAND = "hand"
SEITE = 1000.0                              # Quadrat 1000 x 1000; das Netz sieht Koordinaten durch 1000, also das Einheitsquadrat
CLUSTER_ZAHL, CLUSTER_SIGMA = 5, 40.0
GITTER_FAKTOR, GITTER_RAUSCHEN = 1.5, 0.1
INSTANZ_SEEDS = 30                          # Zufalls-Seeds 0 bis 29: Anzeige-Instanzen der App
VAL_OFFSET = 1000                           # Validierungsinstanzen haben Zufalls-Seeds ab 1000
TEST_N = {10: 300, 20: 200}                 # Testinstanzen (Zufalls-Seed 0 bis Anzahl - 1)
VAL_N = {10: 100, 20: 100}                  # Validierungsinstanzen
HAND_PUNKTE = ((0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0), (2.0, 1.5))   # Handbeispiel: Rechteck 4 x 3 mit Mitte
HAND_SKALA = 4.0                            # Eingabe des Mini-Netzes = Punkte / 4

# ---------------------------------------------------------------- Zwecke der Zufalls-Seeds (znz_scenario.derive); reservierter Bereich der Demo: 0 bis 49
ZWECK_INIT, ZWECK_TRAIN_X, ZWECK_TRAIN_S, ZWECK_SAMPLE, ZWECK_BOOT, ZWECK_ZUFALL = 2, 3, 4, 5, 6, 8
ZWECK_INSTANZ, ZWECK_START, ZWECK_LAUF = 11, 33, 24     # Werte der Quelle hhw_scenario (von znz_scenario.py gebraucht)

# ---------------------------------------------------------------- Verdikte (gesetzt, nicht abgeleitet)
MARKE_KLAR, MARKE_GLEICH = 0.25, 0.10      # Prozentpunkte
BOOTSTRAP_ZIEHUNGEN = 2000
SEEDS_MIN_UNTER = 4                        # „in mindestens 4 von 5 Seeds darunter“

# ---------------------------------------------------------------- Zählung (Zuschnitt 2, Abschnitt 10; Q5)
OPS_JE_KANDIDAT = 8                        # Annahme: grobe Operationen je Kandidatenbewertung der klassischen Verfahren

# ---------------------------------------------------------------- Eingefrorene Messung
FROZEN_SEEDS = 5                           # Gewichts-Zufalls-Seeds 0 bis 4
FROZEN_SCHRITTE = {10: 4000, 20: 8000}
MODELL_FORMAT = "znz-modell-1"
FROZEN_FORMAT = "znz-frozen-1"

# ---------------------------------------------------------------- Regler
SEED_MAX = 99
DEFAULT_N, DEFAULT_VARIANTE, DEFAULT_D, DEFAULT_QUELLE = 20, "voll", 32, "vorgerechnet"
DEFAULT_SCHRITTE, DEFAULT_INIT_SEED, DEFAULT_INSTANZ = 500, 0, 0
DEFAULT_EINSATZ, DEFAULT_ZIEHUNG = "greedy", 0
QUELLEN = ("vorgerechnet", "trainieren")
QUELLE_ANZEIGE = {"vorgerechnet": "Vorgerechnet", "trainieren": "Hier trainieren"}
EINSAETZE = ("greedy", "gezogen")
EINSATZ_ANZEIGE = {"greedy": "Greedy (wahrscheinlichste Tour)", "gezogen": "Gezogen (eine Zufallstour)"}

# ---------------------------------------------------------------- Farben
COLOR_NETZ = "#2F6B65"
COLOR_NN = "#e45756"
COLOR_OPT = "#4c78a8"
COLOR_2OPT = "#f58518"
COLOR_GRAU = "rgba(150,150,150,0.75)"
COLOR_BAND = "rgba(47,107,101,0.18)"

# ---------------------------------------------------------------- Presets (das erste ist die Voreinstellung beim Öffnen)
_BASIS = {
    "n": DEFAULT_N, "variante": DEFAULT_VARIANTE, "d": DEFAULT_D, "quelle": DEFAULT_QUELLE, "schritte": DEFAULT_SCHRITTE,
    "init_seed": DEFAULT_INIT_SEED, "instanz": DEFAULT_INSTANZ, "einsatz": DEFAULT_EINSATZ, "ziehung": DEFAULT_ZIEHUNG,
}
PRESETS = {
    "Vorgerechnet: 20 Orte": dict(_BASIS),
    "Handbeispiel: fünf Orte": {**_BASIS, "n": 5, "variante": "einbettung", "d": 2},
    "Schnell: 10 Orte": {**_BASIS, "n": 10, "quelle": "trainieren"},
    "Standard: 20 Orte": {**_BASIS, "quelle": "trainieren"},
    "Ausführlich: 20 Orte": {**_BASIS, "quelle": "trainieren", "schritte": 1500},
    "Ohne Schicht: 20 Orte": {**_BASIS, "variante": "einbettung"},
}
PRESET_HELP = {
    "Vorgerechnet: 20 Orte": "20 Orte, eine Schicht, d = 32, vorgerechnetes Modell (Gewichts-Zufalls-Seed 0, 8 000 Schritte = 960 000 Touren). Kein Training beim Öffnen.",
    "Handbeispiel: fünf Orte": "Fünf Orte (Rechteck 4 × 3 mit Mitte) und das Mini-Netz mit d = 2 ohne Schicht (22 Parameter), ungelernt: die Wahrscheinlichkeiten des Handbeispiels. Der REINFORCE-Schritt steht bei Experiment 1. Für das Mini-Netz gibt es keine Messreihe.",
    "Schnell: 10 Orte": "10 Orte, eine Schicht, d = 32, hier trainieren, 500 Schritte (60 000 Touren). Das Training läuft nach dem Klick auf den Trainieren-Knopf.",
    "Standard: 20 Orte": "20 Orte, eine Schicht, d = 32, hier trainieren, 500 Schritte (60 000 Touren). Das Training läuft nach dem Klick auf den Trainieren-Knopf.",
    "Ausführlich: 20 Orte": "Wie Standard, aber 1 500 Schritte (180 000 Touren): das Maximum der App, mit Zeitwächter.",
    "Ohne Schicht: 20 Orte": "20 Orte, nur Einbettung (4 192 Parameter, ohne Attention und ohne Vorwärtsnetz), vorgerechnet: der Zeiger allein.",
}
