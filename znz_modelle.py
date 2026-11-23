"""Vorgerechnete Modelle (Rückfall) und das Modell des Handbeispiels: Dateinamen, Laden, Verfügbarkeit.

Dateiname: znz_models/znz_n{n}_{variante}_d{d}_s{zufalls-seed}.npz (Format znz-modell-1, siehe znz_net.save_model). Vorgerechnet sind (n, Variante, d) =
(10, voll, 32), (20, voll, 32), (20, voll, 16), (20, einbettung, 32), (20, attention, 32), (20, vorwaerts, 32), je mit Gewichts-Zufalls-Seed 0; dazu das Mini-Netz des
Handbeispiels (n = 5, einbettung, d = 2) mit den festen Gewichten von Hand (kein Training, keine Messreihe)."""

from pathlib import Path

import znz_constants as C
import znz_net as N

MODELL_ORDNER = Path(__file__).resolve().parent / "znz_models"
VORGERECHNET = ((10, "voll", 32), (20, "voll", 32), (20, "voll", 16), (20, "einbettung", 32), (20, "attention", 32), (20, "vorwaerts", 32))
HAND_KOMBINATION = (C.N_HAND, "einbettung", 2)


def modell_pfad(n: int, variante: str, d: int, seed: int = 0) -> Path:
    return MODELL_ORDNER / f"znz_n{n}_{variante}_d{d}_s{seed}.npz"


def ist_hand(n: int, variante: str, d: int) -> bool:
    """Ist die Kombination das Mini-Netz des Handbeispiels?"""
    return (n, variante, d) == HAND_KOMBINATION


def vorgerechnet_vorhanden(n: int, variante: str, d: int) -> bool:
    return ist_hand(n, variante, d) or (n, variante, d) in VORGERECHNET


def lade_vorgerechnet(n: int, variante: str, d: int):
    """(P, meta) des vorgerechneten Modells oder None, wenn es für die Kombination keines gibt (oder die Datei fehlt). Fehlerhafte Dateien lösen ValueError aus."""
    if ist_hand(n, variante, d):
        P = N.hand_params()
        return P, {"format": C.MODELL_FORMAT, "quelle": "Handbeispiel, feste Gewichte von Hand", "steps": 0, "n_train": 0, "n_params": N.n_params(P), "d": d}
    if (n, variante, d) not in VORGERECHNET:
        return None
    pfad = modell_pfad(n, variante, d)
    if not pfad.exists():
        return None
    return N.load_model(pfad)


def aufbau(variante: str) -> dict:
    """(attn, ffn, layers) einer Variante."""
    attn, ffn = C.VARIANTE_ATTN_FFN[variante]
    return {"attn": attn, "ffn": ffn, "layers": 1 if (attn or ffn) else 0}
