"""Erzeugt die eingefrorene Messung `znz_frozen.json` und die Rückfallmodelle `znz_models/*.npz` in Stufen mit Zwischenspeichern.

Aufruf (Wurzelordner der Demo; ein rechnender Prozess, BLAS-Threads 1):
    python tools/znz_make_frozen.py --stage wahrheit      # exakte Längen (Held-Karp) der Test- und Validierungsmengen
    python tools/znz_make_frozen.py --stage training      # alle Trainingsläufe (5 Gewichts-Zufalls-Seeds je Variante); wiederaufnehmbar
    python tools/znz_make_frozen.py --stage gegner        # Zufall, Nächster Nachbar, Nächster Nachbar + 2-opt auf den Testmengen
    python tools/znz_make_frozen.py --stage auswertung    # setzt znz_frozen.json zusammen
    python tools/znz_make_frozen.py --stage alle          # alles der Reihe nach
    python tools/znz_make_frozen.py --check               # rechnet einen Ausschnitt als Band neu (nie bytegleich: Plattformen)
    python tools/znz_make_frozen.py --stage training --only n20_voll_d32_s0   # nur einen Lauf

Zwischenstände liegen in tools/_zwischen/ (nicht im Repo). Ein Lauf = (n, Variante, d, Gewichts-Zufalls-Seed); der Zufalls-Seed koppelt Gewichte und Trainingsinstanzen."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import znz_constants as C  # noqa: E402
import znz_cost as K  # noqa: E402
import znz_exact as E  # noqa: E402
import znz_gegner as G  # noqa: E402
import znz_instances as I  # noqa: E402
import znz_net as N  # noqa: E402
import znz_train as T  # noqa: E402
from znz_rng import SplitMix64  # noqa: E402
from znz_rngvec import UStream  # noqa: E402
from znz_scenario import derive, tour_cost  # noqa: E402

ZW = ROOT / "tools" / "_zwischen"
MODELLE = ROOT / "znz_models"
FROZEN = ROOT / "znz_frozen.json"

# Läufe der Messung: (n, Variante, d). Ablationen nur bei n = 20 (PLAN-01, E3).
LAEUFE = [(10, "voll", 32), (20, "voll", 32), (20, "voll", 16), (20, "einbettung", 32), (20, "attention", 32), (20, "vorwaerts", 32)]
EVAL_ALLE = C.EVAL_ALLE_FROZEN
RUNDUNG = 9


def lauf_name(n: int, variante: str, d: int, seed: int) -> str:
    return f"n{n}_{variante}_d{d}_s{seed}"


def modell_name(n: int, variante: str, d: int, seed: int) -> str:
    """Dateiname des Rückfallmodells: znz_n{n}_{variante}_d{d}_s{seed}.npz"""
    return f"znz_{lauf_name(n, variante, d, seed)}.npz"


def _rund(werte) -> list:
    return [round(float(w), RUNDUNG) for w in werte]


def _lade(pfad: Path, standard):
    return json.loads(pfad.read_text(encoding="utf-8")) if pfad.exists() else standard


def _schreibe(pfad: Path, obj) -> None:
    pfad.parent.mkdir(parents=True, exist_ok=True)
    tmp = pfad.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    tmp.replace(pfad)


# ---------------------------------------------------------------------------------------------------------------- Wahrheit
def exakte_laengen(X: np.ndarray) -> list:
    D = I.distance_matrix_np(X)
    return [E.held_karp(D[i]) for i in range(X.shape[0])]


def stufe_wahrheit() -> None:
    for n in (10, 20):
        pfad = ZW / f"wahrheit_n{n}.json"
        daten = _lade(pfad, {"test": [], "val": []})
        for name, X in (("test", I.test_set(n, C.TEST_N[n])), ("val", I.val_set(n, C.VAL_N[n]))):
            t0 = time.perf_counter()
            while len(daten[name]) < X.shape[0]:
                lo = len(daten[name])
                daten[name] += exakte_laengen(X[lo:lo + 25])
                _schreibe(pfad, daten)
            print(f"wahrheit n={n} {name}: {len(daten[name])} Instanzen ({time.perf_counter() - t0:.0f} s)", flush=True)


def lade_wahrheit(n: int) -> dict:
    daten = _lade(ZW / f"wahrheit_n{n}.json", None)
    if daten is None or len(daten["test"]) != C.TEST_N[n] or len(daten["val"]) != C.VAL_N[n]:
        raise SystemExit(f"Stufe wahrheit für n = {n} fehlt oder ist unvollständig")
    return daten


# ---------------------------------------------------------------------------------------------------------------- Training
def einsatz_netz(P: dict, n: int, variante: str, d: int, seed: int, Xtest: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Greedy-Längen und die Längen je einer gezogenen Tour auf dem Testsatz (Zufalls-Seed der Ziehung gekoppelt an den Gewichts-Zufalls-Seed)."""
    starts = np.zeros((Xtest.shape[0], 1), dtype=np.int64)
    greedy = N.tour_lengths(Xtest, N.greedy_tours(P, Xtest, starts))[:, 0]
    us = UStream(derive(C.ZWECK_SAMPLE, n, d, seed))
    gezogen = N.tour_lengths(Xtest, N.sample_tours(P, Xtest, 1, us))[:, 0]
    return greedy, gezogen


def stufe_training(nur: str | None = None) -> None:
    for n, variante, d in LAEUFE:
        wahrheit = lade_wahrheit(n)
        Xval, Xtest = I.val_set(n, C.VAL_N[n]), I.test_set(n, C.TEST_N[n])
        opt_val = np.array(wahrheit["val"])
        attn, ffn = C.VARIANTE_ATTN_FFN[variante]
        layers = 1 if (attn or ffn) else 0
        for seed in range(C.FROZEN_SEEDS):
            name = lauf_name(n, variante, d, seed)
            if nur and nur != name:
                continue
            pfad = ZW / f"lauf_{name}.json"
            if pfad.exists():
                continue
            t0 = time.perf_counter()
            P, hist, counts = T.train(n, C.FROZEN_SCHRITTE[n], d=d, layers=layers, attn=attn, ffn=ffn, init_seed=seed, data_seed=seed,
                                      val=(Xval, opt_val), eval_every=EVAL_ALLE)
            greedy, gezogen = einsatz_netz(P, n, variante, d, seed, Xtest)
            val_gap = T.gap_greedy(P, Xval, opt_val)
            rec = {
                "n": n, "variante": variante, "d": d, "schritte": C.FROZEN_SCHRITTE[n], "batch": C.BATCH, "init_seed": seed,
                "greedy_laengen": _rund(greedy), "gezogen_laengen": _rund(gezogen),
                "val_kurve": [[h["step"], round(h["val_gap"], 4)] for h in hist], "val_gap_greedy": round(val_gap, 4),
                "touren": counts["touren"], "entscheidungen": counts["entscheidungen"], "n_params": N.n_params(P),
                "ops_tour": K.ops_netz_tour(n, d, attn, ffn, layers), "sekunden": round(time.perf_counter() - t0, 1),
            }
            if seed == 0:
                MODELLE.mkdir(exist_ok=True)
                meta = {"n_train": n, "steps": counts["schritte"], "batch": C.BATCH, "lr": C.LERNRATE, "baseline": "mean", "init_seed": seed, "data_seed": seed,
                        "val_gap_greedy": round(val_gap, 4), "val_instances": C.VAL_N[n], "variante": variante, "erzeugt_von": "tools/znz_make_frozen.py"}
                N.save_model(MODELLE / modell_name(n, variante, d, seed), P, meta)
            _schreibe(pfad, rec)
            print(f"lauf {name}: Lücke Greedy-Validierung {val_gap:.2f} % ({rec['sekunden']:.0f} s)", flush=True)


# ---------------------------------------------------------------------------------------------------------------- Gegner
def gegner_auf(X: np.ndarray, n: int) -> dict:
    nn_l, nn_k, zw_l, zw_z, zu_l = [], [], [], [], []
    for i in range(X.shape[0]):
        D = I.distance_lists(X[i])
        tour, k = G.nn_tour_k(D, 0)
        nn_l.append(tour_cost(D, tour))
        nn_k.append(k)
        _, laenge, z = G.two_opt_k(D, tour)
        zw_l.append(laenge)
        zw_z.append(z)
        zu_l.append(tour_cost(D, G.zufallstour(SplitMix64(derive(C.ZWECK_ZUFALL, n, i)), n)))
    k_nn = K.k_konstruktion(n)
    z_mittel = float(np.mean(zw_z))
    return {
        "nn": {"laengen": _rund(nn_l), "k": k_nn, "o": K.ops_kandidaten(k_nn)},
        "nn_2opt": {"laengen": _rund(zw_l), "zugauswertungen_mittel": z_mittel, "zugauswertungen_min": int(min(zw_z)), "zugauswertungen_max": int(max(zw_z)),
                    "k_mittel": k_nn + z_mittel, "o_mittel": K.ops_kandidaten(k_nn + z_mittel)},
        "zufall": {"laengen": _rund(zu_l)},
    }


def stufe_gegner() -> None:
    for n in (10, 20):
        g = gegner_auf(I.test_set(n, C.TEST_N[n]), n)
        v = gegner_auf(I.val_set(n, C.VAL_N[n]), n)
        g["val"] = {"nn": v["nn"]["laengen"], "nn_2opt": v["nn_2opt"]["laengen"]}      # Linien in der Lernkurve (Validierungsinstanzen)
        _schreibe(ZW / f"gegner_n{n}.json", g)
        print(f"gegner n={n}: fertig", flush=True)


# ---------------------------------------------------------------------------------------------------------------- Auswertung
AUSBLICK_N50 = {
    "quelle": "Vormessung (frühere Messreihe mit numpy-Zufallsstrom), nicht mit den App-Strömen neu gemessen",
    "n": 50, "instanzen": 200, "seeds": 5, "schritte": 4000, "touren": 480000,
    "greedy_direkt": 19.72, "greedy_direkt_sd": 1.01, "seeds_unter_nn_direkt": 5,
    "greedy_null_schuss": 20.82, "greedy_null_schuss_sd": 1.10, "seeds_unter_nn_null_schuss": 3,
    "nn": 22.28, "nn_2opt": 5.58, "nn_2opt_oropt": 2.19,
    "lauf_12000_schritte": 17.72, "lauf_4000_schritte_gleicher_seed": 20.84,
    "referenz_bewiesen": 182, "referenz_instanzen": 200,
}


def stufe_auswertung() -> None:
    instanzen, gegner, netze = {}, {}, []
    for n in (10, 20):
        w = lade_wahrheit(n)
        instanzen[str(n)] = {"test_n": C.TEST_N[n], "val_n": C.VAL_N[n], "wahrheit_test": _rund(w["test"]), "wahrheit_val": _rund(w["val"])}
        gegner[str(n)] = _lade(ZW / f"gegner_n{n}.json", None)
        if gegner[str(n)] is None:
            raise SystemExit(f"Stufe gegner für n = {n} fehlt")
    for n, variante, d in LAEUFE:
        for seed in range(C.FROZEN_SEEDS):
            rec = _lade(ZW / f"lauf_{lauf_name(n, variante, d, seed)}.json", None)
            if rec is None:
                raise SystemExit(f"Lauf {lauf_name(n, variante, d, seed)} fehlt")
            rec.pop("sekunden", None)
            netze.append(rec)
    obj = {
        "format": C.FROZEN_FORMAT,
        "erzeugt": {"von": "tools/znz_make_frozen.py", "zufall": "SplitMix64 (znz_rng, znz_rngvec)", "instanzen": "znz_scenario.make_instance(gleich, n, Zufalls-Seed), Koordinaten durch 1000",
                    "test_seeds": "0 bis Anzahl - 1", "val_seeds": f"ab {C.VAL_OFFSET}", "batch": C.BATCH, "lernrate": C.LERNRATE, "gewichts_seeds": C.FROZEN_SEEDS,
                    "schritte": {str(k): v for k, v in C.FROZEN_SCHRITTE.items()}, "messpunkt_alle": EVAL_ALLE},
        "instanzen": instanzen, "gegner": gegner, "netze": netze, "ausblick_n50": AUSBLICK_N50,
    }
    FROZEN.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"znz_frozen.json: {FROZEN.stat().st_size / 1e6:.2f} MB, {len(netze)} Läufe", flush=True)


# ---------------------------------------------------------------------------------------------------------------- Prüfung als Band
def pruefe() -> int:
    """Rechnet Ausschnitte neu und vergleicht als Band: (a) Greedy-Lücke eines Rückfallmodells auf 50 Validierungsinstanzen gegen die gespeicherte Lücke,
    (b) NN und NN + 2-opt auf 100 Testinstanzen exakt gegen die JSON-Datei. Gibt die Zahl der Abweichungen zurück."""
    obj = json.loads(FROZEN.read_text(encoding="utf-8"))
    fehler = 0
    X = I.test_set(20, 100)
    soll = obj["gegner"]["20"]
    g = gegner_auf(X, 20)
    if g["nn"]["laengen"] != soll["nn"]["laengen"][:100] or g["nn_2opt"]["laengen"][:100] != soll["nn_2opt"]["laengen"][:100]:
        print("ABWEICHUNG: Gegner n = 20")
        fehler += 1
    P, meta = N.load_model(MODELLE / modell_name(20, "voll", 32, 0))
    Xv = I.val_set(20, 50)
    opt = np.array(obj["instanzen"]["20"]["wahrheit_val"][:50])
    gap = T.gap_greedy(P, Xv, opt)
    print(f"Rückfallmodell n=20 voll d=32: Lücke {gap:.2f} % auf 50 Validierungsinstanzen, gespeichert (100 Instanzen) {meta['val_gap_greedy']:.2f} %")
    if abs(gap - meta["val_gap_greedy"]) > 1.5:
        fehler += 1
    return fehler


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("wahrheit", "training", "gegner", "auswertung", "alle"))
    ap.add_argument("--only", help="nur dieser Lauf (z. B. n20_voll_d32_s0)")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        return 1 if pruefe() else 0
    if a.stage in ("wahrheit", "alle"):
        stufe_wahrheit()
    if a.stage in ("training", "alle"):
        stufe_training(a.only)
    if a.stage in ("gegner", "alle"):
        stufe_gegner()
    if a.stage in ("auswertung", "alle"):
        stufe_auswertung()
    return 0


if __name__ == "__main__":
    sys.exit(main())
