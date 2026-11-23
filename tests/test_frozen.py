"""Eingefrorene Messung (znz_frozen.json) und Rückfallmodelle: Schema, Konsistenz mit der exakten Länge, Neu-Rechnen eines Ausschnitts als Band (nie bytegleich: Plattformen).

Neu gerechnet werden: (a) die Greedy-Lücke eines Rückfallmodells auf 50 Validierungsinstanzen gegen die gespeicherte Lücke (Band 1,5 Prozentpunkte), (b) ein Training mit
n = 10, d = 32, 250 Schritte gegen die gespeicherte Lernkurve bei Schritt 250 (Band 1,5 Prozentpunkte), (c) NN und NN + 2-opt auf 100 Testinstanzen exakt (reines Python ohne BLAS),
(d) Held-Karp einiger Instanzen gegen die gespeicherten exakten Längen. Die Zählungen (Seeds unter dem Gegner, Zahl der Zeilen) kommen nur aus den gespeicherten Werten."""

import json
import math

import numpy as np
import pytest

import znz_constants as C
import znz_cost as K
import znz_evaluation as V
import znz_exact as E
import znz_gegner as G
import znz_instances as I
import znz_modelle as M
import znz_net as N
import znz_train as T
from znz_rng import SplitMix64
from znz_scenario import derive, tour_cost

FROZEN = json.loads(V.FROZEN_PFAD.read_text(encoding="utf-8"))
LAEUFE = [(10, "voll", 32), (20, "voll", 32), (20, "voll", 16), (20, "einbettung", 32), (20, "attention", 32), (20, "vorwaerts", 32)]


def test_schema_und_zahlen_der_instanzen():
    assert FROZEN["format"] == "znz-frozen-1"
    assert set(FROZEN) == {"format", "erzeugt", "instanzen", "gegner", "netze", "ausblick_n50"}
    for n, (test_n, val_n) in {10: (300, 100), 20: (200, 100)}.items():
        inst = FROZEN["instanzen"][str(n)]
        assert (inst["test_n"], inst["val_n"]) == (test_n, val_n)
        assert len(inst["wahrheit_test"]) == test_n and len(inst["wahrheit_val"]) == val_n
        g = FROZEN["gegner"][str(n)]
        assert {len(g[k]["laengen"]) for k in ("nn", "nn_2opt", "zufall")} == {test_n} and len(g["val"]["nn"]) == len(g["val"]["nn_2opt"]) == val_n


def test_laengen_endlich_und_nicht_unter_der_exakten_laenge():
    for n in (10, 20):
        opt = V.opt_test(FROZEN, n)
        assert np.all(np.isfinite(opt)) and np.all(opt > 0)
        g = FROZEN["gegner"][str(n)]
        for k in ("nn", "nn_2opt", "zufall"):
            assert np.all(np.array(g[k]["laengen"]) >= opt - 1e-8), (n, k)
        assert np.all(np.array(g["nn_2opt"]["laengen"]) <= np.array(g["nn"]["laengen"]) + 1e-8)          # 2-opt verkürzt nie
        optv = V.opt_val(FROZEN, n)
        assert np.all(np.array(g["val"]["nn"]) >= optv - 1e-8) and np.all(np.array(g["val"]["nn_2opt"]) >= optv - 1e-8)
    for r in FROZEN["netze"]:
        opt = V.opt_test(FROZEN, r["n"])
        assert len(r["greedy_laengen"]) == len(r["gezogen_laengen"]) == len(opt)
        assert np.all(np.array(r["greedy_laengen"]) >= opt - 1e-8) and np.all(np.array(r["gezogen_laengen"]) >= opt - 1e-8)


def test_laeufe_je_variante_fuenf_seeds_und_zaehlungen():
    for n, variante, d in LAEUFE:
        laeufe = V.netz_laeufe(FROZEN, n, variante, d)
        assert [r["init_seed"] for r in laeufe] == [0, 1, 2, 3, 4], (n, variante, d)
        for r in laeufe:
            attn, ffn = C.VARIANTE_ATTN_FFN[variante]
            layers = 1 if (attn or ffn) else 0
            assert r["schritte"] == C.FROZEN_SCHRITTE[n] and r["batch"] == 120 and r["touren"] == r["schritte"] * 120 and r["entscheidungen"] == r["touren"] * (n - 1)
            assert r["n_params"] == N.param_count(d, layers, attn, ffn) and r["ops_tour"] == K.ops_netz_tour(n, d, attn, ffn, layers)
            kurve = r["val_kurve"]
            assert [p[0] for p in kurve] == list(range(0, r["schritte"] + 1, C.EVAL_ALLE_FROZEN)) and all(math.isfinite(p[1]) for p in kurve)
            assert abs(r["val_gap_greedy"] - kurve[-1][1]) < 1e-6                                          # Endpunkt der Kurve = gespeicherte Validierungslücke


def test_gegner_zaehlung_k_und_o_der_messung():
    for n in (10, 20):
        g = FROZEN["gegner"][str(n)]
        assert g["nn"]["k"] == K.k_konstruktion(n) and g["nn"]["o"] == 8 * K.k_konstruktion(n)
        z = g["nn_2opt"]
        assert z["zugauswertungen_min"] >= K.k_pruefrunde_2opt(n) and z["zugauswertungen_min"] <= z["zugauswertungen_mittel"] <= z["zugauswertungen_max"]
        assert abs(z["k_mittel"] - (K.k_konstruktion(n) + z["zugauswertungen_mittel"])) < 1e-9 and abs(z["o_mittel"] - 8 * z["k_mittel"]) < 1e-6


def test_ausblick_n50_steht_wie_in_der_vormessung():
    a = FROZEN["ausblick_n50"]
    assert (a["n"], a["seeds"], a["schritte"], a["touren"]) == (50, 5, 4000, 480000)
    assert (a["greedy_direkt"], a["nn"], a["nn_2opt"], a["nn_2opt_oropt"], a["greedy_null_schuss"]) == (19.72, 22.28, 5.58, 2.19, 20.82)
    assert (a["seeds_unter_nn_direkt"], a["seeds_unter_nn_null_schuss"], a["referenz_bewiesen"], a["referenz_instanzen"]) == (5, 3, 182, 200)
    assert "nicht mit den App-Strömen neu gemessen" in a["quelle"]


# ------------------------------------------------------------------------------------------------------------- Neu rechnen
def test_wahrheit_einiger_instanzen_neu_gerechnet():
    for n in (10, 20):
        X = I.test_set(n, 2)
        D = I.distance_matrix_np(X)
        for i in range(2):
            assert abs(E.held_karp(D[i]) - V.opt_test(FROZEN, n)[i]) < 1e-8


@pytest.mark.parametrize("n", [10, 20])
def test_gegner_auf_100_testinstanzen_exakt_neu_gerechnet(n):
    X = I.test_set(n, 100)
    soll = FROZEN["gegner"][str(n)]
    for i in range(100):
        D = I.distance_lists(X[i])
        t, _ = G.nn_tour_k(D, 0)
        _, l2, z = G.two_opt_k(D, t)
        assert round(tour_cost(D, t), 9) == soll["nn"]["laengen"][i] and round(l2, 9) == soll["nn_2opt"]["laengen"][i], (n, i)
        zufall = tour_cost(D, G.zufallstour(SplitMix64(derive(C.ZWECK_ZUFALL, n, i)), n))
        assert round(zufall, 9) == soll["zufall"]["laengen"][i]


@pytest.mark.parametrize("n,variante,d", LAEUFE)
def test_rueckfallmodell_gegen_gespeicherte_luecke_im_band(n, variante, d):
    P, meta = M.lade_vorgerechnet(n, variante, d)
    assert meta["format"] == "znz-modell-1" and meta["n_params"] == N.n_params(P) and meta["init_seed"] == 0 and meta["steps"] == C.FROZEN_SCHRITTE[n]
    assert meta["val_instances"] == 100 and meta["baseline"] == "mean" and meta["batch"] == 120 and meta["lr"] == 0.001
    info = N.describe(P)
    attn, ffn = C.VARIANTE_ATTN_FFN[variante]
    assert (info["d"], info["attn"], info["ffn"]) == (d, attn, ffn)
    Xv = I.val_set(n, 50)
    gap = T.gap_greedy(P, Xv, V.opt_val(FROZEN, n)[:50])
    assert abs(gap - meta["val_gap_greedy"]) < 1.5                                                       # 50 statt 100 Instanzen: Band
    lauf0 = V.netz_laeufe(FROZEN, n, variante, d)[0]
    assert abs(meta["val_gap_greedy"] - lauf0["val_gap_greedy"]) < 1e-9                                  # Modell und Messung gehören zum selben Lauf
    # das Modell gibt auf dem Testsatz die gespeicherten Längen des Laufs (Band: BLAS im letzten Bit)
    Xt = I.test_set(n, 30)
    starts = np.zeros((30, 1), dtype=np.int64)
    L = N.tour_lengths(Xt, N.greedy_tours(P, Xt, starts))[:, 0]
    assert np.allclose(L, lauf0["greedy_laengen"][:30], atol=1e-6)


def test_training_n10_250_schritte_gegen_die_gespeicherte_kurve_im_band():
    X, opt = I.val_set(10, 100), V.opt_val(FROZEN, 10)
    _, hist, counts = T.train(10, 250, d=32, init_seed=0, data_seed=0, val=(X, opt), eval_every=250)
    gespeichert = dict(map(tuple, V.netz_laeufe(FROZEN, 10, "voll", 32)[0]["val_kurve"]))
    assert counts["touren"] == 30000
    assert abs(hist[-1]["val_gap"] - gespeichert[250]) < 1.5
    assert abs(hist[0]["val_gap"] - gespeichert[0]) < 1e-3                                               # Schritt 0 hängt nur an den Anfangsgewichten
