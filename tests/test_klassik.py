"""Held-Karp, Nächster Nachbar, 2-opt, Zählung (K und O) und Statistik: je Einheit an der Mini-Instanz von Hand und gegen unabhängige Rechenwege."""

import itertools
import math

import numpy as np
import pytest
from conftest import brute_force, zufallsinstanz

import znz_cost as K
import znz_exact as E
import znz_gegner as G
import znz_instances as I
import znz_scenario as S
import znz_stats as ST


def _D(x):
    return I.distance_matrix_np(x)


# ------------------------------------------------------------------------------------------------------------- Held-Karp
def test_held_karp_handbeispiel(hand_D):
    D = np.array(hand_D)
    assert abs(E.held_karp(D) - 15.0) < 1e-12
    laenge, tour = E.held_karp_tour(D)
    assert abs(laenge - 15.0) < 1e-12 and tour in ([0, 4, 1, 2, 3], [0, 3, 2, 1, 4], [0, 1, 2, 4, 3], [0, 3, 4, 2, 1])   # genau zwei Touren sind optimal (in zwei Richtungen): die Mitte zwischen den Ecken einer langen Seite
    laengen = sorted(round(brute_tour(hand_D, (0,) + p), 9) for p in itertools.permutations(range(1, 5)) if p[0] < p[-1])
    assert laengen == [15, 15, 16, 16, 16, 16, 18, 18, 18, 18, 19, 19]                      # alle (n-1)!/2 = 12 Touren


def brute_tour(D, t):
    return sum(D[t[i]][t[(i + 1) % len(t)]] for i in range(len(t)))


def test_zustaende_und_uebergaenge_des_handbeispiels_und_von_n_20():
    assert E.dp_zustaende(5) == 32 and E.dp_uebergaenge(5) == 52
    # Zählen der Übergänge von Hand für n = 7: Summe über Teilmengengröße p von C(6, p) p (6 - p) plus 6 Abschlüsse
    m = 6
    zaehlung = sum(math.comb(m, p) * p * (m - p) for p in range(1, m)) + m
    assert E.dp_uebergaenge(7) == zaehlung
    assert E.dp_zustaende(20) == 19 * 2 ** 18 and E.dp_uebergaenge(20) == 19 * 18 * 2 ** 17 + 19


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 7])
def test_held_karp_gegen_aufzaehlung(n):
    for seed in range(12):
        x = zufallsinstanz(n, 50 * n + seed)
        D = _D(x)
        assert abs(E.held_karp(D) - brute_force(D.tolist())) < 1e-12
        laenge, tour = E.held_karp_tour(D)
        assert sorted(tour) == list(range(n)) and tour[0] == 0
        assert abs(brute_tour(D.tolist(), tour) - laenge) < 1e-12


# ------------------------------------------------------------------------------------------------------------- Nächster Nachbar und 2-opt
def test_nn_und_zaehlung_am_handbeispiel(hand_D):
    tour, k = G.nn_tour_k(hand_D, 0)
    assert tour == [0, 4, 1, 2, 3] and k == 10 == 4 + 3 + 2 + 1 == K.k_konstruktion(5)
    assert abs(S.tour_cost(hand_D, tour) - 15.0) < 1e-12
    t2, laenge, kz = G.two_opt_k(hand_D, tour)
    assert t2 == tour and kz == 5 == K.k_pruefrunde_2opt(5)            # keine Verbesserung: genau eine Prüfrunde, K = 10 + 5
    assert K.k_konstruktion(5) + kz == 15


def test_nn_gleichstand_kleinerer_index():
    D = [[0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]]
    assert G.nn_tour_k(D, 0)[0] == [0, 1, 2, 3]
    assert G.nn_tour_k(D, 2)[0] == [2, 0, 1, 3]


def test_prueffrunde_2opt_zaehlt_die_paare_ohne_benachbarte_kanten():
    for n in (4, 5, 8, 10, 20):
        paare = sum(1 for i in range(n - 1) for j in range(i + 2, n) if not (i == 0 and j == n - 1))
        assert paare == K.k_pruefrunde_2opt(n) == n * (n - 3) // 2


def test_two_opt_findet_die_kreuzung_und_aendert_die_eingabe_nicht():
    pts = [(0, 0), (1, 1), (1, 0), (0, 1)]                              # Tour 0,1,2,3 kreuzt sich
    D = S.distance_matrix(pts)
    tour = [0, 1, 2, 3]
    t2, laenge, k = G.two_opt_k(D, tour)
    assert tour == [0, 1, 2, 3] and abs(laenge - 4.0) < 1e-12 and k > 0
    assert abs(S.tour_cost(D, t2) - 4.0) < 1e-12


def test_zufallstour_ist_eine_permutation_mit_start_null():
    from znz_rng import SplitMix64

    for seed in range(20):
        t = G.zufallstour(SplitMix64(seed), 9)
        assert t[0] == 0 and sorted(t) == list(range(9))
    assert len({tuple(G.zufallstour(SplitMix64(s), 9)) for s in range(20)}) > 15


# ------------------------------------------------------------------------------------------------------------- Zählung
def test_kandidatenbewertungen():
    assert [K.k_konstruktion(n) for n in (5, 10, 20, 50)] == [10, 45, 190, 1225]
    assert [K.k_pruefrunde_2opt(n) for n in (5, 10, 20)] == [5, 35, 170]
    assert K.m_verschiedene_zuege(20) == 1850 and K.m_verschiedene_zuege(50) == 12875          # Q2: duplikatfreie Zählung


def test_grobe_operationen_einzeln_gezaehlt_gegen_die_formel():
    for n in (10, 20, 50):
        d = 32
        assert K.ops_kodierer(n, d) == 2 * n * d + 8 * n * d ** 2 + 2 * n ** 2 * d + n * d ** 2
        assert K.ops_kodierer(n, d, attn=False) == 2 * n * d + 4 * n * d ** 2 + n * d ** 2
        assert K.ops_kodierer(n, d, ffn=False) == 2 * n * d + 4 * n * d ** 2 + 2 * n ** 2 * d + n * d ** 2
        assert K.ops_kodierer(n, d, attn=False, ffn=False) == 2 * n * d + n * d ** 2
        assert K.ops_dekodierer_tour(n, d) == 2 * d ** 2 + (n - 1) * (d ** 2 + n * d + 4 * n)
    assert K.ops_kodierer(20, 32) == 211200
    assert K.ops_dekodierer_tour(20, 32) == 35184 == 34160 + 32 * 32                           # nicht 34 160: das zweite Kontextprodukt zählt
    assert K.ops_netz_tour(20, 32) == 246384 and K.ops_netz_tour(10, 32) == 113704
    assert K.ops_netz_tour(10, 16) == 31176 and K.ops_netz_tour(20, 16) == 72496


def test_kosten_der_klassischen_verfahren_und_faktor():
    assert K.ops_kandidaten(190) == 1520 and K.ops_kandidaten(45) == 360
    assert abs(K.ops_netz_tour(20, 32) / K.ops_kandidaten(190) - 162.0) < 0.5                   # 161,7
    assert K.k_konstruktion(20) + 501 == 691


def test_trainingsaufwand():
    assert K.training_touren(8000) == 960000 and K.training_touren(4000) == 480000 and K.training_touren(500) == 60000
    assert K.training_entscheidungen(8000, 20) == 18240000 and K.training_entscheidungen(4000, 10) == 4320000


# ------------------------------------------------------------------------------------------------------------- Statistik
def test_luecke_und_gepaarte_differenz():
    assert abs(ST.gap(110.0, 100.0) - 10.0) < 1e-12
    assert np.allclose(ST.gap([2.0, 3.0], 2.0), [0.0, 50.0])
    assert np.allclose(ST.paired_diff([3, 4], [1, 1]), [2, 3])
    with pytest.raises(ValueError):
        ST.paired_diff([1, 2], [1])


def test_bootstrap_intervall_ist_deterministisch_und_enthaelt_das_mittel():
    w = np.random.default_rng(0).normal(1.0, 1.0, 100)
    lo, hi = ST.bootstrap_ci(w)
    assert (lo, hi) == ST.bootstrap_ci(w) and lo < w.mean() < hi
    assert hi - lo < 4 * 1.96 / 10
    assert ST.bootstrap_ci([1.0]) is None and ST.bootstrap_ci([]) is None


def test_klassen_und_schwellen():
    assert ST.klasse(-0.30, -0.4, -0.2) == "klar"
    assert ST.klasse(-0.25, -0.4, -0.1) == "klar"                                 # Schwelle 0,25 gilt mit
    assert ST.klasse(-0.20, -0.3, -0.1) == "klein"
    assert ST.klasse(-0.09, -0.3, -0.01) == "gleich"                              # unter 0,10
    assert ST.klasse(-0.50, -1.0, 0.2) == "gleich"                                # Intervall mit 0
    assert ST.klasse(0.30, 0.1, 0.5) == "klar"


def test_vergleich_und_zaehlung_unter_dem_gegner():
    rng = np.random.default_rng(1)
    gegner = rng.normal(10.0, 2.0, 200)
    besser = gegner - 1.0 + rng.normal(0, 0.3, 200)
    gleich = gegner + rng.normal(0, 0.3, 200)
    assert ST.unter_gegner(besser, gegner) and not ST.unter_gegner(gleich, gegner) and not ST.unter_gegner(gegner + 1.0, gegner)
    r = ST.compare(besser, gegner)
    assert r["klasse"] == "klar" and r["v"] < 0 and r["m"] == 200 and r["hi"] < 0
    assert ST.compare([1.0], [2.0])["klasse"] is None                              # eine Instanz: kein Intervall
    assert ST.compare([], [])["m"] == 0
    assert ST.zaehle_unter([True, False, True]) == (2, 3) and ST.zaehle_unter([]) == (0, 0)
