"""Orakel-Test zeigernetz-demo / zeigernetz: unabhängige Rechenwege für die Kernroutinen (ORACLE-PLAYBOOK §2, Netze und Metaheuristiken), alle unter 10 Sekunden.

Orakel in dieser Datei (die übrigen stehen bei den Einheiten: Politikgradient gegen die exakte Erwartung in test_train.py, Maske und Summe über alle Touren in test_net.py,
Strom gegen den skalaren SplitMix64 in test_rng.py, Held-Karp gegen Aufzählung in test_klassik.py):
* O1 Gradient des Mini-Netzes: ein Vorwärtspass in reinem Python (Listen, math), zentrale endliche Differenzen gegen den Rückwärtspass von Hand in numpy.
* O4 Held-Karp gegen CP-SAT (ortools, nur wenn installiert) für Instanzen mit n = 12 bis 14.
* O6 Nächster Nachbar gegen eine Aufzählung der Wahl je Schritt; Delta eines 2-opt-Zugs gleich Neubewertung; jede Tour nach dem Lauf ist ein 2-opt-Optimum (Gegenprobe über alle Paare).
* O7 Zählung der Kandidatenbewertungen durch Zählen der Schleifen."""

import math

import numpy as np
import pytest
from conftest import zufallsinstanz

import znz_cost as K
import znz_exact as E
import znz_gegner as G
import znz_instances as I
import znz_net as N
import znz_scenario as S
from znz_rng import SplitMix64
from znz_rngvec import UStream


# ------------------------------------------------------------------------------------------------------------- O1: reines Python
def py_logp(Pl, x, tour):
    """log p der Tour für das Mini-Netz (d = 2, keine Schicht) in reinem Python: Listen und math, kein numpy."""
    n, d = len(x), 2
    h = [[x[j][0] * Pl["W0"][0][k] + x[j][1] * Pl["W0"][1][k] + Pl["b0"][k] for k in range(d)] for j in range(n)]
    g = [sum(h[j][k] for j in range(n)) / n for k in range(d)]
    Wg, Wf, Wl = Pl["Wc"][0:2], Pl["Wc"][2:4], Pl["Wc"][4:6]
    def mal(v, W):
        return [sum(v[i] * W[i][k] for i in range(d)) for k in range(d)]

    cg = [a + b for a, b in zip(mal(g, Wg), mal(h[tour[0]], Wf))]
    kp = [mal(h[j], Pl["Wkd"]) for j in range(n)]
    logp, visited, cur = 0.0, {tour[0]}, tour[0]
    for a in tour[1:]:
        c = [p + q for p, q in zip(cg, mal(h[cur], Wl))]
        u = {j: 10.0 * math.tanh(sum(c[k] * kp[j][k] for k in range(d)) / math.sqrt(d)) for j in range(n) if j not in visited}
        logp += u[a] - math.log(sum(math.exp(v) for v in u.values()))
        visited.add(a)
        cur = a
    return logp


def test_o1_gradient_des_mini_netzes_gegen_reines_python(hand_P, hand_x):
    touren = [[0, 4, 1, 2, 3], [0, 1, 3, 2, 4]]
    w = [-0.75, 0.75]
    xl = hand_x.tolist()
    Pl = {k: v.tolist() for k, v in hand_P.items()}

    def F(Pq):
        return sum(wi * py_logp(Pq, xl, t) for wi, t in zip(w, touren))

    # Vorwärts: dieselbe Zahl wie der numpy-Pass
    H, _ = N.encode(hand_P, np.stack([hand_x, hand_x]), keep=False)
    out = N.decode(hand_P, H, np.zeros((2, 1), dtype=np.int64), mode="forced", forced=np.array([[touren[0]], [touren[1]]]), keep=False)
    assert abs(float(out["logp"][0, 0]) - py_logp(Pl, xl, touren[0])) < 1e-12
    _, G_np = N.loss_and_grad(hand_P, np.stack([hand_x, hand_x]), np.zeros((2, 1), dtype=np.int64), np.array([[w[0]], [w[1]]]), np.array([[touren[0]], [touren[1]]]))
    eps, schlimmste, zahl = 1e-6, 0.0, 0
    for name, wert in Pl.items():
        zwei_d = isinstance(wert[0], list)
        for i in range(len(wert)):
            for j in (range(len(wert[0])) if zwei_d else [None]):
                zeile = wert[i] if zwei_d else wert
                spalte = j if zwei_d else i
                ref = zeile[spalte]
                zeile[spalte] = ref + eps
                Fp = F(Pl)
                zeile[spalte] = ref - eps
                Fm = F(Pl)
                zeile[spalte] = ref
                num = (Fp - Fm) / (2 * eps)
                ana = G_np[name][i, j] if zwei_d else G_np[name][i]
                schlimmste = max(schlimmste, abs(ana - num) / max(1.0, abs(ana), abs(num)))
                zahl += 1
    assert zahl == 22 and schlimmste < 1e-7


# ------------------------------------------------------------------------------------------------------------- O4: CP-SAT
@pytest.mark.parametrize("n,seed", [(12, 1), (13, 2), (14, 3)])
def test_o4_held_karp_gegen_cpsat(n, seed):
    cp = pytest.importorskip("ortools.sat.python.cp_model")
    x = zufallsinstanz(n, seed)
    D = np.rint(I.distance_matrix_np(x) * 10 ** 6).astype(int)               # ganzzahlig skaliert
    m = cp.CpModel()
    arcs = []
    lit = {}
    for i in range(n):
        for j in range(n):
            if i != j:
                lit[i, j] = m.NewBoolVar(f"a{i}_{j}")
                arcs.append((i, j, lit[i, j]))
    m.AddCircuit(arcs)
    m.Minimize(sum(int(D[i, j]) * lit[i, j] for i, j in lit))
    solver = cp.CpSolver()
    solver.parameters.max_time_in_seconds = 20
    solver.parameters.num_workers = 1
    status = solver.Solve(m)
    assert status == cp.OPTIMAL
    assert abs(solver.ObjectiveValue() / 10 ** 6 - E.held_karp(I.distance_matrix_np(x))) < n * 1e-6


# ------------------------------------------------------------------------------------------------------------- O6: Nächster Nachbar und 2-opt
def _kosten(D, t):
    return sum(D[t[i]][t[(i + 1) % len(t)]] for i in range(len(t)))


def test_o6_naechster_nachbar_gegen_aufzaehlung_der_wahl_je_schritt():
    for seed in range(40):
        n = 4 + seed % 9
        D = S.distance_matrix([tuple(p) for p in zufallsinstanz(n, seed).tolist()])
        tour, _ = G.nn_tour_k(D, 0)
        gesehen = {0}
        for t in range(1, n):
            frei = [j for j in range(n) if j not in gesehen]
            kleinster = min(D[tour[t - 1]][j] for j in frei)
            erste = min(j for j in frei if D[tour[t - 1]][j] == kleinster)       # Gleichstand: kleinerer Index
            assert tour[t] == erste
            gesehen.add(tour[t])


def test_o6_zwei_opt_delta_gleich_neubewertung_und_ergebnis_ist_ein_optimum():
    for seed in range(40):
        n = 5 + seed % 8
        D = S.distance_matrix([tuple(p) for p in zufallsinstanz(n, 100 + seed).tolist()])
        start = list(range(n))
        np.random.default_rng(seed).shuffle(start)
        start = [int(v) for v in start]
        tour, laenge, k = G.two_opt_k(D, start)
        assert sorted(tour) == list(range(n))
        assert abs(laenge - _kosten(D, tour)) < 1e-12 and laenge <= _kosten(D, start) + 1e-12
        # Gegenprobe: jedes Paar von Kanten, Delta durch volles Neubewerten der Tour nach dem Umdrehen, ist nicht negativ
        for i in range(n - 1):
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                neu = tour[:i + 1] + tour[i + 1:j + 1][::-1] + tour[j + 1:]
                assert _kosten(D, neu) >= laenge - 1e-9


def test_o6_delta_eines_einzelnen_zugs_gleich_neubewertung():
    for seed in range(40):
        n = 6 + seed % 6
        D = S.distance_matrix([tuple(p) for p in zufallsinstanz(n, 300 + seed).tolist()])
        t = np.random.default_rng(seed).permutation(n).tolist()
        i, j = 1, n - 2
        a, b, c, d = t[i], t[i + 1], t[j], t[(j + 1) % n]
        delta = D[a][c] + D[b][d] - D[a][b] - D[c][d]
        neu = t[:i + 1] + t[i + 1:j + 1][::-1] + t[j + 1:]
        assert abs(_kosten(D, neu) - _kosten(D, t) - delta) < 1e-12


# ------------------------------------------------------------------------------------------------------------- O7: Zählung durch Zählen
def test_o7_kandidatenbewertungen_durch_zaehlen():
    for n in (5, 9, 14):
        D = S.distance_matrix([tuple(p) for p in zufallsinstanz(n, n).tolist()])
        k_nn = sum(n - 1 - t for t in range(n - 1))                                 # je Schritt alle freien Orte
        assert G.nn_tour_k(D, 0)[1] == k_nn == n * (n - 1) // 2
        t = np.random.default_rng(n).permutation(n).tolist()
        _, _, k = G.two_opt_k(D, t)
        assert k >= n * (n - 3) // 2 and k % 1 == 0                                 # mindestens die letzte volle Prüfrunde


def test_o7_matrixprodukte_einzeln_gezaehlt_fuer_das_mini_netz():
    """Von Hand für n = 5, d = 2 ohne Schicht: Kodierer (5 x 2) mal (2 x 2) und (5 x 2) mal (2 x 2) = 20 + 20; Dekodierer 2 Produkte (1 x 2 x 2) = 8,
    vier Schritte mit je (1 x 2 x 2) + (1 x 2 x 5) = 14, also 56, dazu 4 Schritte mit 4 * 5 = 20 elementweisen Operationen, also 80."""
    assert K.ops_kodierer(5, 2, attn=False, ffn=False) == 40
    assert K.ops_dekodierer_tour(5, 2) == 8 + 56 + 80 == 144


def test_o5_tourlaengen_der_netztouren_gegen_math_hypot():
    P = N.init_params(8, UStream(2))
    X = np.stack([zufallsinstanz(9, i) for i in range(4)])
    tours = N.greedy_tours(P, X, np.zeros((4, 1), dtype=np.int64))
    L = N.tour_lengths(X, tours)
    for m in range(4):
        t = tours[m, 0]
        assert abs(L[m, 0] - sum(math.hypot(*(X[m, t[i]] - X[m, t[(i + 1) % 9]])) for i in range(9))) < 1e-12


def test_o9_strom_gegen_skalaren_splitmix64():
    for seed in (0, 3, 99):
        r = SplitMix64(seed)
        assert UStream(seed).uniform((4, 7)).reshape(-1).tolist() == [r.random() for _ in range(28)]
