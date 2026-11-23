"""Training: Adam gegen Handrechnung, der REINFORCE-Schritt am Handbeispiel, der Politikgradient gegen die exakte Erwartung, Trainingsschleife, Randfälle, Zeitwächter."""

import itertools
import math

import numpy as np
from conftest import zufallsinstanz

import znz_constants as C
import znz_evaluation as V
import znz_instances as I
import znz_net as N
import znz_scenario as S
import znz_train as T
from znz_rngvec import UStream


# ------------------------------------------------------------------------------------------------------------- Adam
def test_adam_zwei_schritte_gegen_handrechnung():
    P = {"a": np.array([1.0])}
    opt = T.Adam(P, lr=0.1, clip=None)
    opt.step(P, {"a": np.array([2.0])})
    # Schritt 1: m = 0,2, v = 0,004; m/(1-0,9) = 2, v/(1-0,999) = 4, Schritt = 0,1 * 2 / (2 + 1e-8)
    assert abs(P["a"][0] - (1.0 - 0.1 * 2.0 / (2.0 + 1e-8))) < 1e-12
    alt = P["a"][0]
    opt.step(P, {"a": np.array([-1.0])})
    m = 0.9 * 0.2 + 0.1 * -1.0
    v = 0.999 * 0.004 + 0.001 * 1.0
    soll = alt - 0.1 * (m / (1 - 0.9 ** 2)) / (math.sqrt(v / (1 - 0.999 ** 2)) + 1e-8)
    assert abs(P["a"][0] - soll) < 1e-12


def test_adam_begrenzt_die_norm_und_meldet_die_norm_vor_der_begrenzung():
    P = {"a": np.zeros(2)}
    opt = T.Adam(P, lr=1.0, clip=1.0)
    gn = opt.step(P, {"a": np.array([30.0, 40.0])})
    assert abs(gn - 50.0) < 1e-12
    assert abs(opt.m["a"][0] - 0.1 * 0.6) < 1e-12 and abs(opt.m["a"][1] - 0.1 * 0.8) < 1e-12      # Gradient auf Norm 1 skaliert


def test_lernrate_null_laesst_die_parameter_unveraendert():
    P = N.init_params(4, UStream(1))
    alt = N.copy_params(P)
    opt = T.Adam(P, lr=0.0)
    T.reinforce_step(P, opt, zufallsinstanz(5, 1)[None].repeat(3, 0), np.zeros((3, 1), dtype=np.int64), UStream(2))
    assert all(np.array_equal(P[k], alt[k]) for k in P)


# ------------------------------------------------------------------------------------------------------------- REINFORCE am Handbeispiel
def test_reinforce_schritt_am_handbeispiel(hand_P, hand_x):
    r = V.hand_reinforce()
    assert (r["LA"], r["LB"], r["b"]) == (15.0, 18.0, 16.5)
    assert r["wA"] == -0.75 and r["wB"] == 0.75
    assert abs(r["grad_Wkd_00"] - -0.277571) < 1e-5 and abs(r["grad_Wl_11"] - -0.615222) < 1e-5 and abs(r["grad_b0_0"] - -1.031646) < 1e-5
    assert abs(r["logp_A_vorher"] - -1.95936) < 1e-4 and abs(r["logp_B_vorher"] - -5.51303) < 1e-4
    assert abs(r["logp_A_nachher"] - -1.97720) < 1e-4 and abs(r["logp_B_nachher"] - -5.80833) < 1e-4
    assert abs(r["verhaeltnis_vorher"] - 34.94) < 0.01 and abs(r["verhaeltnis_nachher"] - 46.11) < 0.02
    assert r["F_nachher"] < r["F_vorher"]                                   # ein Schritt gegen den Gradienten senkt den Verlust
    assert r["logp_A_nachher"] < r["logp_A_vorher"] and r["logp_B_nachher"] < r["logp_B_vorher"]   # beide verlieren, nur das Verhältnis ist garantiert


def test_politikgradient_gegen_die_exakte_erwartung(hand_P, hand_x):
    """Orakel O2: Gradient von E[L] = Summe p(pi) L(pi) per endlicher Differenz gleich Summe p(pi) (L - b) grad log p(pi), für zwei Referenzwerte b."""
    P = N.init_params(4, UStream(3), layers=1)
    x = zufallsinstanz(5, 4)
    touren = np.array([(0,) + p for p in itertools.permutations(range(1, 5))])          # alle 24 Touren ab Ort 0
    L = N.tour_lengths(x[None], touren[None])[0]
    starts = np.zeros((1, 1), dtype=np.int64)

    def erwartung(Pq):
        H, _ = N.encode(Pq, x[None], keep=False)
        out = N.decode(Pq, H, np.zeros((1, 24), dtype=np.int64), mode="forced", forced=touren[None], keep=False)
        return float((np.exp(out["logp"][0]) * L).sum())

    H, _ = N.encode(P, x[None], keep=False)
    p = np.exp(N.decode(P, H, np.zeros((1, 24), dtype=np.int64), mode="forced", forced=touren[None], keep=False)["logp"][0])
    eps = 1e-6
    for b in (0.0, 2.5):
        for k in ("W0", "Wc", "Wkd", "Wq0"):
            a = P[k].reshape(-1)
            for i in (0, a.size // 2, a.size - 1):
                alt = a[i]
                a[i] = alt + eps
                Fp = erwartung(P)
                a[i] = alt - eps
                Fm = erwartung(P)
                a[i] = alt
                num = (Fp - Fm) / (2 * eps)
                grad = 0.0
                for t in range(24):                                  # eine Tour je Aufruf, Gewicht w = p (L - b)
                    _, G = N.loss_and_grad(P, x[None], starts, np.array([[p[t] * (L[t] - b)]]), touren[t][None, None])
                    grad += G[k].reshape(-1)[i]
                assert abs(num - grad) < 1e-6 * max(1.0, abs(num)), (b, k, i)


def test_referenzwert_wirkt_auf_die_gewichte_nicht_auf_den_erwartungswert_des_gradienten(hand_P):
    X = zufallsinstanz(5, 9)[None]
    touren = np.array([(0,) + p for p in itertools.permutations(range(1, 5))])
    L = N.tour_lengths(X, touren[None])[0]
    H, _ = N.encode(hand_P, X, keep=False)
    p = np.exp(N.decode(hand_P, H, np.zeros((1, 24), dtype=np.int64), mode="forced", forced=touren[None], keep=False)["logp"][0])
    summen = []
    for b in (0.0, 5.0):
        g = 0.0
        for t in range(24):
            _, G = N.loss_and_grad(hand_P, X, np.zeros((1, 1), dtype=np.int64), np.array([[p[t] * (L[t] - b)]]), touren[t][None, None])
            g = g + G["Wkd"]
        summen.append(g)
    assert np.allclose(summen[0], summen[1], atol=1e-10)


def test_reinforce_schritt_senkt_die_mittlere_laenge_im_kleinen_training():
    P = N.init_params(8, UStream(1), layers=1)
    opt = T.Adam(P)
    xs, ss = UStream(2), UStream(3)
    starts = np.zeros((60, 1), dtype=np.int64)
    mittel = [T.reinforce_step(P, opt, I.train_batch(xs, 60, 8), starts, ss)["L"].mean() for _ in range(60)]
    assert np.mean(mittel[-5:]) < np.mean(mittel[:5])


def test_mean_baseline_ist_skalar_und_das_mittel():
    L = np.array([[1.0], [2.0], [6.0]])
    assert T.mean_baseline(None, None, L) == 3.0


# ------------------------------------------------------------------------------------------------------------- Trainingsschleife
def test_gleicher_zufalls_seed_gleiches_training_anderer_seed_andere_gewichte():
    a, _, ca = T.train(6, 6, batch=8, d=8, init_seed=1, data_seed=1)
    b, _, _ = T.train(6, 6, batch=8, d=8, init_seed=1, data_seed=1)
    c, _, _ = T.train(6, 6, batch=8, d=8, init_seed=2, data_seed=2)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert not np.allclose(a["W0"], c["W0"])
    assert ca["schritte"] == 6 and ca["touren"] == 48 and ca["entscheidungen"] == 48 * 5 and not ca["abgebrochen"]


def test_schritte_null_gibt_nur_die_initialisierung():
    P, hist, counts = T.train(6, 0, batch=8, d=8, init_seed=3, data_seed=3)
    soll = N.init_params(8, UStream(S.derive(C.ZWECK_INIT, 8, 3, 3)))
    assert all(np.array_equal(P[k], soll[k]) for k in P)
    assert counts["schritte"] == 0 and counts["touren"] == 0 and hist == []


def test_randfaelle_batch_eins_d_zwei_ohne_schicht():
    P, _, counts = T.train(5, 3, batch=1, d=2, attn=False, ffn=False)
    assert N.n_params(P) == 22 and counts["touren"] == 3
    P, _, _ = T.train(5, 2, batch=2, d=4, attn=True, ffn=False)
    assert N.describe(P)["attn"] and not N.describe(P)["ffn"]


def test_validierungskurve_und_fortschrittsmeldung():
    X = I.val_set(6, 10)
    opt = np.array([min(sum(math.dist(x[t[i]], x[t[(i + 1) % 6]]) for i in range(6)) for t in ((0,) + p for p in itertools.permutations(range(1, 6)))) for x in X])
    meldungen = []
    _, hist, counts = T.train(6, 10, batch=8, d=8, val=(X, opt), eval_every=4, progress=lambda s, g, t: meldungen.append((s, g, t)), progress_every=5)
    assert [h["step"] for h in hist] == [0, 4, 8, 10] and all(h["val_gap"] >= -1e-9 for h in hist)
    assert [h["touren"] for h in hist] == [0, 32, 64, 80]
    assert meldungen == [(5, 10, 40), (10, 10, 80)]
    assert abs(T.end_gap(hist) - np.mean([h["val_gap"] for h in hist][-3:])) < 1e-12
    assert T.end_gap([]) is None


def test_zeitwaechter_bricht_ab_und_das_zwischenmodell_bleibt_nutzbar():
    P, hist, counts = T.train(8, 100000, batch=4, d=8, max_seconds=0.0)
    assert counts["abgebrochen"] and counts["schritte"] == 0
    P, _, counts = T.train(8, 100000, batch=4, d=8, max_seconds=0.2)
    assert counts["abgebrochen"] and 0 < counts["schritte"] < 100000 and counts["touren"] == counts["schritte"] * 4
    X = zufallsinstanz(8, 1)[None]
    assert N.is_permutation(N.greedy_tours(P, X, np.zeros((1, 1), dtype=np.int64)))


def test_trainingsinstanzen_und_ziehungen_kommen_aus_eigenen_stroemen():
    a, _, _ = T.train(6, 3, batch=4, d=8, init_seed=0, data_seed=0)
    b, _, _ = T.train(6, 3, batch=4, d=8, init_seed=0, data_seed=1)           # gleiche Gewichte am Start, andere Daten
    assert not np.allclose(a["W0"], b["W0"])
